import os
import re
import json
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
import ollama
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
from datetime import datetime
import logging
import string
from difflib import SequenceMatcher
from fuzzywuzzy import fuzz

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app initialization
app = FastAPI(
    title="Pilot Checklist Evaluation API",
    description="API for evaluating pilot checklist recitations against canonical checklists",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class ChecklistFile(BaseModel):
    name: str
    content: str

class EvaluationRequest(BaseModel):
    transcript: str

class EvaluationResponse(BaseModel):
    detected_checklist: dict
    marks: str
    errors: List[str]
    cautions: List[str]
    notes: List[str]
    conversations: List[str]
    expected_checks: List[str]
    timestamp: str

class ChecklistData(BaseModel):
    name: str
    checks: List[str]
    notes: List[str]
    cautions: List[str]
    conversations: List[str]

class ChatRequest(BaseModel):
    query: str

class ChatResponse(BaseModel):
    response: str
    timestamp: str

# Global variables
chroma_client = None
collection = None
ollama_client = None

class ChecklistEvaluator:
    """Rule-based checklist evaluator with fuzzy + state/incompleteness checks"""

    def __init__(self, similarity_threshold: float = 75.0):
        self.similarity_threshold = similarity_threshold
        self.ignore_words = {
            'and', 'or', 'the', 'a', 'an', 'is', 'are', 'was', 'were',
            'check', 'confirm', 'confirmed', 'final', 'checks', 'for', 'to',
            'within', 'trend', 'limits', 'reducing', 'correct', 'greens',
            'full', 'flaps', 'gear', 'landing', 'rod', 'speed', 'heading',
            'alignment', 'perspective', 'numerals'
        }
        # Pairs of opposite states (for mismatch detection)
        self.state_pairs = [
            ("on", "off"),
            ("open", "closed"),
            ("pulled", "not pulled"),
            ("set", "not set"),
            ("up", "down"),
            ("engaged", "disengaged"),
            ("available", "not available"),
            ("armed", "disarmed")
        ]

    def normalize_text(self, text: str) -> str:
        """Normalize text for comparison"""
        text = text.lower()
        text = text.replace(" of ", " off ")   # fix common typo
        text = re.sub(r'[^\w\s]', '', text)
        text = ' '.join(text.split())
        return text.strip()

    def extract_key_phrases(self, check_item: str) -> List[str]:
        """Extract key phrases from a check item"""
        text = re.sub(r'^\d+\.\s*', '', check_item)  # remove numbering
        parts = re.split(r'[-–—:]', text)

        key_phrases = []
        full_text = self.normalize_text(text)
        if len(full_text) > 2:
            key_phrases.append(full_text)

        for part in parts:
            cleaned = self.normalize_text(part)
            if len(cleaned) > 2 and cleaned != full_text:
                key_phrases.append(cleaned)

        return key_phrases

    def phrase_found(self, phrase: str, transcript_words: List[str]) -> bool:
        """Check if phrase appears in transcript using fuzzy match"""
        phrase_words = phrase.split()
        for i in range(len(transcript_words) - len(phrase_words) + 1):
            window = ' '.join(transcript_words[i:i + len(phrase_words)])
            scores = [
                fuzz.ratio(phrase, window),
                fuzz.partial_ratio(phrase, window),
                fuzz.token_sort_ratio(phrase, window),
                fuzz.token_set_ratio(phrase, window)
            ]
            if max(scores) >= self.similarity_threshold:
                return True
        return False

    def has_state_mismatch(self, canonical: str, transcript: str) -> bool:
        """Detect state mismatches like on/off, open/closed"""
        for a, b in self.state_pairs:
            if a in canonical and b in transcript:
                return True
            if b in canonical and a in transcript:
                return True
        return False

    def evaluate_checklist(self, canonical_checks: List[str], transcript: str) -> Dict[str, Any]:
        """Evaluate transcript against canonical checklist with robust fuzzy matching"""

        transcript_text = transcript
        try:
            transcript_dict = json.loads(transcript)
            transcript_text = transcript_dict.get("transcript", "")
        except json.JSONDecodeError:
            pass

        transcript_norm = self.normalize_with_synonyms(self.normalize_text(transcript_text))
        transcript_words = transcript_norm.split()

        results = {
            'correct': [],
            'missing': [],
            'wrong': [],
            'out_of_order': [],
            'extra': [],
            'found_positions': []
        }

        for i, check in enumerate(canonical_checks):
            canonical_norm = self.normalize_with_synonyms(self.normalize_text(check))

            # 1️⃣ Direct fuzzy ratio on whole line
            direct_score = fuzz.token_set_ratio(canonical_norm, transcript_norm)

            # 2️⃣ Key-phrase coverage
            key_phrases = self.extract_key_phrases(check)
            found_phrases = [p for p in key_phrases if self.phrase_found(p, transcript_words)]
            coverage = len(found_phrases) / max(1, len(key_phrases))

            if direct_score >= 75 or coverage >= 0.5:
                if self.has_state_mismatch(canonical_norm, transcript_norm):
                    results['wrong'].append(check)
                else:
                    results['correct'].append({
                        'check': check,
                        'matches': found_phrases if found_phrases else [canonical_norm],
                        'canonical_order': i
                    })
                    results['found_positions'].append(i)
            elif found_phrases:
                results['wrong'].append(check)
            else:
                results['missing'].append(check)

        # Detect out-of-order (based on index sequence, not words)
        if len(results['found_positions']) > 1:
            if results['found_positions'] != sorted(results['found_positions']):
                out_idx = [
                    idx for idx, canon_idx in enumerate(results['found_positions'])
                    if canon_idx != sorted(results['found_positions'])[idx]
                ]
                for idx in out_idx:
                    results['out_of_order'].append(canonical_checks[results['found_positions'][idx]])

        # Improved extra word detection (only noisy if frequent & unrelated)
        expected_words = set()
        for check in canonical_checks:
            expected_words.update(self.normalize_with_synonyms(self.normalize_text(check)).split())

        word_counts = {}
        for w in transcript_words:
            if w not in expected_words and w not in self.ignore_words and len(w) > 2 and not w.isdigit():
                # keep only if not similar to any expected word
                if not any(fuzz.ratio(w, ew) >= 80 for ew in expected_words):
                    word_counts[w] = word_counts.get(w, 0) + 1

        for w, c in word_counts.items():
            if c >= 3 or len(w) > 8:  # stricter filter
                results['extra'].append(w)

        return results



    def normalize_with_synonyms(self, text: str) -> str:
        """Normalize synonyms for better matching"""
        synonym_map = {
            "aircraft": "ac",
            "taxiing": "taxying",
            "brakes": "brake",
            "obtained": "permission",
            "controls": "control",
            "selected": "select",
            "serviceable": "ok",
            "forward": "fwd"
        }
        words = text.split()
        return " ".join([synonym_map.get(w, w) for w in words])


class ChecklistManager:
    def __init__(self):
        self.evaluator = ChecklistEvaluator(similarity_threshold=75.0)
        self.setup_chromadb()
        self.setup_ollama()
    
    def setup_chromadb(self):
        """Initialize ChromaDB client and collection"""
        global chroma_client, collection
        try:
            chroma_client = chromadb.PersistentClient(path="./chroma_db")
            
            embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
            
            collection = chroma_client.get_or_create_collection(
                name="pilot_checklists",
                embedding_function=embedding_function
            )
            logger.info("ChromaDB initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise
    
    def setup_ollama(self):
        global ollama_client
        try:
            ollama_client = ollama.Client()
            response = ollama_client.list()
            models = [model.model for model in response.models]
            logger.info("Ollama client initialized successfully")
            
            if 'llama3.2:3b' not in models:
                logger.warning("llama3.2:3b model not found. Please run: ollama pull llama3.2:3b")
                
        except Exception as e:
            logger.error(f"Failed to initialize Ollama: {e}")
            raise
    
    def parse_checklist_content(self, content: str, filename: str) -> ChecklistData:
        """Parse checklist content into structured format"""
        try:
            name = filename.replace('.txt', '').replace('_', ' ').title()
            if '# ' in content:
                title_match = re.search(r'# (.+)', content)
                if title_match:
                    name = title_match.group(1).strip()
            
            checks = []
            notes = []
            cautions = []
            conversations = []
            
            # Extract CHECKS section
            checks_match = re.search(r'## CHECKS\s*(.*?)(?=##|$)', content, re.DOTALL)
            if checks_match:
                checks_text = checks_match.group(1).strip()
                for line in checks_text.split('\n'):
                    line = line.strip()
                    if line and re.match(r'^\d+\.', line):
                        checks.append(line)
            
            # Extract other sections...
            notes_match = re.search(r'## NOTES\s*(.*?)(?=##|$)', content, re.DOTALL)
            if notes_match:
                notes_text = notes_match.group(1).strip()
                if notes_text and notes_text.lower() != 'none':
                    for line in notes_text.split('\n'):
                        line = line.strip()
                        if line and line != '-':
                            notes.append(line)
            
            cautions_match = re.search(r'## CAUTIONS\s*(.*?)(?=##|$)', content, re.DOTALL)
            if cautions_match:
                cautions_text = cautions_match.group(1).strip()
                if cautions_text and cautions_text.lower() != 'none':
                    for line in cautions_text.split('\n'):
                        line = line.strip()
                        if line and line != '-':
                            cautions.append(line)
            
            conv_match = re.search(r'## CONVERSATION\s*(.*?)(?=##|$)', content, re.DOTALL)
            if conv_match:
                conv_text = conv_match.group(1).strip()
                if conv_text and conv_text.lower() != 'none':
                    for line in conv_text.split('\n'):
                        line = line.strip()
                        if line and re.match(r'^\d+\.', line):
                            conversations.append(line)
            
            return ChecklistData(
                name=name,
                checks=checks,
                notes=notes,
                cautions=cautions,
                conversations=conversations
            )
            
        except Exception as e:
            logger.error(f"Error parsing checklist content: {e}")
            raise
    
    def store_checklist(self, checklist_data: ChecklistData) -> bool:
        """Store checklist in ChromaDB"""
        try:
            checklist_id = f"checklist_{checklist_data.name.lower().replace(' ', '_')}"
            
            doc_text = f"Checklist: {checklist_data.name}\n"
            doc_text += "Checks:\n" + "\n".join(checklist_data.checks) + "\n"
            doc_text += "Notes:\n" + "\n".join(checklist_data.notes) + "\n"
            doc_text += "Cautions:\n" + "\n".join(checklist_data.cautions) + "\n"
            doc_text += "Conversations:\n" + "\n".join(checklist_data.conversations)
            
            collection.add(
                documents=[doc_text],
                metadatas=[{
                    "name": checklist_data.name,
                    "checks": json.dumps(checklist_data.checks),
                    "notes": json.dumps(checklist_data.notes),
                    "cautions": json.dumps(checklist_data.cautions),
                    "conversations": json.dumps(checklist_data.conversations),
                    "created_at": datetime.now().isoformat()
                }],
                ids=[checklist_id]
            )
            
            logger.info(f"Stored checklist: {checklist_data.name} (ID: {checklist_id})")
            return True
            
        except Exception as e:
            logger.error(f"Error storing checklist: {e}")
            return False
    
    def get_checklist(self, checklist_name: str) -> Optional[ChecklistData]:
        """Retrieve checklist from ChromaDB by ID"""
        try:
            checklist_id = f"checklist_{checklist_name.lower().replace(' ', '_')}"
            results = collection.get(ids=[checklist_id])
            
            if results['metadatas'] and results['metadatas'][0]:
                metadata = results['metadatas'][0]
                return ChecklistData(
                    name=metadata['name'],
                    checks=json.loads(metadata['checks']),
                    notes=json.loads(metadata['notes']),
                    cautions=json.loads(metadata['cautions']),
                    conversations=json.loads(metadata['conversations'])
                )
            return None
            
        except Exception as e:
            logger.error(f"Error retrieving checklist: {e}")
            return None
    
    def evaluate_transcript(self, checklist_data: ChecklistData, transcript: str) -> EvaluationResponse:
        """Evaluate transcript using rule-based approach with simplified errors"""
        try:
            # Remove checklist name if it appears in transcript
            if checklist_data.name:
                pattern = re.compile(re.escape(checklist_data.name), re.IGNORECASE)
                transcript = pattern.sub("", transcript).strip()

            # Rule-based evaluation
            evaluation_results = self.evaluator.evaluate_checklist(checklist_data.checks, transcript)

            # Counts
            total_checks = len(checklist_data.checks)
            correct_count = len(evaluation_results['correct'])
            missing_count = len(evaluation_results['missing'])
            wrong_count = len(evaluation_results['wrong'])
            out_of_order_count = len(evaluation_results['out_of_order'])
            extra_count = len(evaluation_results['extra'])

            # Build error messages in 4 categories only
            errors = []

            for check in evaluation_results['missing']:
                errors.append(f"Missing: {check}")

            for check in evaluation_results['wrong']:
                errors.append(f"Wrong: {check}")

            for check in evaluation_results['out_of_order']:
                errors.append(f"Out of Order: {check}")

            for item in evaluation_results['extra']:
                errors.append(f"Extra: {item}")

            # If nothing wrong, say perfect
            if correct_count == total_checks and not errors:
                errors = ["No errors spotted."]

            # Scoring logic (simpler: based on correct/total)
            base_score = (correct_count / total_checks) if total_checks > 0 else 0

            # Apply small penalties for other issues
            penalty = 0
            if missing_count > 0:
                penalty += missing_count * 0.2
            if wrong_count > 0:
                penalty += wrong_count * 0.2
            if out_of_order_count > 0:
                penalty += out_of_order_count * 0.1
            if extra_count > 0:
                penalty += extra_count * 0.05

            adjusted_score = max(0, base_score - penalty)
            score_value = max(0, min(5, round(adjusted_score * 5)))

            score_labels = {
                0: "Very Poor 😞",
                1: "Poor 😟", 
                2: "Below Average 😕",
                3: "Average 😊",
                4: "Good 😀",
                5: "Excellent 🌟"
            }

            marks = f"Correct = {correct_count}, Total = {total_checks}, Score = {score_value}/5 – {score_labels.get(score_value, 'Unknown')}"

            return EvaluationResponse(
                detected_checklist={"name": checklist_data.name},
                marks=marks,
                errors=errors,
                cautions=checklist_data.cautions if checklist_data.cautions else ["None"],
                notes=checklist_data.notes if checklist_data.notes else ["None"], 
                conversations=checklist_data.conversations if checklist_data.conversations else ["None"],
                expected_checks=checklist_data.checks,
                timestamp=datetime.now().isoformat()
            )

        except Exception as e:
            logger.error(f"Error evaluating transcript: {e}")
            return EvaluationResponse(
                detected_checklist={"name": checklist_data.name},
                marks="Correct = 0, Total = 0, Score = 0/5 – Very Poor 😞",
                errors=["Error in evaluation process"],
                cautions=checklist_data.cautions if checklist_data.cautions else ["None"],
                notes=checklist_data.notes if checklist_data.notes else ["None"],
                conversations=checklist_data.conversations if checklist_data.conversations else ["None"],
                expected_checks=checklist_data.checks,
                timestamp=datetime.now().isoformat()
            )


# Initialize the checklist manager
checklist_manager = ChecklistManager()

#RAG
import io
import fitz  # PyMuPDF
import docx
import json
from typing import List, Dict
from langchain.text_splitter import RecursiveCharacterTextSplitter

# New global RAG collection
rag_collection = None

class RAGManager:
    def __init__(self):
        self.setup_rag_chromadb()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            separators=["\n\n", "\n", ".", " "]
        )

    def setup_rag_chromadb(self):
        global rag_collection
        try:
            embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="all-MiniLM-L6-v2"
            )
            rag_collection = chroma_client.get_or_create_collection(
                name="airforce_docs",
                embedding_function=embedding_function
            )
            logger.info("RAG ChromaDB collection initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize RAG ChromaDB: {e}")
            raise

    def extract_text_from_pdf(self, content: bytes) -> List[Dict]:
        """Extract paragraphs from PDF pages"""
        results = []
        pdf = fitz.open(stream=content, filetype="pdf")
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            if not text.strip():
                continue
            # Split into chunks
            chunks = self.splitter.split_text(text)
            for i, chunk in enumerate(chunks):
                results.append({
                    "text": chunk,
                    "metadata": {"page": page_num, "chunk": i}
                })
        return results

    def extract_text_from_docx(self, content: bytes) -> List[Dict]:
        """Extract paragraphs from Word file"""
        results = []
        doc = docx.Document(io.BytesIO(content))
        for i, para in enumerate(doc.paragraphs):
            if not para.text.strip():
                continue
            chunks = self.splitter.split_text(para.text)
            for j, chunk in enumerate(chunks):
                results.append({
                    "text": chunk,
                    "metadata": {"paragraph": i, "chunk": j}
                })
        return results

    def extract_text_from_json(self, content: bytes) -> List[Dict]:
        """Flatten JSON into object strings"""
        results = []
        data = json.loads(content.decode("utf-8"))

        def recurse(obj, path="root"):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    recurse(v, f"{path}.{k}")
            elif isinstance(obj, list):
                for idx, item in enumerate(obj):
                    recurse(item, f"{path}[{idx}]")
            else:
                if str(obj).strip():
                    results.append({
                        "text": str(obj),
                        "metadata": {"json_path": path}
                    })

        recurse(data)
        return results

    def extract_text_from_txt(self, content: bytes) -> List[Dict]:
        """Split plain text into chunks"""
        results = []
        text = content.decode("utf-8")
        chunks = self.splitter.split_text(text)
        for i, chunk in enumerate(chunks):
            results.append({
                "text": chunk,
                "metadata": {"chunk": i}
            })
        return results

    def ingest_file(self, file: UploadFile) -> List[str]:
        """Extract + chunk + store into ChromaDB"""
        content = file.file.read()
        filename = file.filename
        all_chunks = []

        if filename.endswith(".pdf"):
            all_chunks = self.extract_text_from_pdf(content)
        elif filename.endswith(".docx"):
            all_chunks = self.extract_text_from_docx(content)
        elif filename.endswith(".json"):
            all_chunks = self.extract_text_from_json(content)
        elif filename.endswith(".txt"):
            all_chunks = self.extract_text_from_txt(content)
        else:
            raise ValueError("Unsupported file type")

        # Store in ChromaDB
        ids, docs, metas = [], [], []
        for i, chunk in enumerate(all_chunks):
            ids.append(f"doc_{filename}_{i}_{datetime.now().timestamp()}")
            docs.append(chunk["text"])
            metas.append({
                "filename": filename,
                **chunk["metadata"],
                "uploaded_at": datetime.now().isoformat()
            })

        rag_collection.add(documents=docs, metadatas=metas, ids=ids)
        logger.info(f"Ingested {len(docs)} chunks from {filename}")
        return [m["filename"] for m in metas]

    def query_documents(self, query: str, n_results: int = 3) -> List[Dict]:
        """Retrieve relevant chunks"""
        try:
            results = rag_collection.query(query_texts=[query], n_results=n_results)
            if results["documents"]:
                docs = results["documents"][0]
                metas = results["metadatas"][0]
                return [{"text": d, "metadata": m} for d, m in zip(docs, metas)]
            return []
        except Exception as e:
            logger.error(f"Error querying documents: {e}")
            return []


# Initialize RAG manager
rag_manager = RAGManager()



# API Endpoints

@app.get("/")
async def root():
    return {"message": "Pilot Checklist Evaluation API", "version": "1.0.0"}

@app.post("/upload-checklist/")
async def upload_checklist(file: UploadFile = File(...)):
    """Upload and store a checklist file"""
    try:
        if not file.filename.endswith('.txt'):
            raise HTTPException(status_code=400, detail="Only .txt files are supported")
        
        content = await file.read()
        content_str = content.decode('utf-8')
        
        # Parse and store checklist
        checklist_data = checklist_manager.parse_checklist_content(content_str, file.filename)
        success = checklist_manager.store_checklist(checklist_data)
        
        if success:
            return {
                "message": f"Checklist '{checklist_data.name}' uploaded successfully",
                "checklist_name": checklist_data.name,
                "checks_count": len(checklist_data.checks)
            }
        else:
            raise HTTPException(status_code=500, detail="Failed to store checklist")
            
    except Exception as e:
        logger.error(f"Error uploading checklist: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload-multiple-checklists/")
async def upload_multiple_checklists(files: List[UploadFile] = File(...)):
    """Upload multiple checklist files"""
    results = []
    
    for file in files:
        try:
            if not file.filename.endswith('.txt'):
                results.append({
                    "filename": file.filename,
                    "status": "skipped",
                    "message": "Only .txt files supported"
                })
                continue
            
            content = await file.read()
            content_str = content.decode('utf-8')
            
            checklist_data = checklist_manager.parse_checklist_content(content_str, file.filename)
            success = checklist_manager.store_checklist(checklist_data)
            
            results.append({
                "filename": file.filename,
                "checklist_name": checklist_data.name,
                "status": "success" if success else "failed",
                "checks_count": len(checklist_data.checks)
            })
            
        except Exception as e:
            results.append({
                "filename": file.filename,
                "status": "error",
                "message": str(e)
            })
    
    return {"results": results}

import difflib

@app.post("/evaluate/", response_model=EvaluationResponse)
async def evaluate_checklist(request: EvaluationRequest):
    try:
        # ✅ Step 1: Get all checklist names stored in DB
        all_checklists = collection.get()
        checklist_names = [meta["name"] for meta in all_checklists["metadatas"]]

        # ✅ Step 2: Try to find the best match against transcript
        transcript_lower = request.transcript.lower()
        best_match = None

        # Check for direct containment (exact phrase match)
        for name in checklist_names:
            if name.lower() in transcript_lower:
                best_match = name
                break

        # If no direct containment, try fuzzy matching
        if not best_match:
            matches = difflib.get_close_matches(
                request.transcript, checklist_names, n=1, cutoff=0.6
            )
            if matches:
                best_match = matches[0]

        # ✅ Step 3: If found a match, use it directly
        if best_match:
            idx = checklist_names.index(best_match)
            metadata = all_checklists["metadatas"][idx]
            checklist_id = all_checklists["ids"][idx]
        else:
            # ✅ Step 4: Fallback to embeddings search
            results = collection.query(
                query_texts=[request.transcript],
                n_results=1
            )

            if not results["metadatas"] or not results["metadatas"][0]:
                raise HTTPException(status_code=404, detail="No matching checklist found")

            metadata = results["metadatas"][0][0]
            checklist_id = results["ids"][0][0]

        # ✅ Step 5: Build ChecklistData
        checklist_data = ChecklistData(
            name=metadata["name"],
            checks=json.loads(metadata["checks"]),
            notes=json.loads(metadata["notes"]),
            cautions=json.loads(metadata["cautions"]),
            conversations=json.loads(metadata["conversations"])
        )

        # ✅ Step 6: Evaluate transcript
        evaluation = checklist_manager.evaluate_transcript(
            checklist_data, request.transcript
        )

        return EvaluationResponse(  
            detected_checklist={"name": checklist_data.name},
            marks=evaluation.marks,
            errors=evaluation.errors,
            cautions=evaluation.cautions,
            notes=evaluation.notes,
            conversations=evaluation.conversations,
            expected_checks=checklist_data.checks,
            timestamp=evaluation.timestamp
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error evaluating checklist: {e}")
        raise HTTPException(status_code=500, detail=str(e))



# Upload endpoint
@app.post("/upload-documents/")
async def upload_documents(files: List[UploadFile] = File(...)):
    results = []
    for file in files:
        try:
            filenames = rag_manager.ingest_file(file)
            results.append({"filename": file.filename, "status": "success", "chunks": len(filenames)})
        except Exception as e:
            results.append({"filename": file.filename, "status": "error", "message": str(e)})
    return {"results": results}


# RAG Chat Endpoint with source return
@app.post("/chat/")
async def rag_chat_endpoint(request: ChatRequest):
    try:
        retrieved = rag_manager.query_documents(request.query, n_results=3)
        context = "\n\n".join([f"(Source: {r['metadata'].get('filename')}) {r['text']}" for r in retrieved])
        sources = [r["metadata"].get("filename") for r in retrieved]

        rag_prompt = f"""
        You are an Indian Air Force knowledge assistant. 
        Use the CONTEXT below to answer the query. 
        Be brief (max 3 sentences). If context irrelevant, answer from general knowledge.

        CONTEXT:
        {context}

        QUERY:
        {request.query}
        """

        response = ollama_client.chat(
            model="llama3.2:3b",
            messages=[
                {"role": "system", "content": "You are an AI assistant specializing in Air Force knowledge."},
                {"role": "user", "content": rag_prompt}
            ]
        )
        answer = response["message"]["content"].strip()

        return {
            "response": answer,
            "sources": sources,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"RAG Chatbot error: {e}")
        raise HTTPException(status_code=500, detail=str(e))




@app.get("/checklists/")
async def list_checklists():
    """List all available checklists"""
    try:
        # Get all documents from collection
        results = collection.get()
        
        checklists = []
        if results['metadatas']:
            for metadata in results['metadatas']:
                checklists.append({
                    "name": metadata['name'],
                    "checks_count": len(json.loads(metadata['checks'])),
                    "created_at": metadata.get('created_at', 'Unknown')
                })
        
        return {"checklists": checklists}
        
    except Exception as e:
        logger.error(f"Error listing checklists: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/checklist/{checklist_name}")
async def get_checklist_details(checklist_name: str):
    """Get details of a specific checklist"""
    try:
        checklist_data = checklist_manager.get_checklist(checklist_name)
        
        if not checklist_data:
            raise HTTPException(
                status_code=404, 
                detail=f"Checklist '{checklist_name}' not found"
            )
        
        return checklist_data
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting checklist details: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/checklist/{checklist_name}")
async def delete_checklist(checklist_name: str):
    """Delete a checklist"""
    try:
        checklist_id = f"checklist_{checklist_name.lower().replace(' ', '_')}"
        collection.delete(ids=[checklist_id])
        
        return {"message": f"Checklist '{checklist_name}' deleted successfully"}
        
    except Exception as e:
        logger.error(f"Error deleting checklist: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health/")
async def health_check():
    """Health check endpoint"""
    try:
        # Test ChromaDB
        collection_count = collection.count()
        
        # Test Ollama
        ollama_models = ollama_client.list()
        
        return {
            "status": "healthy",
            "chromadb_collections": collection_count,
            "ollama_models": len(ollama_models['models']),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)