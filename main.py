import os
import re
import io
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Any, Tuple

import chromadb
import ollama
from chromadb.utils import embedding_functions

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn

# Offline RAG helpers
import fitz  # PyMuPDF
import docx  # python-docx
from langchain.text_splitter import RecursiveCharacterTextSplitter

from fuzzywuzzy import fuzz

# ---------------- LOGGING ----------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("pilot-checklist-offline")

# ---------------- FASTAPI ----------------
app = FastAPI(
    title="Pilot Checklist Evaluation API (Offline, Full, Patched)",
    description="Offline API for evaluating pilot checklist recitations + RAG + chat (local Ollama), with improved evaluator.",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# ---------------- Models ----------------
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

# ---------------- Offline Embedding (via local Ollama) ----------------
class OllamaEmbeddingFunction(embedding_functions.EmbeddingFunction):
    """Use a local Ollama embedding model (works fully offline once pulled)."""
    def __init__(self, model: str = "nomic-embed-text"):
        self.model = model
    def __call__(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        out = []
        for t in texts:
            res = ollama.embeddings(model=self.model, prompt=t)
            out.append(res["embedding"])
        return out
    def name(self) -> str:
        return f"ollama-{self.model}"

# ---------------- Global state ----------------
chroma_client: Optional[chromadb.PersistentClient] = None
collection = None          # checklist collection
rag_collection = None      # RAG collection
ollama_client = None       # optional; we’ll degrade gracefully

# ---------------- Checklist Evaluator (Patched) ----------------
class ChecklistEvaluator:
    """Rule-based checklist evaluator with fuzzy + local state checks to avoid false WRONGs."""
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
            ("armed", "disarmed"),
        ]

    # ---------- Normalization ----------
    def normalize_text(self, text: str) -> str:
        """Lowercase + strip punctuation + collapse spaces (no global 'of'→'off' here)."""
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        text = ' '.join(text.split())
        return text.strip()

    def normalize_with_synonyms(self, text: str) -> str:
        """ASR-aware normalization & synonyms (targeted fixes only)."""
        synonym_map = {
            "aircraft": "ac",
            "taxiing": "taxying",
            "brakes": "brake",
            "obtained": "permission",
            "controls": "control",
            "selected": "select",
            "serviceable": "ok",
            "forward": "fwd",
            # ASR mishearings seen:
            "seed": "seat",         # "seed firing" -> "seat firing"
            "unlock": "unlocked",   # "controls unlock" -> "controls unlocked"
        }
        words = text.split()
        out = " ".join([synonym_map.get(w, w) for w in words])
        # phrase-level targeted corrections (do NOT blanket-replace 'of'→'off')
        out = re.sub(r"\bbattery of\b", "battery off", out)
        # Add more phrase fixes here as you encounter them:
        # out = re.sub(r"\b(gen|generator) of\b", r"\1 off", out)
        return out

    # ---------- Key phrases ----------
    def extract_key_phrases(self, check_item: str) -> List[str]:
        """Extract whole line and parts split by separators."""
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

    # ---------- Sliding-window fuzzy ----------
    def phrase_found(self, phrase: str, transcript_words: List[str]) -> bool:
        """Check if phrase appears in transcript using fuzzy match."""
        phrase_words = phrase.split()
        for i in range(len(transcript_words) - len(phrase_words) + 1):
            window = ' '.join(transcript_words[i:i + len(phrase_words)])
            scores = [
                fuzz.ratio(phrase, window),
                fuzz.partial_ratio(phrase, window),
                fuzz.token_sort_ratio(phrase, window),
                fuzz.token_set_ratio(phrase, window),
            ]
            if max(scores) >= self.similarity_threshold:
                return True
        return False

    def best_window_for_phrase(self, phrase: str, transcript_words: List[str]) -> Tuple[int, int, int]:
        """Return (start_idx, end_idx_exclusive, best_score) for the phrase in transcript_words."""
        phrase_words = phrase.split()
        n, m = len(transcript_words), len(phrase_words)
        best = (-1, -1, -1)
        if m == 0 or n < m:
            return best
        for i in range(n - m + 1):
            window = ' '.join(transcript_words[i:i + m])
            score = max(
                fuzz.ratio(phrase, window),
                fuzz.partial_ratio(phrase, window),
                fuzz.token_sort_ratio(phrase, window),
                fuzz.token_set_ratio(phrase, window),
            )
            if score > best[2]:
                best = (i, i + m, score)
        return best

    # ---------- Local state mismatch ----------
    def has_state_mismatch_local(self, canonical: str, window_text: str) -> bool:
        """Check on/off etc. only inside the matched window, not globally."""
        for a, b in self.state_pairs:
            ca = re.search(rf"\b{re.escape(a)}\b", canonical)
            cb = re.search(rf"\b{re.escape(b)}\b", canonical)
            wa = re.search(rf"\b{re.escape(a)}\b", window_text)
            wb = re.search(rf"\b{re.escape(b)}\b", window_text)
            if ca and wb:
                return True
            if cb and wa:
                return True
        # simple negation guard (don't credit a line if locally negated)
        if re.search(r"\bnot\b|\bno\b", window_text):
            return True
        return False

    # ---------- Main evaluation ----------
    def evaluate_checklist(self, canonical_checks: List[str], transcript: str) -> Dict[str, Any]:
        """Evaluate transcript against canonical checklist with robust fuzzy matching."""
        transcript_text = transcript
        try:
            transcript_dict = json.loads(transcript)
            transcript_text = transcript_dict.get("transcript", "")
        except json.JSONDecodeError:
            pass

        transcript_norm = self.normalize_with_synonyms(self.normalize_text(transcript_text))
        transcript_words = transcript_norm.split()

        results = {
            'correct': [], 'missing': [], 'wrong': [],
            'out_of_order': [], 'extra': [], 'found_positions': []
        }

        for i, check in enumerate(canonical_checks):
            canonical_norm = self.normalize_with_synonyms(self.normalize_text(check))

            # 1) Whole-line fuzzy
            direct_score = fuzz.token_set_ratio(canonical_norm, transcript_norm)

            # 2) Key-phrase coverage
            key_phrases = self.extract_key_phrases(check)
            found_phrases = [p for p in key_phrases if self.phrase_found(p, transcript_words)]
            coverage = len(found_phrases) / max(1, len(key_phrases))

            if direct_score >= 75 or coverage >= 0.6:
                # Use local window (best match) for state contradiction
                probe = (found_phrases[0] if found_phrases else canonical_norm)
                s, e, _ = self.best_window_for_phrase(probe, transcript_words)
                window_text = ' '.join(transcript_words[s:e]) if s >= 0 else transcript_norm

                if self.has_state_mismatch_local(canonical_norm, window_text):
                    results['wrong'].append(check)
                else:
                    results['correct'].append({
                        'check': check,
                        'matches': found_phrases if found_phrases else [canonical_norm],
                        'canonical_order': i
                    })
                    results['found_positions'].append(i)
            elif found_phrases:
                # phrases present but state contradicts or too weak = wrong
                results['wrong'].append(check)
            else:
                results['missing'].append(check)

        # Out-of-order detection (index-based)
        if len(results['found_positions']) > 1:
            if results['found_positions'] != sorted(results['found_positions']):
                out_idx = [
                    idx for idx, canon_idx in enumerate(results['found_positions'])
                    if canon_idx != sorted(results['found_positions'])[idx]
                ]
                for idx in out_idx:
                    results['out_of_order'].append(canonical_checks[results['found_positions'][idx]])

        # Extra word detection (conservative)
        expected_words = set()
        for check in canonical_checks:
            expected_words.update(self.normalize_with_synonyms(self.normalize_text(check)).split())

        word_counts: Dict[str, int] = {}
        for w in transcript_words:
            if w not in expected_words and w not in self.ignore_words and len(w) > 2 and not w.isdigit():
                if not any(fuzz.ratio(w, ew) >= 80 for ew in expected_words):
                    word_counts[w] = word_counts.get(w, 0) + 1

        for w, c in word_counts.items():
            if c >= 3 or len(w) > 8:
                results['extra'].append(w)

        return results

# ---------------- Checklist Manager (merged & offline) ----------------
class ChecklistManager:
    def __init__(self):
        self.evaluator = ChecklistEvaluator(similarity_threshold=75.0)
        self.setup_chromadb()
        self.setup_ollama()

    def setup_chromadb(self):
        """Initialize ChromaDB client and an OFFLINE embedding function."""
        global chroma_client, collection
        try:
            chroma_client = chromadb.PersistentClient(path="./chroma_db")
            # use NEW collection name to avoid conflicts with previous embeddings
            collection = chroma_client.get_or_create_collection(
                name="pilot_checklists_ollama",
                embedding_function=OllamaEmbeddingFunction("nomic-embed-text")
            )
            logger.info("ChromaDB (checklists) initialized (offline embeddings via Ollama).")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise

    def setup_ollama(self):
        """Try initializing an Ollama client; degrade gracefully if not available."""
        global ollama_client
        try:
            ollama_client = ollama.Client()
            _ = ollama_client.list()
            logger.info("Ollama client initialized successfully.")
        except Exception as e:
            logger.warning(f"Ollama not available now: {e}. Chat/RAG will be limited until it's up.")
            ollama_client = None

    def parse_checklist_content(self, content: str, filename: str) -> ChecklistData:
        """Parse a .txt checklist with sections."""
        try:
            name = filename.replace('.txt', '').replace('_', ' ').title()
            if '# ' in content:
                title_match = re.search(r'# (.+)', content)
                if title_match:
                    name = title_match.group(1).strip()

            checks, notes, cautions, conversations = [], [], [], []

            checks_match = re.search(r'## CHECKS\s*(.*?)(?=##|$)', content, re.DOTALL)
            if checks_match:
                for line in checks_match.group(1).strip().split('\n'):
                    line = line.strip()
                    if line and re.match(r'^\d+\.', line):
                        checks.append(line)

            notes_match = re.search(r'## NOTES\s*(.*?)(?=##|$)', content, re.DOTALL)
            if notes_match:
                for line in notes_match.group(1).strip().split('\n'):
                    line = line.strip()
                    if line and line.lower() != 'none' and line != '-':
                        notes.append(line)

            cautions_match = re.search(r'## CAUTIONS\s*(.*?)(?=##|$)', content, re.DOTALL)
            if cautions_match:
                for line in cautions_match.group(1).strip().split('\n'):
                    line = line.strip()
                    if line and line.lower() != 'none' and line != '-':
                        cautions.append(line)

            conv_match = re.search(r'## CONVERSATION\s*(.*?)(?=##|$)', content, re.DOTALL)
            if conv_match:
                for line in conv_match.group(1).strip().split('\n'):
                    line = line.strip()
                    if line and re.match(r'^\d+\.', line):
                        conversations.append(line)

            return ChecklistData(
                name=name, checks=checks, notes=notes, cautions=cautions, conversations=conversations
            )
        except Exception as e:
            logger.error(f"Error parsing checklist content: {e}")
            raise

    def store_checklist(self, checklist_data: ChecklistData) -> bool:
        """Store checklist in ChromaDB (single doc with JSON metadata)."""
        try:
            checklist_id = f"checklist_{checklist_data.name.lower().replace(' ', '_')}"
            doc_text = (
                f"Checklist: {checklist_data.name}\n"
                "Checks:\n" + "\n".join(checklist_data.checks) + "\n"
                "Notes:\n" + "\n".join(checklist_data.notes) + "\n"
                "Cautions:\n" + "\n".join(checklist_data.cautions) + "\n"
                "Conversations:\n" + "\n".join(checklist_data.conversations)
            )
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
        """Retrieve checklist metadata by name."""
        try:
            checklist_id = f"checklist_{checklist_name.lower().replace(' ', '_')}"
            results = collection.get(ids=[checklist_id])
            if results['metadatas'] and results['metadatas'][0]:
                md = results['metadatas'][0]
                return ChecklistData(
                    name=md['name'],
                    checks=json.loads(md['checks']),
                    notes=json.loads(md['notes']),
                    cautions=json.loads(md['cautions']),
                    conversations=json.loads(md['conversations'])
                )
            return None
        except Exception as e:
            logger.error(f"Error retrieving checklist: {e}")
            return None

    def evaluate_transcript(self, checklist_data: ChecklistData, transcript: str) -> EvaluationResponse:
        """Use patched rule-based evaluation with local state checks; 1–5 star mapping fixed."""
        try:
            # Remove checklist name if it appears in transcript
            if checklist_data.name:
                transcript = re.sub(re.escape(checklist_data.name), "", transcript, flags=re.IGNORECASE).strip()

            ev = self.evaluator.evaluate_checklist(checklist_data.checks, transcript)

            total = len(checklist_data.checks)
            correct = len(ev['correct'])
            missing = len(ev['missing'])
            wrong = len(ev['wrong'])
            out_of_order = len(ev['out_of_order'])
            extra = len(ev['extra'])

            errors = []
            for c in ev['missing']: errors.append(f"Missing: {c}")
            for c in ev['wrong']: errors.append(f"Wrong: {c}")
            for c in ev['out_of_order']: errors.append(f"Out of Order: {c}")
            for x in ev['extra']: errors.append(f"Extra: {x}")
            if correct == total and not errors:
                errors = ["No errors spotted."]

            # Keep your existing base+penalty logic
            base = (correct / total) if total > 0 else 0.0
            penalty = 0.0
            penalty += missing * 0.2
            penalty += wrong * 0.2
            penalty += out_of_order * 0.1
            penalty += extra * 0.05

            adjusted = max(0.0, base - penalty)
            score100 = round(adjusted * 100)

            # >>> Fixed 1–5 mapping (no 0-star; clearer bands)
            if score100 >= 85:
                score = 5; label = "Excellent 🌟"
            elif score100 >= 70:
                score = 4; label = "Good 😀"
            elif score100 >= 55:
                score = 3; label = "Average 😊"
            elif score100 >= 40:
                score = 2; label = "Below Average 😕"
            else:
                score = 1; label = "Poor 😟"

            marks = f"Correct = {correct}, Total = {total}, Score = {score}/5 – {label}"
            return EvaluationResponse(
                detected_checklist={"name": checklist_data.name},
                marks=marks,
                errors=errors,
                cautions=checklist_data.cautions or ["None"],
                notes=checklist_data.notes or ["None"],
                conversations=checklist_data.conversations or ["None"],
                expected_checks=checklist_data.checks,
                timestamp=datetime.now().isoformat()
            )
        except Exception as e:
            logger.error(f"Error evaluating transcript: {e}")
            return EvaluationResponse(
                detected_checklist={"name": checklist_data.name},
                marks="Correct = 0, Total = 0, Score = 1/5 – Poor 😟",
                errors=["Error in evaluation process"],
                cautions=checklist_data.cautions or ["None"],
                notes=checklist_data.notes or ["None"],
                conversations=checklist_data.conversations or ["None"],
                expected_checks=checklist_data.checks,
                timestamp=datetime.now().isoformat()
            )

checklist_manager = ChecklistManager()

# ---------------- RAG Manager (offline embeddings) ----------------
class RAGManager:
    def __init__(self):
        self.setup_rag_chromadb()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=800, chunk_overlap=100,
            separators=["\n\n", "\n", ".", " "]
        )

    def setup_rag_chromadb(self):
        global rag_collection
        try:
            # NEW collection name to avoid embedding conflict with older DBs
            rag_collection = chroma_client.get_or_create_collection(
                name="airforce_docs_ollama",
                embedding_function=OllamaEmbeddingFunction("nomic-embed-text")
            )
            logger.info("RAG ChromaDB collection initialized (offline embeddings via Ollama).")
        except Exception as e:
            logger.error(f"Failed to initialize RAG ChromaDB: {e}")
            raise

    def extract_text_from_pdf(self, content: bytes) -> List[Dict]:
        results = []
        pdf = fitz.open(stream=content, filetype="pdf")
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text("text")
            if not text.strip():
                continue
            for i, ch in enumerate(self.splitter.split_text(text)):
                results.append({"text": ch, "metadata": {"page": page_num, "chunk": i}})
        return results

    def extract_text_from_docx(self, content: bytes) -> List[Dict]:
        results = []
        d = docx.Document(io.BytesIO(content))
        for i, para in enumerate(d.paragraphs):
            if not para.text.strip():
                continue
            for j, ch in enumerate(self.splitter.split_text(para.text)):
                results.append({"text": ch, "metadata": {"paragraph": i, "chunk": j}})
        return results

    def extract_text_from_json(self, content: bytes) -> List[Dict]:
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
                    results.append({"text": str(obj), "metadata": {"json_path": path}})
        recurse(data)
        return results

    def extract_text_from_txt(self, content: bytes) -> List[Dict]:
        results = []
        text = content.decode("utf-8")
        for i, ch in enumerate(self.splitter.split_text(text)):
            results.append({"text": ch, "metadata": {"chunk": i}})
        return results

    def ingest_file(self, file: UploadFile) -> List[str]:
        content = file.file.read()
        filename = file.filename
        if filename.endswith(".pdf"):
            chunks = self.extract_text_from_pdf(content)
        elif filename.endswith(".docx"):
            chunks = self.extract_text_from_docx(content)
        elif filename.endswith(".json"):
            chunks = self.extract_text_from_json(content)
        elif filename.endswith(".txt"):
            chunks = self.extract_text_from_txt(content)
        else:
            raise ValueError("Unsupported file type")

        ids, docs, metas = [], [], []
        for i, chunk in enumerate(chunks):
            ids.append(f"doc_{filename}_{i}_{datetime.now().timestamp()}")
            docs.append(chunk["text"])
            metas.append({"filename": filename, **chunk["metadata"], "uploaded_at": datetime.now().isoformat()})

        rag_collection.add(documents=docs, metadatas=metas, ids=ids)
        logger.info(f"Ingested {len(docs)} chunks from {filename}")
        return [m["filename"] for m in metas]

    def query_documents(self, query: str, n_results: int = 3) -> List[Dict]:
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

rag_manager = RAGManager()

# ---------------- HTML convenience form (optional) ----------------
@app.get("/upload-form", response_class=HTMLResponse)
def upload_form():
    return """
    <html>
      <head><title>Upload Multiple Checklists</title></head>
      <body style="font-family: Arial; padding: 20px;">
        <h2>Upload Multiple Checklist .txt Files</h2>
        <form action="/upload-multiple-checklists/" method="post" enctype="multipart/form-data">
          <input type="file" name="files" multiple accept=".txt" />
          <button type="submit">Upload</button>
        </form>
        <p>Tip: Hold <b>Ctrl</b> (or <b>Cmd</b> on Mac) to select many files.</p>
      </body>
    </html>
    """

# ---------------- API Endpoints ----------------
@app.get("/")
async def root():
    return {"message": "Pilot Checklist Evaluation API (Offline, Full, Patched)", "version": "2.1.0"}

@app.post("/upload-checklist/")
async def upload_checklist(file: UploadFile = File(...)):
    try:
        if not file.filename.endswith('.txt'):
            raise HTTPException(status_code=400, detail="Only .txt files are supported")
        content_str = (await file.read()).decode('utf-8')
        checklist_data = checklist_manager.parse_checklist_content(content_str, file.filename)
        success = checklist_manager.store_checklist(checklist_data)
        if not success:
            raise HTTPException(status_code=500, detail="Failed to store checklist")
        return {"message": f"Checklist '{checklist_data.name}' uploaded successfully",
                "checklist_name": checklist_data.name, "checks_count": len(checklist_data.checks)}
    except Exception as e:
        logger.error(f"Error uploading checklist: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload-multiple-checklists/")
async def upload_multiple_checklists(files: List[UploadFile] = File(...)):
    results = []
    for file in files:
        try:
            if not file.filename.endswith('.txt'):
                results.append({"filename": file.filename, "status":"skipped","message":"Only .txt files supported"})
                continue
            content_str = (await file.read()).decode('utf-8')
            checklist_data = checklist_manager.parse_checklist_content(content_str, file.filename)
            success = checklist_manager.store_checklist(checklist_data)
            results.append({"filename": file.filename,
                            "checklist_name": checklist_data.name,
                            "status": "success" if success else "failed",
                            "checks_count": len(checklist_data.checks)})
        except Exception as e:
            results.append({"filename": file.filename, "status":"error","message":str(e)})
    return {"results": results}

import difflib

@app.post("/evaluate/", response_model=EvaluationResponse)
async def evaluate_checklist(request: EvaluationRequest):
    try:
        all_docs = collection.get()
        checklist_names = [m["name"] for m in all_docs["metadatas"]]

        transcript_lower = request.transcript.lower()
        best_match = None
        for name in checklist_names:
            if name.lower() in transcript_lower:
                best_match = name
                break
        if not best_match:
            matches = difflib.get_close_matches(request.transcript, checklist_names, n=1, cutoff=0.6)
            if matches:
                best_match = matches[0]

        if best_match:
            idx = checklist_names.index(best_match)
            md = all_docs["metadatas"][idx]
        else:
            results = collection.query(query_texts=[request.transcript], n_results=1)
            if not results["metadatas"] or not results["metadatas"][0]:
                raise HTTPException(status_code=404, detail="No matching checklist found")
            md = results["metadatas"][0][0]

        checklist_data = ChecklistData(
            name=md["name"],
            checks=json.loads(md["checks"]),
            notes=json.loads(md["notes"]),
            cautions=json.loads(md["cautions"]),
            conversations=json.loads(md["conversations"]),
        )
        evaluation = checklist_manager.evaluate_transcript(checklist_data, request.transcript)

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

@app.post("/chat/")
async def rag_chat_endpoint(request: ChatRequest):
    try:
        if ollama_client is None:
            raise HTTPException(status_code=503, detail="Ollama is not available locally right now")
        retrieved = rag_manager.query_documents(request.query, n_results=3)
        context = "\n\n".join([f"(Source: {r['metadata'].get('filename')}) {r['text']}" for r in retrieved])
        sources = [r["metadata"].get("filename") for r in retrieved]

        rag_prompt = f"""
        You are an Indian Air Force knowledge assistant.
        Use the CONTEXT below to answer the query.
        Be brief (max 3 sentences). If context is irrelevant, answer from general knowledge.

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
        return {"response": answer, "sources": sources, "timestamp": datetime.now().isoformat()}
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"RAG Chatbot error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/checklists/")
async def list_checklists():
    try:
        results = collection.get()
        checklists = []
        if results['metadatas']:
            for md in results['metadatas']:
                checklists.append({
                    "name": md['name'],
                    "checks_count": len(json.loads(md['checks'])),
                    "created_at": md.get('created_at', 'Unknown')
                })
        return {"checklists": checklists}
    except Exception as e:
        logger.error(f"Error listing checklists: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/checklist/{checklist_name}")
async def get_checklist_details(checklist_name: str):
    try:
        data = checklist_manager.get_checklist(checklist_name)
        if not data:
            raise HTTPException(status_code=404, detail=f"Checklist '{checklist_name}' not found")
        return data
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting checklist details: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/checklist/{checklist_name}")
async def delete_checklist(checklist_name: str):
    try:
        cid = f"checklist_{checklist_name.lower().replace(' ', '_')}"
        collection.delete(ids=[cid])
        return {"message": f"Checklist '{checklist_name}' deleted successfully"}
    except Exception as e:
        logger.error(f"Error deleting checklist: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health/")
async def health_check():
    try:
        count = collection.count()
        ollama_count = 0
        if ollama_client:
            try:
                ollama_models = ollama_client.list()
                ollama_count = len(ollama_models.get('models', []))
            except Exception as e:
                logger.warning(f"Ollama health check failed: {e}")
        return {"status": "healthy", "chromadb_collections": count, "ollama_models": ollama_count,
                "timestamp": datetime.now().isoformat()}
    except Exception as e:
        return {"status": "unhealthy", "error": str(e), "timestamp": datetime.now().isoformat()}

# ---------------- Run ----------------
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
