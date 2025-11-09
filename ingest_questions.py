import pandas as pd
import requests
import sys
from pathlib import Path

# Configuration
BASE_URL = "http://localhost:8000"
EXCEL_FILE = "chat_questions.xlsx"  # Change this to your Excel filename

def read_excel_and_upload(excel_filepath, sheet_name=0):
    """
    Read quiz questions from Excel and upload to the database.
    
    Expected Excel format:
    Column A: Q.No
    Column B: Question
    Column C: Answer
    
    Args:
        excel_filepath: Path to the Excel file
        sheet_name: Sheet name or index (default: 0 for first sheet)
    """
    
    if not Path(excel_filepath).exists():
        print(f"Error: File '{excel_filepath}' not found!")
        return
    
    success_count = 0
    error_count = 0
    
    try:
        # Read Excel file
        df = pd.read_excel(excel_filepath, sheet_name=sheet_name)
        
        # Check if required columns exist (case-insensitive)
        df.columns = df.columns.str.strip()
        
        # Try to find columns (handle different naming conventions)
        q_no_col = None
        question_col = None
        answer_col = None
        
        for col in df.columns:
            col_lower = col.lower()
            if 'q.no' in col_lower or 'qno' in col_lower or 'question number' in col_lower:
                q_no_col = col
            elif 'question' in col_lower and 'number' not in col_lower:
                question_col = col
            elif 'answer' in col_lower:
                answer_col = col
        
        if not all([q_no_col, question_col, answer_col]):
            print(f"Error: Excel must have columns for Question Number, Question, and Answer")
            print(f"Found columns: {', '.join(df.columns)}")
            return
        
        print(f"Reading questions from '{excel_filepath}'...")
        print(f"Using columns: {q_no_col}, {question_col}, {answer_col}\n")
        
        # Process each row
        for idx, row in df.iterrows():
            try:
                # Skip empty rows
                if pd.isna(row[q_no_col]) or pd.isna(row[question_col]) or pd.isna(row[answer_col]):
                    print(f"Row {idx + 2}: Skipping empty row")
                    continue
                
                q_no = int(row[q_no_col])
                question = str(row[question_col]).strip()
                answer = str(row[answer_col]).strip()
                
                if not question or not answer or question == 'nan' or answer == 'nan':
                    print(f"Row {idx + 2}: Skipping empty question or answer")
                    error_count += 1
                    continue
                
                # Send POST request to add question
                response = requests.post(
                    f"{BASE_URL}/quiz-question/",
                    json={
                        "Q_No": q_no,
                        "Question": question,
                        "Answer": answer
                    },
                    headers={"Content-Type": "application/json"}
                )
                
                if response.status_code == 200:
                    print(f"✓ Question {q_no} added successfully")
                    success_count += 1
                else:
                    print(f"✗ Question {q_no} failed: {response.status_code} - {response.text}")
                    error_count += 1
                    
            except ValueError as e:
                print(f"Row {idx + 2}: Invalid data format - {e}")
                error_count += 1
            except requests.exceptions.RequestException as e:
                print(f"Row {idx + 2}: Network error - {e}")
                error_count += 1
            except Exception as e:
                print(f"Row {idx + 2}: Unexpected error - {e}")
                error_count += 1
        
        print(f"\n{'='*50}")
        print(f"Summary:")
        print(f"  Successfully added: {success_count}")
        print(f"  Failed: {error_count}")
        print(f"{'='*50}")
        
    except Exception as e:
        print(f"Error reading Excel file: {e}")

def verify_upload():
    """Verify the questions were uploaded by listing them"""
    try:
        response = requests.get(f"{BASE_URL}/quiz-questions/")
        if response.status_code == 200:
            data = response.json()
            questions = data.get('questions', [])
            print(f"\nTotal questions in database: {len(questions)}")
            
            # Show first 3 questions as sample
            if questions:
                print("\nSample questions:")
                for q in questions[:3]:
                    print(f"  Q{q['Q.No']}: {q['Question'][:60]}...")
            return True
        else:
            print(f"Failed to verify upload: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"Cannot connect to server: {e}")
        return False

def list_sheets(excel_filepath):
    """List all sheet names in the Excel file"""
    try:
        xl_file = pd.ExcelFile(excel_filepath)
        print(f"Available sheets in '{excel_filepath}':")
        for i, sheet in enumerate(xl_file.sheet_names):
            print(f"  {i}: {sheet}")
        return xl_file.sheet_names
    except Exception as e:
        print(f"Error reading Excel file: {e}")
        return []

if __name__ == "__main__":
    # Check if backend is running
    try:
        response = requests.get(f"{BASE_URL}/health/")
        if response.status_code != 200:
            print("Warning: Backend health check failed")
    except requests.exceptions.RequestException:
        print("Error: Cannot connect to backend. Make sure it's running on http://localhost:8000")
        sys.exit(1)
    
    # Get Excel filename from command line or use default
    excel_file = sys.argv[1] if len(sys.argv) > 1 else EXCEL_FILE
    
    # Optionally list sheets if user wants to see them
    if len(sys.argv) > 2 and sys.argv[2] == "--list-sheets":
        list_sheets(excel_file)
        sys.exit(0)
    
    # Get sheet name/index from command line (default: first sheet)
    sheet = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    
    # Upload questions
    read_excel_and_upload(excel_file, sheet_name=sheet)
    
    # Verify
    verify_upload()