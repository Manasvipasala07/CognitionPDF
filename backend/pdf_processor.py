import fitz  
import re

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extracts text from a PDF file using PyMuPDF."""
    text = ""
    try:
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text += page.get_text()
    except Exception as e:
        print(f"Error extracting PDF: {e}")
    return text

def clean_text(text: str) -> str:
    """Cleans and normalizes extracted text."""
 
    text = re.sub(r'\s+', ' ', text)
  
    text = re.sub(r'[^\w\s.,!?;-]', '', text)
    return text.strip()
