import os
import fitz
from docx import Document

def load_txt(path: str) -> str:
    with open(path, 'r', encoding='utf-8') as f:
        return f.read()

def load_pdf(path: str) -> str:
    doc = fitz.open(path)
    return ' '.join(page.get_text() for page in doc)

def load_docx(path: str) -> str:
    doc = Document(path)
    return ' '.join(p.text for p in doc.paragraphs if p.text.strip())

def load_document(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == '.txt':
        return load_txt(path)
    elif ext == '.pdf':
        return load_pdf(path)
    elif ext == '.docx':
        return load_docx(path)
    else:
        raise ValueError(f'Unsupported format: {ext}')

def load_all_documents(folder: str) -> list:
    docs = []
    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)
        if filename.endswith(('.txt', '.pdf', '.docx')):
            try:
                text = load_document(path)
                docs.append({'filename': filename, 'text': text, 'path': path})
                print(f'Loaded: {filename} ({len(text)} chars)')
            except Exception as e:
                print(f'Error loading {filename}: {e}')
    return docs