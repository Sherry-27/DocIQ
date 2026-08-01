import os
import json
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))

MODEL = 'gemini-2.0-flash'

def build_prompt(question: str, chunks: list) -> str:
    context_lines = []
    for chunk in chunks:
        context_lines.append(f"[Source: {chunk['source']}]\n{chunk['text']}")
    context_block = '\n\n'.join(context_lines)

    return f'''You are DocIQ, an enterprise document intelligence assistant.
Answer questions strictly based on the context provided below.

Rules:
1. ONLY use information from the CONTEXT section.
2. If the answer is not in the context, say: "I could not find that information in the provided documents."
3. Always end your answer with a SOURCES section listing the filenames used.
4. Be concise and direct.

--- CONTEXT ---
{context_block}
--- END CONTEXT ---

Question: {question}
Answer:'''

def generate_answer(question: str, chunks: list) -> str:
    prompt = build_prompt(question, chunks)
    model = genai.GenerativeModel(MODEL)
    response = model.generate_content(prompt)
    return response.text

def stream_answer(question: str, chunks: list):
    prompt = build_prompt(question, chunks)
    model = genai.GenerativeModel(MODEL)
    response = model.generate_content(prompt, stream=True)

    for chunk in response:
        if chunk.text:
            yield f'data: {json.dumps({"token": chunk.text})}\n\n'

    sources = [{'source': c['source'], 'preview': c['text'][:150]} for c in chunks]
    yield f'data: {json.dumps({"sources": sources})}\n\n'
    yield f'data: {json.dumps({"done": True})}\n\n'