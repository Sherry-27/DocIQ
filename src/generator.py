import os
import json
from groq import Groq
from dotenv import load_dotenv

load_dotenv(override=True)

client = Groq(api_key=os.getenv('GROQ_API_KEY'))
MODEL = 'llama-3.1-8b-instant'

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
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{'role': 'user', 'content': prompt}],
        temperature=0,
    )
    return response.choices[0].message.content

def stream_answer(question: str, chunks: list):
    prompt = build_prompt(question, chunks)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{'role': 'user', 'content': prompt}],
        temperature=0,
        stream=True,
    )
    for chunk in response:
        token = chunk.choices[0].delta.content
        if token:
            yield f'data: {json.dumps({"token": token})}\n\n'

    sources = [{'source': c['source'], 'preview': c['text'][:150]} for c in chunks]
    yield f'data: {json.dumps({"sources": sources})}\n\n'
    yield f'data: {json.dumps({"done": True})}\n\n'