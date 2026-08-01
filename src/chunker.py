from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=['\n\n', '\n', '. ', ' ', ''],
    )
    return splitter.split_text(text)

def chunk_documents(docs: list) -> list:
    chunks = []
    for doc in docs:
        doc_chunks = chunk_text(doc['text'])
        for i, chunk in enumerate(doc_chunks):
            chunks.append({
                'id': f"{doc['filename']}_chunk_{i}",
                'text': chunk,
                'source': doc['filename'],
            })
    print(f'Total chunks created: {len(chunks)}')
    return chunks