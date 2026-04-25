import os
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import shutil
from tempfile import mkdtemp

from backend.pdf_processor import extract_text_from_pdf, clean_text
from backend.ai_nlp import extract_entities_relations_batch, cross_document_alignment, generate_mermaid_code
from utils.graph_builder import build_knowledge_graph, graph_to_json
from backend.rag_model import chunk_text, embed_chunks, store_in_pinecone, generate_faqs, agentic_query_rag

app = FastAPI(title="PDF → Knowledge Graph")
print("\n" + "="*40)
print("SERVER STARTED - VERSION 4.0 (ACTIVE)")
print("="*40 + "\n")

app.mount("/frontend", StaticFiles(directory="frontend"), name="frontend")

@app.get("/")
async def root():
    return FileResponse("frontend/index.html")

@app.post("/upload_pdf")
def upload_pdf(pdfs: List[UploadFile] = File(...)):
    print(f"\n[ROUTE] /upload_pdf received {len(pdfs)} files.")
    texts = []
    for pdf in pdfs:
        if pdf.content_type != "application/pdf":
            raise HTTPException(status_code=400, detail=f"File {pdf.filename} is not a PDF")
        temp_dir = mkdtemp()
        file_path = os.path.join(temp_dir, pdf.filename)
        with open(file_path, "wb") as f:
            shutil.copyfileobj(pdf.file, f)
        raw_text = extract_text_from_pdf(file_path)
        texts.append(clean_text(raw_text))

    try:
        entities, relations = extract_entities_relations_batch(texts)
        graph = build_knowledge_graph(entities, relations)
        alignment = cross_document_alignment(texts)

        response = {
            "summary": alignment.get("summary", ""),
            "homogeneity": alignment.get("homogeneity", "Unknown"),
            "similarities": alignment.get("similarities", []),
            "differences": alignment.get("differences", []),
            "entities": entities,
            "relations": relations,
            "graph": graph_to_json(graph),
            "mermaid": generate_mermaid_code(entities, relations)
        }

        return JSONResponse(content=response)
    except Exception as e:
        error_msg = str(e)
        if "quota" in error_msg.lower() or "429" in error_msg:
            raise HTTPException(status_code=429, detail="Gemini Quota Exceeded: Your API key has run out of resources.")
        if "api_key" in error_msg.lower() or "401" in error_msg or "invalid" in error_msg.lower():
            raise HTTPException(status_code=401, detail="Authentication Error: Your Gemini or Pinecone API key is invalid or missing in the .env file. Please add valid keys and restart.")
        raise HTTPException(status_code=500, detail=f"Processing Error: {error_msg}")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/initialize_rag")
def initialize_rag(pdfs: List[UploadFile] = File(...)):
    print(f"\n[ROUTE] /initialize_rag received {len(pdfs)} files.")
    """Initialize RAG system by storing PDF chunks in Pinecone."""
    all_chunks = []
    all_embeddings = []
    file_names = []
    
    for pdf in pdfs:
        if pdf.content_type != "application/pdf":
            raise HTTPException(status_code=400, detail="Only PDF uploads are supported.")
        temp_dir = mkdtemp()
        file_path = os.path.join(temp_dir, pdf.filename)
        with open(file_path, "wb") as f:
            shutil.copyfileobj(pdf.file, f)
        raw_text = extract_text_from_pdf(file_path)
        text = clean_text(raw_text)
        
        chunks = chunk_text(text, chunk_size=500, overlap=100)
        embeddings = embed_chunks(chunks)
        all_chunks.extend(chunks)
        all_embeddings.extend(embeddings)
        file_names.append(pdf.filename)

    try:
        namespace = "batch_rag_" + str(hash("".join(file_names)))[-8:]
        store_in_pinecone(all_chunks, all_embeddings, namespace=namespace)
        
        return {
            "status": "RAG initialized",
            "filenames": file_names,
            "namespace": namespace,
            "chunks_stored": len(all_chunks)
        }
    except Exception as e:
        error_msg = str(e)
        if "quota" in error_msg.lower() or "429" in error_msg:
            raise HTTPException(status_code=429, detail="Gemini Quota Exceeded: Your API key has run out of resources.")
        if "api_key" in error_msg.lower() or "401" in error_msg or "invalid" in error_msg.lower():
            raise HTTPException(status_code=401, detail="Authentication Error: Your Gemini or Pinecone API key is invalid or missing in the .env file.")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate_faqs")
def generate_faqs_endpoint(pdfs: List[UploadFile] = File(...), num_faqs: int = 5):
    print(f"\n[ROUTE] /generate_faqs received {len(pdfs)} files.")
    """Generate FAQ-style questions and answers from uploaded PDFs."""
    combined_text = ""
    file_names = []
    
    for pdf in pdfs:
        if pdf.content_type != "application/pdf":
            raise HTTPException(status_code=400, detail="Only PDF uploads are supported.")
        temp_dir = mkdtemp()
        file_path = os.path.join(temp_dir, pdf.filename)
        with open(file_path, "wb") as f:
            shutil.copyfileobj(pdf.file, f)
        raw_text = extract_text_from_pdf(file_path)
        combined_text += f"\n\n--- {pdf.filename} ---\n" + clean_text(raw_text)
        file_names.append(pdf.filename)

    try:
        faqs = generate_faqs(combined_text, num_faqs=num_faqs)
        
        return {
            "filenames": file_names,
            "faqs": faqs,
            "count": len(faqs)
        }
    except Exception as e:
        error_msg = str(e)
        if "quota" in error_msg.lower() or "429" in error_msg:
            raise HTTPException(status_code=429, detail="Gemini Quota Exceeded: Your API key has run out of resources.")
        if "api_key" in error_msg.lower() or "401" in error_msg or "invalid" in error_msg.lower():
            raise HTTPException(status_code=401, detail="Authentication Error: Your Gemini API key is invalid or missing in the .env file.")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query_rag")
def query_rag_endpoint(query: str, namespace: str = "default", top_k: int = 3):
    """Query the RAG system with an agentic reasoning loop."""
    try:
        from backend.rag_model import agentic_query_rag
        result = agentic_query_rag(query, namespace=namespace, top_k=top_k)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error querying Agentic RAG: {str(e)}")
