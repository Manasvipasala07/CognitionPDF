import os
from typing import List, Dict, Tuple
from dotenv import load_dotenv
from google import genai
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY_QA"))
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = os.getenv("PINECONE_ENV", "gcp-starter")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "pdf-rag-index")

pc = Pinecone(api_key=PINECONE_API_KEY, environment=PINECONE_ENV)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 150) -> List[str]:
    """
    Semantic-aware chunking using RecursiveCharacterTextSplitter.
    Prioritizes splitting on logical sections (paragraphs, headers).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ".", "?", "!", " ", ""]
    )
    return splitter.split_text(text)


def embed_chunks(chunks: List[str]) -> List[List[float]]:
    """Creates embeddings for text chunks using Hugging Face."""
    embeddings = embedding_model.encode(chunks, convert_to_numpy=True)
    return embeddings.tolist()


def store_in_pinecone(chunks: List[str], embeddings: List[List[float]], namespace: str = "default") -> None:
    """Stores chunks and embeddings in Pinecone."""
   
    try:
        existing_indexes = pc.list_indexes().names()
        if PINECONE_INDEX not in existing_indexes:
            print(f"Creating missing Pinecone index '{PINECONE_INDEX}'...")
            pc.create_index(
                name=PINECONE_INDEX, 
                dimension=384,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )
            import time
            time.sleep(15) 
    except Exception as e:
        raise RuntimeError(f"Pinecone Index Initialization Error: {e}")
        
    index = pc.Index(PINECONE_INDEX)
    
    vectors_to_upsert = []
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        vector_id = f"{namespace}_chunk_{i}"
        metadata = {"text": chunk, "chunk_index": i}
        vectors_to_upsert.append((vector_id, embedding, metadata))
  
    batch_size = 100
    for i in range(0, len(vectors_to_upsert), batch_size):
        batch = vectors_to_upsert[i:i + batch_size]
        index.upsert(vectors=batch, namespace=namespace)


def retrieve_relevant_chunks(query: str, top_k: int = 5, namespace: str = "default") -> List[str]:
    """Retrieves relevant chunks from Pinecone based on query."""
    query_embedding = embedding_model.encode([query])[0].tolist()
    index = pc.Index(PINECONE_INDEX)
    
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        namespace=namespace,
        include_metadata=True
    )
    
    relevant_chunks = [match["metadata"]["text"] for match in results["matches"]]
    return relevant_chunks


def generate_faqs(text: str, num_faqs: int = 5) -> List[Dict[str, str]]:
    """Generates FAQ-style questions and answers using RAG context."""
    
    print(f"[RAG] Generating {num_faqs} FAQs using Gemini 2.5-Flash...")
    prompt = f"""
    Based on the following document content, generate {num_faqs} important FAQ questions and answers.
    
    Document:
    {text[:4000]}
    
    Return STRICTLY as JSON format:
    {{
        "faqs": [
            {{"question": "...", "answer": "..."}},
            ...
        ]
    }}
    """
    
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config={'temperature': 0.3, 'max_output_tokens': 2048}
        )
        answer = response.text.strip()
        if "```json" in answer:
            answer = answer.split("```json")[-1].split("```")[0].strip()
        elif "```" in answer:
            answer = answer.split("```")[-1].split("```")[0].strip()
        
        result = json.loads(answer)
        print(f"[RAG] Generated {len(result.get('faqs', []))} FAQs.")
        return result.get("faqs", [])
    except Exception as e:
        print(f"[RAG ERROR] FAQ generation failed: {e}")
        return []


def agentic_query_rag(query: str, namespace: str = "default", top_k: int = 4) -> Dict[str, any]:
    """
    ADVANCED AGENTIC RAG (v2.0):
    1. Query Rewriting & Expansion (Multi-Query)
    2. Aggregated Retrieval
    3. AI Reranking (Cross-Encoder Logic)
    4. Guarded Synthesis
    5. Self-Evaluation (Faithfulness & Relevance)
    """
    print(f"\n[ADVANCED AGENTIC RAG] Analyzing input: '{query}'")
    
    plan_prompt = f"""
    You are a Strategic Search Agent. 
    1. Rewrite the user question to be more semantically clear for vector search.
    2. Generate 4 additional sub-queries to capture different angles of the topic.
    
    User Question: {query}
    
    Return ONLY a JSON object:
    {{"rewritten_query": "...", "sub_queries": ["...", "...", "...", "..."]}}
    """
    
    try:
        plan_res = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=plan_prompt,
            config={'temperature': 0.2, 'response_mime_type': 'application/json'}
        )
        plan = json.loads(plan_res.text.strip())
        search_queries = [plan["rewritten_query"]] + plan["sub_queries"]
        print(f"[ADVANCED AGENTIC RAG] Reasoning complete. Search queries: {len(search_queries)}")
    except Exception as e:
        print(f"[ADVANCED AGENTIC RAG] Planning failed: {e}")
        search_queries = [query]

    all_chunks = []
    for q in search_queries:
        chunks = retrieve_relevant_chunks(q, top_k=4, namespace=namespace)
        all_chunks.extend(chunks)
    
    unique_chunks = list(set(all_chunks))
    print(f"[ADVANCED AGENTIC RAG] Raw retrieval: {len(unique_chunks)} chunks.")

    rerank_prompt = f"""
    You are a Relevance Engine. Rank the following text chunks by their ability to answer the user's question accurately.
    Select the Top 6 most informative chunks.
    
    Question: {query}
    
    Chunks:
    {chr(10).join([f"ID {i}: {c}" for i, c in enumerate(unique_chunks[:18])])}
    
    Return ONLY a JSON object with the IDs of the top 6 chunks in order of relevance.
    Example: {{"top_ids": [4, 1, 0, 9, 2, 8]}}
    """
    
    reranked_chunks = []
    try:
        rerank_res = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=rerank_prompt,
            config={'temperature': 0.1, 'response_mime_type': 'application/json'}
        )
        top_ids = json.loads(rerank_res.text.strip()).get("top_ids", [])
        reranked_chunks = [unique_chunks[i] for i in top_ids if i < len(unique_chunks)]
        print(f"[ADVANCED AGENTIC RAG] Reranker selected {len(reranked_chunks)} high-quality chunks.")
    except Exception as e:
        print(f"[ADVANCED AGENTIC RAG] Reranking failed: {e}")
        reranked_chunks = unique_chunks[:6]

    context_text = "\n\n".join(reranked_chunks)
    synthesis_prompt = f"""
    You are a Knowledge Expert. Answer the question using ONLY the provided context. 
    If you cannot find the answer, say "Insufficient context."
    
    Question: {query}
    Context:
    {context_text}
    """
    
    final_answer = ""
    try:
        final_res = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=synthesis_prompt,
            config={'temperature': 0.2, 'max_output_tokens': 1500}
        )
        final_answer = final_res.text.strip()
    except Exception as e:
        return {"error": str(e)}

    eval_prompt = f"""
    You are an Auditor. Evaluate the answer provided below against the context and the question.
    Rate from 0 to 1.
    1. Faithfulness: Is the answer strictly grounded in the context (no hallucinations)?
    2. Relevance: Does the answer directly address the user's question?
    
    Question: {query}
    Context: {context_text[:2000]}
    Answer: {final_answer}
    
    Return ONLY JSON:
    {{"faithfulness": 0.95, "relevance": 0.98, "reasoning": "..."}}
    """
    
    metrics = {"faithfulness": 0.0, "relevance": 0.0, "reasoning": "Evaluation failed"}
    try:
        eval_res = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=eval_prompt,
            config={'temperature': 0.1, 'response_mime_type': 'application/json'}
        )
        metrics = json.loads(eval_res.text.strip())
        print(f"[ADVANCED AGENTIC RAG] Evaluation: Faithfulness={metrics['faithfulness']}, Relevance={metrics['relevance']}")
    except Exception as e:
        print(f"[ADVANCED AGENTIC RAG] Evaluation failed: {e}")

    return {
        "question": query,
        "answer": final_answer,
        "metrics": metrics,
        "agentic_steps": {
            "expanded_queries": search_queries,
            "total_retrieved": len(unique_chunks),
            "reranked_count": len(reranked_chunks)
        },
        "relevant_chunks": reranked_chunks
    }
