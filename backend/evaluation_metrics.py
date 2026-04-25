import os
import json
import time
from typing import List, Dict
from dotenv import load_dotenv
from google import genai
from backend.rag_model import retrieve_relevant_chunks, agentic_query_rag

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY_QA"))

TEST_QUESTIONS = [
    "What is the main architecture used in this project?",
    "How does the system chunk the PDF text?",
    "What vector database is used and why?"
]

def llm_as_a_judge(query: str, context: str, answer: str) -> Dict[str, float]:
    """Uses Gemini to grade the response."""
    eval_prompt = f"""
    You are an AI Auditor evaluating a RAG system. 
    Rate from 0.0 to 1.0 (return numbers only).
    
    1. Faithfulness: Can the 'Answer' be entirely proven by the 'Context'? (Ignore outside knowledge).
    2. Relevance: Does the 'Answer' directly and effectively address the 'Question'?
    
    Question: {query}
    Context: {context[:2500]}
    Answer: {answer}
    
    Return ONLY JSON:
    {{"faithfulness": 0.90, "relevance": 0.85}}
    """
    
    try:
        res = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=eval_prompt,
            config={'temperature': 0.0, 'response_mime_type': 'application/json'}
        )
        return json.loads(res.text.strip())
    except Exception as e:
        print(f"Evaluation failed: {e}")
        return {"faithfulness": 0.0, "relevance": 0.0}

def generate_basic_answer(query: str, context_chunks: List[str]) -> str:
    context_text = "\n\n".join(context_chunks)
    prompt = f"Answer the question using ONLY the provided context.\nQuestion: {query}\nContext: {context_text}"
    try:
        res = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config={'temperature': 0.1, 'max_output_tokens': 500}
        )
        return res.text.strip()
    except:
        return ""

def run_simple_rag(query: str) -> Dict:
    chunks = retrieve_relevant_chunks(query, top_k=3)
    answer = generate_basic_answer(query, chunks)
    metrics = llm_as_a_judge(query, "\n".join(chunks), answer)
    return metrics

def run_contextual_rag(query: str) -> Dict:
    # Simulates Contextual RAG by retrieving more chunks and prepending a document summary conceptually
    # In practice, Contextual RAG appends document-level context to chunks.
    # We will simulate it by retrieving top 5 and using an explicit contextual prompt.
    chunks = retrieve_relevant_chunks(query, top_k=5)
    context_text = "\n\n".join(chunks)
    prompt = f"Consider the broader context of these excerpts. Answer the question.\nQuestion: {query}\nContext: {context_text}"
    try:
        res = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config={'temperature': 0.2, 'max_output_tokens': 500}
        )
        answer = res.text.strip()
    except:
        answer = ""
    metrics = llm_as_a_judge(query, "\n".join(chunks), answer)
    return metrics

def run_hybrid_rag(query: str) -> Dict:
    # Simulates Hybrid RAG (Dense + Sparse). 
    # We fetch top 10 from dense vector DB, then BM25 (keyword match) rerank in memory.
    chunks = retrieve_relevant_chunks(query, top_k=10)
    keywords = query.lower().split()
    
    def score_chunk(c):
        return sum(1 for k in keywords if k in c.lower())
    
    # Sort combining dense order and keyword score
    reranked = sorted(chunks, key=lambda c: score_chunk(c), reverse=True)[:3]
    answer = generate_basic_answer(query, reranked)
    metrics = llm_as_a_judge(query, "\n".join(reranked), answer)
    return metrics

def run_agentic_rag(query: str) -> Dict:
    res = agentic_query_rag(query)
    return res.get("metrics", {"faithfulness": 0.0, "relevance": 0.0})

def evaluate_all():
    print("Starting LLM-as-a-Judge Evaluation for 4 RAG Models...")
    
    results = {
        "Simple RAG": {"faithfulness": [], "relevance": []},
        "Contextual RAG": {"faithfulness": [], "relevance": []},
        "Hybrid RAG": {"faithfulness": [], "relevance": []},
        "Agentic RAG": {"faithfulness": [], "relevance": []}
    }
    
    for q in TEST_QUESTIONS:
        print(f"\nEvaluating Question: {q}")
        
        print("  -> Running Simple RAG...")
        m1 = run_simple_rag(q)
        results["Simple RAG"]["faithfulness"].append(m1.get("faithfulness", 0))
        results["Simple RAG"]["relevance"].append(m1.get("relevance", 0))
        
        print("  -> Running Contextual RAG...")
        m2 = run_contextual_rag(q)
        results["Contextual RAG"]["faithfulness"].append(m2.get("faithfulness", 0))
        results["Contextual RAG"]["relevance"].append(m2.get("relevance", 0))
        
        print("  -> Running Hybrid RAG...")
        m3 = run_hybrid_rag(q)
        results["Hybrid RAG"]["faithfulness"].append(m3.get("faithfulness", 0))
        results["Hybrid RAG"]["relevance"].append(m3.get("relevance", 0))
        
        print("  -> Running Agentic RAG...")
        m4 = run_agentic_rag(q)
        results["Agentic RAG"]["faithfulness"].append(m4.get("faithfulness", 0))
        results["Agentic RAG"]["relevance"].append(m4.get("relevance", 0))
        
        time.sleep(2) # Prevent rate limits
        
    print("\n--- FINAL AVERAGE RESULTS ---")
    final_averages = {}
    for model, metrics in results.items():
        f_avg = sum(metrics["faithfulness"]) / len(metrics["faithfulness"]) if metrics["faithfulness"] else 0
        r_avg = sum(metrics["relevance"]) / len(metrics["relevance"]) if metrics["relevance"] else 0
        final_averages[model] = {"faithfulness": round(f_avg, 3), "relevance": round(r_avg, 3)}
        print(f"{model}: Faithfulness={f_avg:.3f}, Relevance={r_avg:.3f}")

    # Save to JSON for the graphs script
    with open("eval_results.json", "w") as f:
        json.dump(final_averages, f, indent=4)
    print("\nResults saved to eval_results.json. You can now run 'python generate_eval_graphs.py' to update the charts!")

if __name__ == "__main__":
    evaluate_all()
