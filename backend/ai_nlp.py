import os
from dotenv import load_dotenv
load_dotenv()
from typing import Tuple, List, Dict
from google import genai
import json
import re

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY_KG"))

def generate_mermaid_code(entities: List[Dict], relations: List[Dict]) -> str:
    """Generates Mermaid.js flowchart code from entities and relations."""
    mermaid = "graph TD\n"
    for ent in entities:
        
        label = str(ent.get("label", "Entity")).replace('"', "'").replace("(", "[").replace(")", "]")
        mermaid += f'    {ent["id"]}["{label}"]\n'
    for rel in relations:
        mermaid += f'    {rel["source"]} -->|"{rel.get("type", "related")}"| {rel["target"]}\n'
    return mermaid

def robust_json_load(text: str) -> Dict:
    """Ultra-robust JSON extraction using greedy regex matching."""
    text = text.strip()
 
    try:
        match = re.search(r'(\{.*\})', text, re.DOTALL)
        if match:
            json_str = match.group(1)
            # Remove potential markdown code block markers inside the match if any
            json_str = json_str.replace("```json", "").replace("```", "").strip()
            return json.loads(json_str)
    except Exception:
        pass
   
    text = text.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(text)
    except Exception:
        print(f"[RECOVERY ERROR] Still failed to parse: {text[:100]}...")
        return {}

def extract_entities_relations(text: str) -> Tuple[List[Dict], List[Dict]]:
    """Uses Gemini 2.5-Flash with Version 4.2 logic."""
    
    prompt = f"""
    You are an expert data miner building a Knowledge Graph. 
    Analyze the text below and extract all major entities (Concepts, Organizations, People, Technologies, Key terms) and their relationships.
    
    CRITICAL RULES:
    1. You MUST extract at least 15 entities and 10 relations if possible.
    2. DO NOT return empty arrays. Extract real concepts from the text.
    3. Return output strictly adhering to this JSON schema (DO NOT use the examples below, extract from the text):
    
    {{
      "entities": [
        {{"id": "concept_1", "label": "Concept Name", "type": "Category"}}
      ],
      "relations": [
        {{"source": "concept_1", "target": "concept_2", "type": "Relationship"}}
      ]
    }}
    
    TEXT:
    {text[:15000]}
    """

    print(f"\n[DEBUG] [VERSION 4.4] Extracting Entities...")
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config={
                'temperature': 0.7, 
                'max_output_tokens': 8192,
                'response_mime_type': 'application/json'
            }
        )
        raw_text = response.text.strip()
        print(f"[DEBUG] RAW AI RESPONSE (len={len(raw_text)})")
        payload = robust_json_load(raw_text)
    except Exception as e:
        print(f"[ERROR] Gemini Extraction failed: {e}")
        return [], []

    entities = payload.get("entities", [])
    relations = payload.get("relations", [])
 
    for i, ent in enumerate(entities):
        if not ent.get("id"): ent["id"] = f"e_{i}"
        ent["id"] = str(ent["id"]).replace(" ", "_").replace("-", "_").lower()
        
    valid_ids = {ent["id"] for ent in entities}
        
    valid_relations = []
    for rel in relations:
        rel["source"] = str(rel.get("source", "")).replace(" ", "_").replace("-", "_").lower()
        rel["target"] = str(rel.get("target", "")).replace(" ", "_").replace("-", "_").lower()
        # Strictly verify the edge connects existing nodes
        if rel["source"] in valid_ids and rel["target"] in valid_ids:
            valid_relations.append(rel)

    return entities, valid_relations


def cross_document_alignment(texts: List[str]) -> Dict:
    """Analyze multiple documents using Version 4.2 logic."""
    if not texts:
        return {"homogeneity": "Unknown", "summary": "No text provided.", "similarities": [], "differences": []}

    docs = "\n\n".join([f"--- Doc {i+1} ---\n{t[:4000]}" for i, t in enumerate(texts)])
    prompt = f"""
    Compare the following documents. Provide a deep analysis.
    
    RETURN ONLY A JSON OBJECT. NO CONVERSATION.
    Structure:
    {{
      "homogeneity": "Homogenous" or "Heterogeneous",
      "summary": "Full detailed summary over 2-3 paragraphs",
      "similarities": ["bullet points"],
      "differences": ["bullet points"]
    }}
    
    DOCUMENTS:
    {docs}
    """

    print(f"\n[DEBUG] [VERSION 4.3] Running Document Alignment...")
    try:
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config={
                'temperature': 0.2, 
                'max_output_tokens': 8192,
                'response_mime_type': 'application/json'
            }
        )
        raw_text = response.text.strip()
        print(f"[DEBUG] RAW ALIGNMENT RESPONSE (len={len(raw_text)})")
        return robust_json_load(raw_text)
    except Exception as e:
        print(f"[ERROR] Gemini Alignment failed: {e}")
        return {"homogeneity": "Error", "summary": "Analysis failed.", "similarities": [], "differences": []}


def extract_entities_relations_batch(texts: List[str]) -> Tuple[List[Dict], List[Dict]]:
    all_ents = []
    all_rels = []
    for t in texts:
        e, r = extract_entities_relations(t)
        all_ents.extend(e)
        all_rels.extend(r)
    return list({e["id"]: e for e in all_ents}.values()), all_rels
