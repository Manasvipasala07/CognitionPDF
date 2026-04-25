import networkx as nx
from typing import List, Dict

def build_knowledge_graph(entities: List[Dict], relations: List[Dict]) -> nx.Graph:
    """Constructs a NetworkX graph from entities and relations."""
    G = nx.Graph()
    
    for ent in entities:
        G.add_node(ent["id"], label=ent.get("label", "Entity"), type=ent.get("type", "Unknown"))
        
    for rel in relations:
        G.add_edge(rel["source"], rel["target"], type=rel.get("type", "related"))
        
    return G

def graph_to_json(G: nx.Graph) -> List[Dict]:
    """Converts a NetworkX graph to a Cytoscape-compatible JSON format."""
    elements = []
    for node, data in G.nodes(data=True):
        elements.append({
            "data": {
                "id": node,
                "label": data.get("label", node),
                "type": data.get("type", "Unknown")
            }
        })
    for source, target, data in G.edges(data=True):
        elements.append({
            "data": {
                "id": f"{source}-{target}",
                "source": source,
                "target": target,
                "type": data.get("type", "related")
            }
        })
    return elements
