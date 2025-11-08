# rag.py
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
import numpy as np
import pandas as pd
from typing import List, Tuple

EMBED_MODEL = "all-MiniLM-L6-v2"

class SimpleRAG:
    def __init__(self, texts: List[str], model_name: str = EMBED_MODEL):
        self.texts = texts
        self.model = SentenceTransformer(model_name)
        self.embs = self.model.encode(texts, show_progress_bar=False)
        # use cosine similarity via NearestNeighbors with metric='cosine'
        self.nn = NearestNeighbors(n_neighbors=min(5, len(self.embs)), metric='cosine').fit(self.embs)

    def query(self, query_text: str, topk: int = 3) -> List[Tuple[str, float]]:
        q_emb = self.model.encode([query_text])[0]
        dists, idxs = self.nn.kneighbors([q_emb], n_neighbors=min(topk, len(self.embs)))
        results = []
        for dist, idx in zip(dists[0], idxs[0]):
            # convert distance->score
            score = 1 - dist
            results.append((self.texts[idx], float(score)))
        return results

# utility to build a RAG store from a CSV of events or from a list
def build_rag_from_events(events_df: pd.DataFrame, text_col: str = 'note') -> SimpleRAG:
    texts = events_df[text_col].astype(str).tolist()
    return SimpleRAG(texts)
