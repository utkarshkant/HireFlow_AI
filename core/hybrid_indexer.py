"""
Hybrid search system combining BM25 (lexical) and vector (semantic) search.
Provides comprehensive candidate and job matching capabilities.

How the fusion works
--------------------
1. BM25 gives every document a keyword score (0 .. unbounded). We divide by the
   best score so the top keyword match becomes 1.0  ->  values in [0, 1].
2. Pinecone gives a cosine similarity for the closest vectors (already ~[0, 1]).
3. Both lists are merged by document ID (so one candidate appears only once) and
       combined_score = BM25_WEIGHT * bm25_norm + VECTOR_WEIGHT * vector_score
   A candidate found by only one engine simply gets 0 from the other.
"""

import re
from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from core.vector_store import VectorStore
from utils.utils import get_logger

logger = get_logger(__name__)

BM25_WEIGHT = 0.6
VECTOR_WEIGHT = 0.4


def tokenize(text: str) -> List[str]:
    """Lowercase and split into word tokens ("QuickBooks," -> "quickbooks"); keeps c++ / c#"""
    return re.findall(r"[a-z0-9+#]+", text.lower())


class HybridIndexer:
    """Combines BM25 keyword search with vector semantic search for better results"""

    def __init__(self, vector_store: Optional[VectorStore] = None,
                 bm25_weight: float = BM25_WEIGHT, vector_weight: float = VECTOR_WEIGHT):
        """Initialize both BM25 and vector search components.

        Pass an already-initialized VectorStore to share one Pinecone connection
        across the app (dependency injection); otherwise one is created here.
        """
        if vector_store is None:
            vector_store = VectorStore()
            vector_store.initialize()   # Set up Pinecone vector store
        self.vector_store = vector_store

        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight

        self.bm25_resumes = None        # BM25 index for resumes
        self.bm25_jds = None            # BM25 index for job descriptions
        self.resume_docs: List[Document] = []   # Documents behind the resume BM25 index
        self.jd_docs: List[Document] = []       # Documents behind the JD BM25 index

    # to read the indexed texts / counts
    @property
    def resume_texts(self) -> List[str]:
        return [d.page_content for d in self.resume_docs]

    @property
    def jd_texts(self) -> List[str]:
        return [d.page_content for d in self.jd_docs]

    # indexing

    @staticmethod
    def merge_docs(existing: List[Document], new: List[Document], id_key: str) -> List[Document]:
        """Add new docs to existing ones; a doc with the same ID replaces the old copy"""
        by_id = {d.metadata.get(id_key): d for d in existing}
        for d in new:
            by_id[d.metadata.get(id_key)] = d
        return list(by_id.values())

    def index_resumes(self, resumes: List[Document], append: bool = False) -> bool:
        """Index resumes for both keyword and semantic search.

        append=False rebuilds the index from these resumes only;
        append=True adds them to what is already indexed (used for uploads).
        """
        resumes = [r for r in resumes if r.page_content.strip()]
        if not resumes:
            return False

        try:
            self.resume_docs = (self.merge_docs(self.resume_docs, resumes, "candidate_id")
                                if append else resumes)

            # BM25 has no "add" operation, so rebuild it over all indexed resumes
            self.bm25_resumes = BM25Okapi([tokenize(d.page_content) for d in self.resume_docs])

            # Add (only the new) resumes to the vector store if available
            if self.vector_store.is_ready():
                self.vector_store.add_resumes(resumes)

            return True

        except Exception as e:
            logger.error(f"Resume indexing failed: {e}")
            return False

    def index_job_descriptions(self, job_descriptions: List[Document], append: bool = False) -> bool:
        """Index job descriptions for both keyword and semantic search"""
        job_descriptions = [j for j in job_descriptions if j.page_content.strip()]
        if not job_descriptions:
            return False

        try:
            self.jd_docs = (self.merge_docs(self.jd_docs, job_descriptions, "jd_id")
                            if append else job_descriptions)
            self.bm25_jds = BM25Okapi([tokenize(d.page_content) for d in self.jd_docs])

            if self.vector_store.is_ready():
                self.vector_store.add_job_descriptions(job_descriptions)

            return True

        except Exception as e:
            logger.error(f"Job description indexing failed: {e}")
            return False

    # search

    def search_resumes(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search resumes using both BM25 and vector search, then combine results"""
        if not self.bm25_resumes:
            return []

        try:
            bm25_scores = self.bm25_resumes.get_scores(tokenize(query))

            # Vector search (if available) - VectorStore filters to type == "resume"
            vector_results = []
            if self.vector_store.is_ready():
                vector_results = self.vector_store.search_resumes(query, top_k * 2)
                logger.info(f"Vector search returned {len(vector_results)} results for query: {query[:50]}...")

            return self.combine_results(bm25_scores, vector_results, top_k, is_jd=False)

        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []

    def search_job_descriptions(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search job descriptions using both BM25 and vector search, then combine results"""
        if not self.bm25_jds:
            return []

        try:
            bm25_scores = self.bm25_jds.get_scores(tokenize(query))

            vector_results = []
            if self.vector_store.is_ready():
                vector_results = self.vector_store.search_job_descriptions(query, top_k * 2)

            return self.combine_results(bm25_scores, vector_results, top_k, is_jd=True)

        except Exception as e:
            logger.error(f"JD search failed: {e}")
            return []

    def combine_results(self, bm25_scores: List[float], vector_results: List[Dict],
                        top_k: int, is_jd: bool) -> List[Dict[str, Any]]:
        """Merge BM25 keyword and vector semantic results into one ranked list"""
        id_key = "jd_id" if is_jd else "candidate_id"
        docs = self.jd_docs if is_jd else self.resume_docs
        merged: Dict[str, Dict[str, Any]] = {}

        def entry_for(doc_id: str, text: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
            if doc_id not in merged:
                merged[doc_id] = {
                    id_key: doc_id,
                    'text': text,
                    'metadata': metadata,
                    'bm25_score': 0.0,      # normalized keyword score [0, 1]
                    'vector_score': 0.0,    # cosine similarity
                }
            return merged[doc_id]

        # 1) BM25 results, normalized so the best keyword match = 1.0
        max_bm25 = float(max(bm25_scores)) if len(bm25_scores) else 0.0
        if max_bm25 > 0:
            for doc, score in zip(docs, bm25_scores):
                if score > 0:
                    meta = dict(doc.metadata)
                    entry = entry_for(meta.get(id_key), doc.page_content, meta)
                    entry['bm25_score'] = float(score) / max_bm25

        # 2) Vector results (cosine similarity is already on a 0-1 scale)
        for vec in vector_results:
            meta = {k: v for k, v in vec.get('metadata', {}).items() if k != 'page_content'}
            entry = entry_for(meta.get(id_key), vec.get('page_content', ''), meta)
            entry['vector_score'] = float(vec.get('score', 0.0))

        # 3) Weighted fusion
        for entry in merged.values():
            entry['combined_score'] = (self.bm25_weight * entry['bm25_score'] +
                                       self.vector_weight * entry['vector_score'])
            entry['score'] = entry['combined_score']
            meta = entry['metadata']
            if is_jd:
                entry['title'] = meta.get('title', 'Unknown Job')
            else:
                entry['name'] = meta.get('name', 'Unknown Candidate')
                entry['skills'] = meta.get('skills', [])
                entry['location'] = meta.get('location', 'Unknown')
                entry['experience'] = meta.get('experience')

        results = sorted(merged.values(), key=lambda x: x['combined_score'], reverse=True)
        return results[:top_k]

    def get_index_stats(self) -> Dict[str, Any]:
        """Get status of BM25 and vector search components"""
        return {
            'resumes_indexed': len(self.resume_docs),
            'jds_indexed': len(self.jd_docs),
            'resumes_ready': bool(self.bm25_resumes),
            'jds_ready': bool(self.bm25_jds),
            'vector_store_ready': self.vector_store.is_ready(),
            'hybrid_ready': bool(self.bm25_resumes) and self.vector_store.is_ready()
        }
