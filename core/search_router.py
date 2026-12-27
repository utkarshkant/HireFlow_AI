"""
Intelligent search routing system using LangChain RunnableBranch.
Routes queries to shallow or deep search based on complexity and LLM analysis.

    inputs --> [decide route once] --> RunnableBranch --+--> shallow_search (vector only)
                                                        +--> deep_search    (multi-query + hybrid + RRF + LLM rerank)
"""

from typing import Dict, Any, List, Optional
import re
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from core.hybrid_indexer import HybridIndexer
from core.vector_store import VectorStore
from utils.multi_query import MultiQueryGenerator
from utils.config import GOOGLE_API_KEY, LLM_MODEL
from utils.utils import get_logger

logger = get_logger(__name__)

RRF_K = 60  # Standard Reciprocal Rank Fusion constant


class SearchRouter:
    """Routes search queries to appropriate search strategy (shallow vs deep)"""

    def __init__(self, hybrid_indexer: Optional[HybridIndexer] = None,
                 vector_store: Optional[VectorStore] = None):
        """Pass in the HybridIndexer that already holds the indexed resumes.

        (A brand-new HybridIndexer has an empty BM25 index, so searching it
        would always return nothing.)
        """
        self.hybrid_indexer = hybrid_indexer or HybridIndexer(vector_store)
        self.vector_store = vector_store or self.hybrid_indexer.vector_store
        self.multi_query = MultiQueryGenerator()

        self.llm = None
        if GOOGLE_API_KEY:
            try:
                self.llm = ChatGoogleGenerativeAI(
                    model=LLM_MODEL,
                    google_api_key=GOOGLE_API_KEY,
                    temperature=0.1
                )
            except Exception as e:
                logger.warning(f"Router LLM unavailable: {e}")

        self.search_chain = self.build_search_chain()

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def format_result(result: Dict[str, Any], search_type: str, query: str) -> Dict[str, Any]:
        """Give shallow and deep results the same shape"""
        metadata = {k: v for k, v in result.get('metadata', {}).items() if k != 'page_content'}
        return {
            'candidate_id': result.get('candidate_id', metadata.get('candidate_id', 'unknown')),
            'name': result.get('name', metadata.get('name', 'Unknown')),
            'score': result.get('score', 0.0),
            'text': result.get('text', result.get('page_content', '')),
            'metadata': metadata,
            'search_type': search_type,
            'source_query': query,
            'query_count': result.get('query_count', 1),
            'llm_reranked': result.get('llm_reranked', False),
        }

    def reciprocal_rank_fusion(self, ranked_lists: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """Fuse several ranked lists: score(doc) = sum over lists of 1 / (RRF_K + rank)"""
        fused: Dict[str, Dict[str, Any]] = {}
        for results in ranked_lists:
            for rank, result in enumerate(results, start=1):
                cid = result['candidate_id']
                if cid not in fused:
                    fused[cid] = {**result, 'rrf_score': 0.0, 'query_count': 0}
                fused[cid]['rrf_score'] += 1.0 / (RRF_K + rank)
                fused[cid]['query_count'] += 1
        for item in fused.values():
            item['score'] = item['rrf_score']
        return sorted(fused.values(), key=lambda x: x['rrf_score'], reverse=True)

    # ------------------------------------------------------------------ chain

    def build_search_chain(self):
        """Build the RunnableBranch search chain"""

        def shallow_search(inputs: Dict[str, Any]) -> Dict[str, Any]:
            """Fast vector-only search (falls back to keyword/hybrid search if Pinecone is down)"""
            query = inputs["query"]
            top_k = inputs.get("top_k", 5)
            filters = inputs.get("filters")

            try:
                if self.vector_store.is_ready():
                    results = self.vector_store.search_resumes(query, top_k, filters)
                    search_type = "shallow_vector"
                else:
                    results = self.hybrid_indexer.search_resumes(query, top_k)
                    search_type = "shallow_keyword"
            except Exception as e:
                logger.error(f"Shallow search failed: {e}")
                results, search_type = [], "shallow_failed"

            return {
                "results": [self.format_result(r, search_type, query) for r in results],
                "search_type": search_type,
                "query": query,
                "top_k": top_k
            }

        def deep_search(inputs: Dict[str, Any]) -> Dict[str, Any]:
            """Comprehensive search: multi-query -> hybrid search per query -> RRF -> LLM rerank"""
            query = inputs["query"]
            top_k = inputs.get("top_k", 5)
            jd_context = inputs.get("jd_context", "")

            try:
                # 1. Multi-query: the original query plus LLM-written variations
                queries = [query] + [q for q in self.multi_query.generate_queries(query, 3) if q != query]
                logger.info(f"Deep search queries: {queries}")

                # 2. Hybrid (BM25 + vector) search for every query
                ranked_lists = [self.hybrid_indexer.search_resumes(q, top_k * 2) for q in queries]

                # 3. Reciprocal Rank Fusion across the queries
                fused = self.reciprocal_rank_fusion(ranked_lists)[: top_k * 2]

                # 4. LLM reranking of the fused shortlist
                if fused and self.llm:
                    fused = self.llm_rerank(fused, query, jd_context)

                results = fused[:top_k]
                return {
                    "results": [self.format_result(r, "deep_hybrid_reranked", query) for r in results],
                    "search_type": "deep_hybrid_reranked",
                    "query": query,
                    "queries_used": queries,
                    "top_k": top_k
                }

            except Exception as e:
                logger.error(f"Deep search failed: {e}")
                return shallow_search(inputs)   # shallow never calls deep, so no loop

        def route_search(inputs: Dict[str, Any]) -> str:
            """Route to appropriate search strategy based on query complexity and user preference"""
            query = inputs.get("query", "")
            search_mode = inputs.get("search_mode", "auto")

            if search_mode in ("shallow", "deep"):
                return search_mode

            if self.llm:
                try:
                    routing_prompt = f"""
                    Analyze this search query and determine if it needs deep search or shallow search.

                    Query: "{query}"

                    Choose:
                    - "shallow" for simple, specific queries (e.g., "accountant", "Python developer")
                    - "deep" for complex, nuanced queries (e.g., "senior accountant with QuickBooks and tax experience")

                    Return only "shallow" or "deep".
                    """
                    decision = self.llm.invoke(routing_prompt).text.strip().lower().strip('"\'.')
                    if decision in ("shallow", "deep"):
                        return decision
                except Exception as e:
                    logger.warning(f"LLM routing failed, using word-count heuristic: {e}")

            # Heuristic fallback: short queries are "simple"
            return "shallow" if len(query.split()) <= 3 else "deep"

        # Decide the route ONCE and store it in the inputs as "route",
        # then branch on it (so the routing LLM is called only one time).
        chain = RunnablePassthrough.assign(route=RunnableLambda(route_search)) | RunnableBranch(
            (lambda x: x["route"] == "shallow", RunnableLambda(shallow_search)),
            RunnableLambda(deep_search)  # default branch = deep
        )
        return chain

    def llm_rerank(self, results: List[Dict], query: str, jd_context: str) -> List[Dict]:
        """Use LLM to intelligently rerank search results"""
        if not results or not self.llm:
            return results

        try:
            candidates_info = []
            for i, result in enumerate(results):
                snippet = " ".join(result.get('text', '').split())[:400]
                candidates_info.append(f"{i+1}. {result.get('name', 'Unknown')}: {snippet}")

            rerank_prompt = f"""
            You are an expert recruiter. Given a job search query and candidate results, rerank the candidates by their fit for the role.

            Search Query: "{query}"
            Job Context: "{jd_context if jd_context else 'General search'}"

            Candidates (resume excerpts):
            {chr(10).join(candidates_info)}

            Instructions:
            1. Consider the search query and job context
            2. Reorder ALL candidates from best to worst fit
            3. Return only the numbers in the new order, comma separated (e.g., "3,1,2,4,5")

            Reranked order:
            """

            response = self.llm.invoke(rerank_prompt)
            numbers = [int(x) for x in re.findall(r"\d+", response.text)]

            # Keep valid, unique numbers in the LLM's order; append any it forgot
            order = []
            for num in numbers:
                if 1 <= num <= len(results) and (num - 1) not in order:
                    order.append(num - 1)
            order += [i for i in range(len(results)) if i not in order]

            reranked = []
            for rank, idx in enumerate(order, start=1):
                item = dict(results[idx])
                item['llm_reranked'] = True
                item['llm_rank'] = rank
                reranked.append(item)
            return reranked

        except Exception as e:
            logger.warning(f"LLM rerank failed, keeping fused order: {e}")
            return results

    def search(self, query: str, top_k: int = 5, filters: Optional[Dict] = None,
               search_mode: str = "auto", jd_context: str = "") -> Dict[str, Any]:
        """Execute search with routing between shallow and deep strategies"""

        inputs = {
            "query": query,
            "top_k": top_k,
            "filters": filters,
            "search_mode": search_mode,
            "jd_context": jd_context
        }

        try:
            return self.search_chain.invoke(inputs)

        except Exception as e:
            logger.error(f"Search chain failed: {e}")
            return {
                "results": [],
                "search_type": "fallback",
                "query": query,
                "top_k": top_k,
                "error": str(e)
            }

    def get_search_stats(self) -> Dict[str, Any]:
        """Get search router statistics"""
        return {
            "llm_available": self.llm is not None,
            "vector_store_ready": self.vector_store.is_ready(),
            "hybrid_indexer_ready": self.hybrid_indexer.get_index_stats()['hybrid_ready'],
            "search_modes": ["auto", "shallow", "deep"]
        }
