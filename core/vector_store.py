"""
Pinecone vector database manager for semantic search.
Handles document embedding, indexing, and similarity search.
"""

import time
from typing import Dict, Any, List
from pinecone import Pinecone, ServerlessSpec
from utils.utils import get_embeddings
from utils.config import (
    PINECONE_API_KEY, 
    PINECONE_INDEX_NAME,
    PINECONE_DIMENSION,
    PINECONE_METRIC,
)
from utils.utils import get_logger, is_quota_error

logger = get_logger(__name__)

class VectorStore:
    """Manages Pinecone client and components"""

    def __init__(self):
        """Initialize Pinecone client and components"""
        self.client = None          # Pinecone client instance
        self.index = None           # Pinecone index
        self.embeddings = None      # Google embedding model
        self._ready = None          # Status ready flag

    def initialize(self) -> bool:
        """Set up Pinecone client, index, and embedding model"""
        try:
            if not PINECONE_API_KEY:
                logger.warning("PINECONE_API_KEY is not set")
                return

            # create Pinecone client
            self.client = Pinecone(api_key=PINECONE_API_KEY)
            logger.info("Pinecone client created successfully")
            
            # ensure index exists
            if not self.ensure_index():
                logger.error("Failed to ensure that index exists")
                return False

            # get embeddings
            self.embeddings = get_embeddings()
            if not self.embeddings:
                logger.error("Failed to get embeddings")
                return False
            
            # get index
            self.index = self.client.Index(PINECONE_API_KEY)
            logger.info("Vector store initialization completed successfully")

            self._ready = True
            return True

        except Exception as e:
            logger.error(f"Vector store initialization failed: {e}")
            self._ready = False
            return False       

    def ensure_index(self) -> bool:
        """Create a Pinecone index if it does not exist."""
        try:
            if not self.client:
                logger.error("Pinecone client is not initialized")
                return False

            # check if index exists
            existing_indexes = [index.name for index in self.client.list_indexes()]
            if PINECONE_INDEX_NAME in existing_indexes:
                # get index info
                index_info = self.client.describe_index(PINECONE_INDEX_NAME)
                current_dimension = index_info.dimension

                if current_dimension != PINECONE_DIMENSION:
                    logger.error(
                        f"Index `{PINECONE_INDEX_NAME}` has dimension `{current_dimension}`, but PINECONE_DIMENSION is `{PINECONE_DIMENSION}`."
                        f"Index was NOT changed."
                        f"FIX: set `PINECONE_DIMENSION = {current_dimension}` in `.env`, or use a different PINECONE_INDEX_NAME, or delete the index yourself."
                    )
                    return False

                if index_info.metric != PINECONE_METRIC:
                    logger.warning(
                        f"Index `{PINECONE_INDEX_NAME}` uses metric `{index_info.metric}`, and not `{PINECONE_METRIC}`."
                        f"Search will work, but scores will be different than expected."
                    )

                logger.info(f"Index {PINECONE_INDEX_NAME} already exists with correct dimensions.")
                return True

            # if index is not found, create new
            logger.info(f"Index {PINECONE_INDEX_NAME} was not found, creating new.")
            spec = ServerlessSpec(cloud="aws", region="us-east-1")
            self.client.create_index(
                name = PINECONE_INDEX_NAME,
                dimension = PINECONE_DIMENSION,
                metric = PINECONE_METRIC,
                spec = spec
            )
            logger.info(f"Created a new index - {PINECONE_INDEX_NAME}")

            # wait until Pinecone reports the new index as ready
            for _ in range(30):
                if self.client.describe_index(PINECONE_INDEX_NAME).status.ready:
                    break
                time.sleep(2)

            return True

        except Exception as e:
            logger.error(f"Failed to ensure index: {e}")
            return False

    def is_ready(self) -> bool:
        """Check if all components are initialized and ready for use"""
        return self._ready
    
    def embed_text(self, texts: List[str]) -> List[List[float]]:
        """Embed many documents in one batched call"""
        return self.embeddings.embed_documents(texts, output_dimensionality=PINECONE_DIMENSION)

    def embed_query(self, query: str) -> List[float]:
        """Embed a search query"""
        return self.embeddings.embed_documents(query, output_dimensionality=PINECONE_DIMENSION)

    def add_documents(self, documents: List[Any], doc_type: str, id_key: str) -> bool:
        """Embed documents and upsert them into Pinecone index with their metadata"""
        if not self._ready or not self.index or not documents:
            return False

        try:
            embeddings = self.embed_text([doc.page_content for doc in documents])
            
            vectors = []
            for doc, values in zip(documents, embeddings):
                # prepare metadata
                metadata = doc.metadata.copy()
                metadata['page_content'] = doc.page_content
                metadata['type'] = doc_type
                doc_id = metadata.get(id_key, 'unknown')

                # prepare data to be upserted
                vectors.append({
                    "id": f"{doc_type}_{doc_id}",
                    "values": values,
                    "metadata": metadata
                })

            self.index.upsert(vectors=vectors)
            logger.info(f"Upserted {len(vectors)} {doc_type} vectors into Pinecone")
            return True
        
        except Exception as e:
            if is_quota_error(e):
                logger.warning("API quota exceeded - Indexing skipped")
            else:
                logger.error(f"Failed to add {doc_type} documents: {e}")
            return False

    def add_resumes(self, documents: List[Any]) -> bool:
        """Covert resume documents to embeddings and store them in Pinecone index"""
        return self.add_documents(documents, doc_type="resume", id_key="candidate_id")

    def add_job_descriptions(self, documents: List[Any]) -> bool:
        """Covert job description documents to embeddings and store them in Pinecone index"""
        return self.add_documents(documents, doc_type="job_description", id_key="jd_id")

    def search(self, query: str, doc_type: str, top_k: int = 5, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Semantic search restricted to document type (resume / job_description) and optional metadata filters"""
        if not self._ready or not self.index:
            return []

        try:
            # create query vector
            query_vector = self.embed_query(query)

            # prepare metadata filters
            all_filters = {"type": doc_type}    # document type (resume / job_description) filter by default
            if filters:
                all_filters.update(filters)
            pinecone_filters = self.convert_filters_to_pinecone(all_filters)

            # similarity search
            results = self.index.query(
                vector=query_vector,
                top_k=top_k,
                filter=pinecone_filters,
                include_metadata=True
            )

            if not results or not getattr(results, 'matches', None):
                logger.warning(f"No results or matches found for query: {query[:50]}")
                return []

            return [
                {
                    'page_content': item.metadata.get('page_content', ''),
                    'metadata': dict(item.metadata),
                    'score': item.score
                }
                for item in results.matches
            ]

        except Exception as e:
            if is_quota_error(e):
                logger.warning("API quota exceeded - search was skipped")
            else:
                logger.error(f"{doc_type} search failed: {e}")
            return []

    def search_resumes(self, query: str, top_k: int = 5, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Semantic search within resume data"""
        return self.search(query, "resume", top_k, filters)

    def search_job_descriptions(self, query: str, top_k: int = 5, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Semantic search within jod description data"""
        return self.search(query, "job_description", top_k, filters)

    def get_stats(self) -> Dict[str, Any]:
        """Get Pinecone index statistics"""
        if not self._ready or not self.index:
            return {"status": "not_ready"}

        try:
            stats = self.index.describe_index_stats()
            return {
                "status": "ready",
                "total_vector_count": stats.total_vector_count,
                "dimension": stats.dimension,
                "metric": getattr(stats, "metric", PINECONE_METRIC)
            }
        
        except Exception as e:
            logger.error(f"Failed to get index statistics: {e}")
            return {"status": "error", "message": str(e)}

    def convert_filters_to_pinecone(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        """Transform basic filters to Pinecone's query filter format"""
        pinecone_filters = {}

        for key, value in filters.items():
            if isinstance(value, (str, int, float, bool)):
                pinecone_filters[key] = {"$eq": value}
            elif isinstance(value, list):
                pinecone_filters[key] = {"$in": value}
            elif isinstance(value, dict):
                if "min" in value and "max" in value:
                    pinecone_filters[key] = {
                        "$gte": value["min"],
                        "$lte": value["max"]
                    }
                elif "min" in value:
                    pinecone_filters[key] = {"$gte": value["min"]}
                elif "max" in value:
                    pinecone_filters[key] = {"$lte": value["max"]}

        return pinecone_filters