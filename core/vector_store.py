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
    """Manages Pinecone vector database for semantic document search"""
    
    def __init__(self):
        """Initialize Pinecone client and components"""
        self.client = None       # Pinecone client instance
        self.index = None        # Pinecone index for vector operations
        self.embeddings = None   # Google embedding model
        self._ready = False      # Ready status flag
        
    def initialize(self) -> bool:
        """Set up Pinecone client, index, and embedding model"""
        try:
            if not PINECONE_API_KEY:
                logger.warning("PINECONE_API_KEY not set")
                return False
            
            # Create Pinecone client first
            self.client = Pinecone(api_key=PINECONE_API_KEY)
            logger.info("Pinecone client created successfully")
            
            # Ensure index exists
            if not self.ensure_index():
                logger.error("Failed to ensure index exists")
                return False
            
            # Get embeddings
            self.embeddings = get_embeddings()
            if not self.embeddings:
                logger.error("Failed to get embeddings")
                return False
            
            # Get the index
            self.index = self.client.Index(PINECONE_INDEX_NAME)
            logger.info("Vector store initialization completed successfully")
            
            self._ready = True
            return True
            
        except Exception as e:
            logger.error(f"Vector store initialization failed: {e}")
            self._ready = False
            return False
    
    def ensure_index(self) -> bool:
        """Create the Pinecone index if it doesn't exist; refuse to use one that doesn't match.

        An existing index is NEVER deleted automatically: the name in .env might point
        at an index that belongs to another project. On a dimension mismatch we stop
        with a clear message and let the user fix .env or delete the index themselves.
        """
        try:
            if not self.client:
                logger.error("Pinecone client not initialized")
                return False

            # Check if index exists
            existing_indexes = [index.name for index in self.client.list_indexes()]
            if PINECONE_INDEX_NAME in existing_indexes:
                # Get index info
                index_info = self.client.describe_index(PINECONE_INDEX_NAME)
                current_dimension = index_info.dimension

                if current_dimension != PINECONE_DIMENSION:
                    logger.error(
                        f"Index '{PINECONE_INDEX_NAME}' has dimension {current_dimension}, but "
                        f"PINECONE_DIMENSION is {PINECONE_DIMENSION}. The index was NOT changed. "
                        f"Fix: set PINECONE_DIMENSION={current_dimension} in .env, use a different "
                        f"PINECONE_INDEX_NAME, or delete the index yourself in the Pinecone console."
                    )
                    return False

                if index_info.metric != PINECONE_METRIC:
                    logger.warning(
                        f"Index '{PINECONE_INDEX_NAME}' uses metric '{index_info.metric}', "
                        f"not '{PINECONE_METRIC}'. Search works, but scores will differ."
                    )
                logger.info(f"Index {PINECONE_INDEX_NAME} already exists with correct dimensions")
                return True

            # Index missing -> create a new one
            logger.info(f"Index {PINECONE_INDEX_NAME} not found, creating new one")
            spec = ServerlessSpec(cloud="aws", region="us-east-1")
            self.client.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=PINECONE_DIMENSION,
                metric=PINECONE_METRIC,
                spec=spec
            )
            logger.info(f"Created new index {PINECONE_INDEX_NAME}")

            # Wait until Pinecone reports the new index as ready (up to ~60s)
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
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed many documents in one batched call, at the same size as the index"""
        return self.embeddings.embed_documents(texts, output_dimensionality=PINECONE_DIMENSION)

    def embed_query(self, query: str) -> List[float]:
        """Embed a search query (queries use embed_query, documents use embed_documents)"""
        return self.embeddings.embed_query(query, output_dimensionality=PINECONE_DIMENSION)

    def add_documents(self, documents: List[Any], doc_type: str, id_key: str) -> bool:
        """Embed documents and upsert them into Pinecone with their metadata.

        doc_type ('resume' / 'job_description') is stored in metadata so searches
        can filter to one kind of document. The vector ID is built from the
        candidate_id / jd_id, so re-indexing the same file overwrites its vector
        instead of creating a duplicate.
        """
        if not self._ready or not self.index or not documents:
            return False

        try:
            embeddings = self.embed_texts([doc.page_content for doc in documents])

            vectors = []
            for doc, values in zip(documents, embeddings):
                # Create metadata with page content
                metadata = doc.metadata.copy()
                metadata['page_content'] = doc.page_content
                metadata['type'] = doc_type
                doc_id = metadata.get(id_key, 'unknown')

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
                logger.warning("API quota exceeded - indexing skipped")
            else:
                logger.error(f"Failed to add {doc_type} documents: {e}")
            return False

    def add_resumes(self, documents: List[Any]) -> bool:
        """Convert resume documents to embeddings and store in Pinecone"""
        return self.add_documents(documents, doc_type="resume", id_key="candidate_id")

    def add_job_descriptions(self, documents: List[Any]) -> bool:
        """Convert job description documents to embeddings and store in Pinecone"""
        return self.add_documents(documents, doc_type="job_description", id_key="jd_id")

    def search(self, query: str, doc_type: str, top_k: int = 5, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Semantic search restricted to one document type, with optional metadata filters"""
        if not self._ready or not self.index:
            return []

        try:
            # Prepare query vector
            query_vector = self.embed_query(query)

            # Always restrict to the requested document type (resume vs job description)
            all_filters = {"type": doc_type}
            if filters:
                all_filters.update(filters)
            pinecone_filters = self.convert_filters_to_pinecone(all_filters)

            # Perform similarity search
            results = self.index.query(
                vector=query_vector,
                top_k=top_k,
                filter=pinecone_filters,
                include_metadata=True
            )

            # Check if results exist and have matches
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
                logger.warning("API quota exceeded - search skipped")
            else:
                logger.error(f"{doc_type} search failed: {e}")
            return []

    def search_resumes(self, query: str, top_k: int = 5, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Find similar resumes using semantic search with optional metadata filters"""
        return self.search(query, "resume", top_k, filters)

    def search_job_descriptions(self, query: str, top_k: int = 5, filters: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Find similar job descriptions using semantic search with optional metadata filters"""
        return self.search(query, "job_description", top_k, filters)

    def get_stats(self) -> Dict[str, Any]:
        """Get Pinecone index statistics like vector count and dimensions"""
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
            logger.error(f"Failed to get stats: {e}")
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
