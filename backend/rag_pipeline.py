"""
LlamaIndex RAG pipeline for the Legal Contract Risk Analyzer.
Supports both FAISS (development) and Qdrant (production) vector stores.
"""

import logging
import os
import uuid
from typing import List, Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class LegalRAGPipeline:
    """
    Retrieval-Augmented Generation pipeline for legal contract analysis.

    Uses LlamaIndex for document ingestion, chunking, embedding, and retrieval.
    Supports FAISS for development and Qdrant for production deployments.
    """

    def __init__(
        self,
        use_faiss: bool = True,
        embedding_model: str = "sentence-transformers/all-mpnet-base-v2",
        qdrant_url: str = "http://localhost:6333",
        qdrant_api_key: Optional[str] = None,
        collection_name: str = "legal_contracts",
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        embedding_dimension: int = 768,
    ):
        """
        Initialize the RAG pipeline.

        Args:
            use_faiss: Use FAISS (True) or Qdrant (False) as vector store
            embedding_model: HuggingFace model for embeddings
            qdrant_url: Qdrant server URL (used if use_faiss=False)
            qdrant_api_key: Qdrant API key for cloud (used if use_faiss=False)
            collection_name: Qdrant collection name
            chunk_size: Token size for document chunks
            chunk_overlap: Token overlap between chunks
            embedding_dimension: Dimension of embedding vectors
        """
        self.use_faiss = use_faiss
        self.embedding_model_name = embedding_model
        self.qdrant_url = qdrant_url
        self.qdrant_api_key = qdrant_api_key
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_dimension = embedding_dimension

        # Storage for FAISS mode: doc_id -> index
        self._faiss_indices: Dict[str, Any] = {}
        self._faiss_nodes: Dict[str, List[Any]] = {}

        # Shared components
        self._embed_model = None
        self._qdrant_client = None
        self._vector_store = None
        self._storage_context = None

        self._initialize()

    def _initialize(self):
        """Initialize embedding model and vector store."""
        logger.info(f"Initializing RAG pipeline (use_faiss={self.use_faiss})")

        # Initialize embedding model
        self._embed_model = self._setup_embedding_model()

        if not self.use_faiss:
            self._setup_qdrant()

        logger.info("RAG pipeline initialized successfully")

    def _setup_embedding_model(self):
        """Set up HuggingFace embedding model."""
        try:
            from llama_index.embeddings.huggingface import HuggingFaceEmbedding
            embed_model = HuggingFaceEmbedding(
                model_name=self.embedding_model_name,
                max_length=512,
            )
            logger.info(f"Embedding model loaded: {self.embedding_model_name}")
            return embed_model
        except ImportError:
            logger.warning(
                "llama_index.embeddings.huggingface not available. "
                "Falling back to sentence-transformers directly."
            )
            return self._setup_fallback_embedding_model()

    def _setup_fallback_embedding_model(self):
        """Fallback embedding model using sentence-transformers directly."""
        from sentence_transformers import SentenceTransformer

        class FallbackEmbedModel:
            def __init__(self, model_name):
                self.model = SentenceTransformer(model_name)
                self.model_name = model_name

            def get_text_embedding(self, text: str) -> List[float]:
                return self.model.encode(text, convert_to_list=True)

            def get_text_embedding_batch(self, texts: List[str]) -> List[List[float]]:
                return self.model.encode(texts, convert_to_list=True)

        return FallbackEmbedModel(self.embedding_model_name)

    def _setup_qdrant(self):
        """Set up Qdrant vector store."""
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams

            self._qdrant_client = QdrantClient(
                url=self.qdrant_url,
                api_key=self.qdrant_api_key,
                timeout=30,
            )

            # Create collection if it doesn't exist
            collections = self._qdrant_client.get_collections().collections
            existing = [c.name for c in collections]

            if self.collection_name not in existing:
                self._qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.embedding_dimension,
                        distance=Distance.COSINE,
                    ),
                )
                logger.info(f"Created Qdrant collection: {self.collection_name}")
            else:
                logger.info(f"Using existing Qdrant collection: {self.collection_name}")

        except Exception as e:
            logger.error(f"Failed to set up Qdrant: {e}")
            logger.warning("Falling back to FAISS")
            self.use_faiss = True

    def _chunk_text(self, text: str, doc_id: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Split document text into overlapping chunks.

        Args:
            text: Full document text
            doc_id: Document identifier
            metadata: Document metadata

        Returns:
            List of chunk dictionaries with text and metadata
        """
        # Simple token-based chunking (approximated by characters)
        # 1 token ≈ 4 characters for English text
        chars_per_chunk = self.chunk_size * 4
        overlap_chars = self.chunk_overlap * 4

        chunks = []
        start = 0
        chunk_index = 0

        while start < len(text):
            end = start + chars_per_chunk

            # Try to break at a sentence boundary
            if end < len(text):
                # Look for sentence end within the last 20% of the chunk
                search_start = start + int(chars_per_chunk * 0.8)
                sentence_ends = []
                for i in range(search_start, min(end + 100, len(text))):
                    if text[i] in ".!?" and i + 1 < len(text) and text[i + 1] in " \n":
                        sentence_ends.append(i + 1)

                if sentence_ends:
                    end = sentence_ends[0]

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunk_meta = {
                    **metadata,
                    "doc_id": doc_id,
                    "chunk_index": chunk_index,
                    "start_char": start,
                    "end_char": end,
                    "chunk_id": f"{doc_id}_{chunk_index}",
                }

                # Try to detect page number from text markers
                import re
                page_matches = list(re.finditer(r"\[PAGE (\d+)\]", text[:start]))
                if page_matches:
                    chunk_meta["page_number"] = int(page_matches[-1].group(1))

                chunks.append({
                    "text": chunk_text,
                    "metadata": chunk_meta,
                    "id": chunk_meta["chunk_id"],
                })
                chunk_index += 1

            start = end - overlap_chars
            if start >= len(text):
                break

        logger.debug(f"Created {len(chunks)} chunks for document {doc_id}")
        return chunks

    def ingest_document(
        self,
        text: str,
        doc_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> int:
        """
        Ingest a document into the vector store.

        Args:
            text: Document text content
            doc_id: Unique document identifier
            metadata: Optional metadata (filename, upload_time, etc.)

        Returns:
            Number of chunks indexed
        """
        if metadata is None:
            metadata = {}

        logger.info(f"Ingesting document {doc_id} ({len(text)} characters)")

        # Chunk the document
        chunks = self._chunk_text(text, doc_id, metadata)

        if not chunks:
            logger.warning(f"No chunks created for document {doc_id}")
            return 0

        if self.use_faiss:
            return self._ingest_faiss(chunks, doc_id)
        else:
            return self._ingest_qdrant(chunks, doc_id)

    def _ingest_faiss(self, chunks: List[Dict], doc_id: str) -> int:
        """Ingest chunks into FAISS index."""
        try:
            import numpy as np

            # Embed all chunks
            texts = [c["text"] for c in chunks]
            embeddings = self._embed_model.get_text_embedding_batch(texts)
            embeddings_array = np.array(embeddings, dtype=np.float32)

            # Normalize for cosine similarity
            norms = np.linalg.norm(embeddings_array, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            embeddings_array = embeddings_array / norms

            try:
                import faiss
                dim = embeddings_array.shape[1]
                index = faiss.IndexFlatIP(dim)  # Inner product = cosine after normalization
                index.add(embeddings_array)

                self._faiss_indices[doc_id] = index
                self._faiss_nodes[doc_id] = chunks

                logger.info(f"FAISS: Indexed {len(chunks)} chunks for {doc_id}")
                return len(chunks)

            except ImportError:
                # Pure Python fallback without FAISS
                logger.warning("FAISS not available, using in-memory storage")
                self._faiss_indices[doc_id] = {
                    "embeddings": embeddings_array,
                    "type": "memory"
                }
                self._faiss_nodes[doc_id] = chunks
                return len(chunks)

        except Exception as e:
            logger.error(f"FAISS ingestion error: {e}")
            raise

    def _ingest_qdrant(self, chunks: List[Dict], doc_id: str) -> int:
        """Ingest chunks into Qdrant vector store."""
        try:
            from qdrant_client.models import PointStruct

            # Embed all chunks
            texts = [c["text"] for c in chunks]
            embeddings = self._embed_model.get_text_embedding_batch(texts)

            # Create Qdrant points
            points = []
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                point_id = str(uuid.uuid4())
                points.append(
                    PointStruct(
                        id=point_id,
                        vector=embedding,
                        payload={
                            "text": chunk["text"],
                            "doc_id": doc_id,
                            **chunk["metadata"],
                        },
                    )
                )

            # Upload in batches
            batch_size = 100
            for i in range(0, len(points), batch_size):
                batch = points[i:i + batch_size]
                self._qdrant_client.upsert(
                    collection_name=self.collection_name,
                    points=batch,
                )

            logger.info(f"Qdrant: Indexed {len(chunks)} chunks for {doc_id}")
            return len(chunks)

        except Exception as e:
            logger.error(f"Qdrant ingestion error: {e}")
            raise

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: Search query string
            top_k: Number of results to return
            doc_id: Optional document ID to restrict search

        Returns:
            List of chunk dictionaries with text, metadata, and score
        """
        try:
            # Embed the query
            query_embedding = self._embed_model.get_text_embedding(query)

            if self.use_faiss:
                return self._retrieve_faiss(query_embedding, top_k, doc_id)
            else:
                return self._retrieve_qdrant(query_embedding, top_k, doc_id)

        except Exception as e:
            logger.error(f"Retrieval error for query '{query[:50]}...': {e}")
            return []

    def _retrieve_faiss(
        self,
        query_embedding: List[float],
        top_k: int,
        doc_id: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Retrieve from FAISS index."""
        import numpy as np

        results = []

        # Determine which indices to search
        if doc_id and doc_id in self._faiss_indices:
            indices_to_search = {doc_id: self._faiss_indices[doc_id]}
        else:
            indices_to_search = self._faiss_indices

        if not indices_to_search:
            logger.warning("No FAISS indices available for retrieval")
            return []

        query_array = np.array([query_embedding], dtype=np.float32)
        query_norm = np.linalg.norm(query_array)
        if query_norm > 0:
            query_array = query_array / query_norm

        for d_id, index_data in indices_to_search.items():
            chunks = self._faiss_nodes.get(d_id, [])

            if isinstance(index_data, dict) and index_data.get("type") == "memory":
                # Pure memory fallback
                embeddings = index_data["embeddings"]
                scores = np.dot(embeddings, query_array.T).flatten()
                top_indices = np.argsort(scores)[::-1][:top_k]

                for idx in top_indices:
                    if idx < len(chunks):
                        results.append({
                            "text": chunks[idx]["text"],
                            "metadata": chunks[idx]["metadata"],
                            "score": float(scores[idx]),
                            "doc_id": d_id,
                        })
            else:
                try:
                    import faiss
                    k = min(top_k, index_data.ntotal)
                    if k == 0:
                        continue
                    scores, indices = index_data.search(query_array, k)

                    for score, idx in zip(scores[0], indices[0]):
                        if idx != -1 and idx < len(chunks):
                            results.append({
                                "text": chunks[idx]["text"],
                                "metadata": chunks[idx]["metadata"],
                                "score": float(score),
                                "doc_id": d_id,
                            })
                except ImportError:
                    pass

        # Sort by score and return top_k
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def _retrieve_qdrant(
        self,
        query_embedding: List[float],
        top_k: int,
        doc_id: Optional[str],
    ) -> List[Dict[str, Any]]:
        """Retrieve from Qdrant vector store."""
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue

            search_filter = None
            if doc_id:
                search_filter = Filter(
                    must=[
                        FieldCondition(
                            key="doc_id",
                            match=MatchValue(value=doc_id),
                        )
                    ]
                )

            search_results = self._qdrant_client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                query_filter=search_filter,
                limit=top_k,
                with_payload=True,
                score_threshold=0.1,
            )

            results = []
            for hit in search_results:
                payload = hit.payload or {}
                results.append({
                    "text": payload.get("text", ""),
                    "metadata": {k: v for k, v in payload.items() if k != "text"},
                    "score": float(hit.score),
                    "doc_id": payload.get("doc_id", ""),
                })

            return results

        except Exception as e:
            logger.error(f"Qdrant retrieval error: {e}")
            return []

    def retrieve_multi_query(
        self,
        queries: List[str],
        top_k: int = 5,
        doc_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks for multiple queries, deduplicating results.

        Args:
            queries: List of search queries
            top_k: Number of results per query
            doc_id: Optional document ID to restrict search

        Returns:
            Deduplicated list of relevant chunks sorted by best score
        """
        all_results = {}

        for query in queries:
            results = self.retrieve(query, top_k=top_k, doc_id=doc_id)
            for result in results:
                # Deduplicate by chunk ID
                chunk_id = result["metadata"].get("chunk_id", result["text"][:50])
                if chunk_id not in all_results or result["score"] > all_results[chunk_id]["score"]:
                    all_results[chunk_id] = result

        # Sort by score
        sorted_results = sorted(all_results.values(), key=lambda x: x["score"], reverse=True)
        return sorted_results[:top_k * 2]  # Return more results for multi-query

    def clear_index(self, doc_id: str) -> bool:
        """
        Remove a document from the vector index.

        Args:
            doc_id: Document ID to remove

        Returns:
            True if successful, False otherwise
        """
        try:
            if self.use_faiss:
                if doc_id in self._faiss_indices:
                    del self._faiss_indices[doc_id]
                    del self._faiss_nodes[doc_id]
                    logger.info(f"Removed document {doc_id} from FAISS index")
                    return True
                return False
            else:
                from qdrant_client.models import Filter, FieldCondition, MatchValue

                self._qdrant_client.delete(
                    collection_name=self.collection_name,
                    points_selector=Filter(
                        must=[
                            FieldCondition(
                                key="doc_id",
                                match=MatchValue(value=doc_id),
                            )
                        ]
                    ),
                )
                logger.info(f"Removed document {doc_id} from Qdrant index")
                return True

        except Exception as e:
            logger.error(f"Error clearing index for {doc_id}: {e}")
            return False

    def get_stats(self) -> Dict[str, Any]:
        """Get vector store statistics."""
        if self.use_faiss:
            total_chunks = sum(
                len(chunks) for chunks in self._faiss_nodes.values()
            )
            return {
                "store_type": "FAISS",
                "documents_indexed": len(self._faiss_indices),
                "total_chunks": total_chunks,
                "embedding_model": self.embedding_model_name,
            }
        else:
            try:
                collection_info = self._qdrant_client.get_collection(self.collection_name)
                return {
                    "store_type": "Qdrant",
                    "collection": self.collection_name,
                    "vectors_count": collection_info.vectors_count,
                    "embedding_model": self.embedding_model_name,
                }
            except Exception as e:
                return {"store_type": "Qdrant", "error": str(e)}
