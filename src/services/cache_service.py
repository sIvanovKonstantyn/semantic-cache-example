from typing import Optional

from ..database.vector_db import VectorDatabase
from .embedding_service import EmbeddingService
from .llm_service import LLMService


class CacheService:
    def __init__(self, vector_db: VectorDatabase, embedding_service: EmbeddingService, llm_service: LLMService):
        self.vector_db = vector_db
        self.embedding_service = embedding_service
        self.llm_service = llm_service

    def get_answer(self, query: str, similarity_threshold: float = 0.8) -> str:
        """Get answer for query using cache or generate new one."""
        # Generate embedding for the query
        query_embedding = self.embedding_service.generate_embedding(query)
        
        # Check cache first
        cached_answer = self.vector_db.search_cache(query_embedding, similarity_threshold)
        if cached_answer:
            return cached_answer
        
        # Cache miss - generate new answer
        # Get context from documents
        context_results = self.vector_db.search_similar(query_embedding, limit=3)
        context = "\n".join([content for content, _ in context_results])
        
        # Generate answer using LLM
        rag_prompt = self.llm_service.create_rag_prompt(query, context)
        answer = self.llm_service.generate_response(rag_prompt)
        
        # Store in cache
        self.vector_db.store_cache(query, answer, query_embedding)
        
        return answer