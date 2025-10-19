import logging
from typing import List
from sentence_transformers import SentenceTransformer

from ..config.settings import EmbeddingConfig
from ..core.exceptions import EmbeddingError

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self._model = None
        self._load_model()

    def _load_model(self) -> None:
        """Load the sentence transformer model."""
        try:
            self._model = SentenceTransformer(self.config.model)
            logger.info(f"Loaded embedding model: {self.config.model}")
        except Exception as e:
            raise EmbeddingError(f"Failed to load embedding model: {e}")

    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        if not text.strip():
            raise EmbeddingError("Cannot generate embedding for empty text")
        
        try:
            embedding = self._model.encode(text)
            return embedding.tolist()
        except Exception as e:
            raise EmbeddingError(f"Failed to generate embedding: {e}")

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        if not texts:
            return []
        
        # Filter out empty texts
        valid_texts = [text for text in texts if text.strip()]
        if not valid_texts:
            raise EmbeddingError("No valid texts provided for embedding generation")
        
        try:
            embeddings = self._model.encode(valid_texts)
            return embeddings.tolist()
        except Exception as e:
            raise EmbeddingError(f"Failed to generate embeddings: {e}")