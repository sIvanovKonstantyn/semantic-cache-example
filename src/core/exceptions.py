class DatabaseError(Exception):
    """Database operation error."""
    pass


class EmbeddingError(Exception):
    """Embedding generation error."""
    pass


class LLMError(Exception):
    """LLM operation error."""
    pass