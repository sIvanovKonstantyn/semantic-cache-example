import os
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, HTTPException

# Configure logging
logging.basicConfig(level=logging.INFO)

from ..config.settings import DatabaseConfig, EmbeddingConfig, OllamaConfig
from ..database.vector_db import VectorDatabase
from ..services.embedding_service import EmbeddingService
from ..services.llm_service import LLMService
from ..services.cache_service import CacheService
from .models import ChatRequest, ChatResponse

# Initialize services (in production, use dependency injection)
db_config = DatabaseConfig(url="postgresql://kb_user:kb_password@localhost:5432/knowledge_base")
embedding_config = EmbeddingConfig(model="all-MiniLM-L6-v2")
ollama_config = OllamaConfig(url="http://localhost:11434", model="llama3.2:1b")

vector_db = VectorDatabase(db_config)
embedding_service = EmbeddingService(embedding_config)
llm_service = LLMService(ollama_config)
cache_service = CacheService(vector_db, embedding_service, llm_service)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle startup and shutdown events."""
    # Startup
    logging.info("Starting application...")
    data_folder = Path("data")
    
    if data_folder.exists():
        md_files = list(data_folder.glob("*.md"))
        logging.info(f"Found {len(md_files)} markdown files in data folder")
        
        for md_file in md_files:
            content = md_file.read_text(encoding="utf-8")
            embedding = embedding_service.generate_embedding(content)
            vector_db.store_document(content, embedding, str(md_file))
            logging.info(f"Loaded document: {md_file.name}")
    else:
        logging.warning("Data folder not found - no documents loaded")
    
    yield
    
    # Shutdown
    vector_db.close()


app = FastAPI(title="Semantic Cache Chat API", lifespan=lifespan)


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Send a query and receive a response using semantic caching."""
    try:
        answer = cache_service.get_answer(request.query)
        return ChatResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


