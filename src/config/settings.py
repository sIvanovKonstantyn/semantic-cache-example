from dataclasses import dataclass


@dataclass
class DatabaseConfig:
    url: str


@dataclass
class EmbeddingConfig:
    model: str


@dataclass
class OllamaConfig:
    url: str
    model: str
    timeout: int = 30