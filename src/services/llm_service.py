import requests

from ..config.settings import OllamaConfig
from ..core.exceptions import LLMError


class LLMService:
    def __init__(self, config: OllamaConfig):
        self.config = config

    def generate_response(self, prompt: str) -> str:
        """Generate response from LLM."""
        if not prompt.strip():
            raise LLMError("Cannot generate response for empty prompt")
        
        url = f"{self.config.url}/api/generate"
        payload = {
            "model": self.config.model,
            "prompt": prompt,
            "stream": False
        }
        
        try:
            print(f"Sending request to {url}")
            print(f"Sending payload {payload}")
            response = requests.post(
                url, 
                json=payload, 
                timeout=self.config.timeout
            )
            print(f"Received response {response}")
            response.raise_for_status()
            
            result = response.json()
        
            if 'response' not in result:
                raise LLMError("Invalid response format from Ollama")
            
            return result['response']
            
        except requests.exceptions.Timeout:
            raise LLMError(f"Request timeout after {self.config.timeout} seconds")
        except requests.exceptions.ConnectionError:
            raise LLMError(f"Cannot connect to Ollama at {self.config.url}")
        except requests.exceptions.RequestException as e:
            raise LLMError(f"Request failed: {e}")
        except Exception as e:
            raise LLMError(f"Unexpected error: {e}")

    def create_rag_prompt(self, query: str, context: str) -> str:
        """Create RAG prompt with context and query."""
        return f"""Context information:
{context}

Question: {query}

Based on the context above, provide a helpful and accurate answer. If the context doesn't contain relevant information, say so clearly."""