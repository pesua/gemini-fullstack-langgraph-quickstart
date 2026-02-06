import os
import json
import requests


class GroqClient:
    """HTTP client for Groq API with OpenAI-compatible format."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is not set")
        self.base_url = base_url or "https://api.groq.com/openai/v1"
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        })

    def complete(self, prompt: str, model: str, temperature: float = 0.0, max_tokens: int = 1024) -> str:
        """Call Groq API and return response text."""
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        
        url = f"{self.base_url}/chat/completions"
        try:
            resp = self.session.post(url, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as e:
            # Re-raise with context for better debugging
            raise

        # Extract content from standard OpenAI response format
        try:
            choice = data.get("choices", [{}])[0]
            message = choice.get("message", {})
            content = message.get("content", "")
            
            # Groq sometimes wraps JSON in markdown code blocks
            if content and "```" in content:
                content = self._extract_from_markdown(content)
            return content
        except (IndexError, KeyError, TypeError):
            pass
        
        # Fallback: return raw JSON
        return json.dumps(data)

    def _extract_from_markdown(self, text: str) -> str:
        """Extract JSON from markdown code blocks (e.g., ```json...**`)."""
        if "```" not in text:
            return text
        
        # Find content between opening and closing markers
        start = text.find("```")
        newline = text.find("\n", start)
        end = text.find("```", newline + 1) if newline != -1 else -1
        
        if newline != -1 and end != -1:
            return text[newline + 1 : end].strip()
        return text

