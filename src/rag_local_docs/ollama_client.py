"""Thin Ollama HTTP client (embeddings, chat, model size). Tests replace it with a fake."""

import os
import re
from typing import Any

import requests


class OllamaClient:
    def __init__(self, host: str | None = None, timeout: float = 600.0):
        host = host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
        if not host.startswith("http"):
            host = f"http://{host}"
        self.host = host.rstrip("/").replace("//0.0.0.0", "//localhost")  # 0.0.0.0 is bind-only
        self.timeout = timeout

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        r = requests.post(f"{self.host}{path}", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def embed(self, model: str, texts: list[str], batch: int = 16) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), batch):
            data = self._post("/api/embed", {"model": model, "input": texts[i : i + batch]})
            vectors.extend(data["embeddings"])
        return vectors

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        json_mode: bool = False,
        temperature: float = 0.0,
        seed: int = 0,
        num_ctx: int = 8192,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "seed": seed, "num_ctx": num_ctx},
            # qwen3 accepts a boolean; gpt-oss only accepts low/medium/high.
            "think": "low" if model.startswith("gpt-oss") else False,
        }
        if json_mode:
            payload["format"] = "json"
        return self._post("/api/chat", payload)["message"]["content"]

    def param_billions(self, model: str) -> float | None:
        """Parameter count in billions from /api/show (e.g. '14.8B'), None if unknown."""
        info = self._post("/api/show", {"model": model}).get("details", {})
        m = re.match(r"([\d.]+)\s*([MB])", str(info.get("parameter_size", "")), re.IGNORECASE)
        if not m:
            return None
        value = float(m.group(1))
        return value if m.group(2).upper() == "B" else value / 1000
