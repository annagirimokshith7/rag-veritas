"""Generation module for RAG answers.

Two backends:
  - local: HF transformers (downloads the model, runs on GPU when available,
    otherwise CPU) — supports 4-bit quantization for laptop GPUs.
  - openai: any OpenAI-compatible chat API (OpenAI, Gemini, Groq, Mistral,
    Together, Ollama, vLLM, ...) configured by base URL + API key + model.

Supports 4-bit quantization so a 3B-8B model fits a laptop-class GPU
(RTX 4050/4060). Falls back to CPU automatically when no GPU exists.
"""

from __future__ import annotations

import json
import os
import urllib.request


def _torch():
    import torch

    return torch


class RAGGenerator:
    def __init__(
        self,
        model_name: str,
        load_in_4bit: bool = True,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        backend: str = "local",
        api_base: str | None = None,
        api_key: str | None = None,
    ):
        self.model_name = model_name
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.backend = (backend or "local").lower()
        self.api_base = api_base
        self.api_key = api_key
        self._model = None
        self._tokenizer = None
        self._device = None

    @property
    def device(self) -> str:
        if self.backend == "openai":
            return "remote-api"
        if self._device is None:
            if _torch().cuda.is_available():
                self._device = "cuda"
            elif getattr(_torch(), "mps", None) and _torch().backends.mps.is_available():
                self._device = "mps"
            else:
                self._device = "cpu"
        return self._device

    def _ensure_loaded(self):
        if self.backend == "openai" or self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch = _torch()
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        kwargs: dict = {}
        if torch.cuda.is_available():
            self._device = "cuda"
            kwargs["device_map"] = "auto"
            kwargs["torch_dtype"] = torch.float16
            if self.load_in_4bit:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        elif getattr(torch, "mps", None) and torch.backends.mps.is_available():
            self._device = "mps"
            kwargs["torch_dtype"] = torch.float16
        else:
            self._device = "cpu"
            kwargs["torch_dtype"] = torch.float32
        print(f"[veritas] generator device: {self._device} (backend=local, model={self.model_name})")
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)

    def _prompt(self, question: str, passages: list[str]) -> str:
        context = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
        return (
            "Answer the question using ONLY the provided passages. "
            "If the passages do not contain the answer, say you don't know.\n\n"
            f"Passages:\n{context}\n\nQuestion: {question}\nAnswer:"
        )

    def _answer_openai(self, question: str, passages: list[str]) -> str:
        base = (self.api_base or "https://api.openai.com/v1").rstrip("/")
        key = self.api_key or os.environ.get("VERITAS_API_KEY") or os.environ.get("OPENAI_API_KEY") or ""
        payload = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": "You answer strictly from the provided passages. If they do not contain the answer, say you don't know.",
                },
                {"role": "user", "content": f"Passages:\n{chr(10).join(passages)}\n\nQuestion: {question}"},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_new_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            f"{base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            raise RuntimeError(
                f"The generation API at {base} rejected the request (HTTP {e.code}). "
                f"Check the model name, API key, and base URL. Server said: {detail}"
            ) from e
        except urllib.error.URLError as e:
            raise RuntimeError(
                f"Could not reach the generation API at {base} ({e.reason}). "
                "Check the API base URL in Settings and your internet connection, "
                "or switch the generation backend to 'local' in Settings."
            ) from e
        return (data["choices"][0]["message"]["content"] or "").strip()

    def answer(self, question: str, passages: list[str]) -> str:
        """Generate a grounded answer from the retrieved passages."""
        if self.backend == "openai":
            return self._answer_openai(question, passages)
        self._ensure_loaded()
        torch = _torch()
        inputs = self._tokenizer(self._prompt(question, passages), return_tensors="pt").to(self._model.device)
        do_sample = self.temperature > 0.0
        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=do_sample,
                temperature=self.temperature if do_sample else None,
                pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
            )
        text = self._tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return text.strip()


def build_generator(config: dict) -> RAGGenerator:
    config = config or {}
    return RAGGenerator(
        model_name=config.get("model_name", "Qwen/Qwen2.5-3B-Instruct"),
        load_in_4bit=bool(config.get("load_in_4bit", True)),
        max_new_tokens=int(config.get("max_new_tokens", 256)),
        temperature=float(config.get("temperature", 0.0)),
        backend=config.get("backend", "local"),
        api_base=config.get("api_base"),
        api_key=config.get("api_key"),
    )
