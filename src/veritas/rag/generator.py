"""Generation module: a thin wrapper over HF transformers for RAG answers.

Supports 4-bit quantization so a 3B-8B model fits a laptop-class GPU
(RTX 4050/4060). Falls back to fp16/cpu automatically.
"""

from __future__ import annotations


def _torch():
    import torch

    return torch


class RAGGenerator:
    def __init__(self, model_name: str, load_in_4bit: bool = True, max_new_tokens: int = 256, temperature: float = 0.0):
        self.model_name = model_name
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self):
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch = _torch()
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        kwargs: dict = {}
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto"
            kwargs["torch_dtype"] = torch.float16
            if self.load_in_4bit:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        else:
            kwargs["torch_dtype"] = torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)

    def answer(self, question: str, passages: list[str]) -> str:
        """Generate a grounded answer from the retrieved passages."""
        self._ensure_loaded()
        context = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
        prompt = (
            "Answer the question using ONLY the provided passages. "
            "If the passages do not contain the answer, say you don't know.\n\n"
            f"Passages:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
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
        model_name=config.get("model_name", "meta-llama/Llama-3.2-3B-Instruct"),
        load_in_4bit=bool(config.get("load_in_4bit", True)),
        max_new_tokens=int(config.get("max_new_tokens", 256)),
        temperature=float(config.get("temperature", 0.0)),
    )
