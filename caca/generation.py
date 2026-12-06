"""Interchangeable response backends; no model download at import."""
from typing import Protocol

class Generator(Protocol):
    name: str

    def respond(self, history: list[str], message: str) -> str: ...


class BaselineGenerator:
    name = "rule-based"

    def respond(self, history: list[str], message: str) -> str:
        return "Could you tell me a little more? I can remember your name and favourite colour during this conversation."


class DialoGPTGenerator:
    """Optional English dialogue model. Downloads weights on first inference."""
    name = "dialogpt"

    def __init__(self, model_id: str = "microsoft/DialoGPT-medium"):
        self.model_id = model_id
        self._model = None
        self._tokenizer = None

    def respond(self, history: list[str], message: str) -> str:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if self._model is None:
            tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            model = AutoModelForCausalLM.from_pretrained(self.model_id)
            model.eval()
            self._tokenizer, self._model = tokenizer, model
        tokenizer, model = self._tokenizer, self._model
        turns = [*history, message]
        ids = []
        for turn in turns:
            ids.extend(tokenizer.encode(turn, add_special_tokens=False))
            ids.append(tokenizer.eos_token_id)
        window = int(getattr(model.config, "max_position_embeddings", 1024))
        output_budget = min(64, window // 4)
        inputs = torch.tensor([ids[-(window - output_budget):]], dtype=torch.long)
        with torch.inference_mode():
            output = model.generate(
                inputs,
                attention_mask=torch.ones_like(inputs),
                max_new_tokens=output_budget,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(output[0, inputs.shape[1]:], skip_special_tokens=True).strip()
