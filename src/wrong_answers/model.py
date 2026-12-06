"""Local instruct model wrapper (Hugging Face transformers, CPU, greedy decoding).

torch and transformers are imported lazily so the rest of the package and the
tests work without them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Keep the model cache inside the project folder (gitignored).
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "models" / "hf"))


@dataclass(frozen=True)
class ModelSpec:
    name: str
    revision: str
    max_new_tokens: int = 32
    threads: int = 8


class LocalModel:
    def __init__(self, spec: ModelSpec) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(spec.threads)
        torch.manual_seed(0)
        self.spec = spec
        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(spec.name, revision=spec.revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            spec.name, revision=spec.revision, torch_dtype=torch.float32
        )
        self.model.eval()

    def generate(self, messages: list[dict[str, str]]) -> tuple[str, int]:
        """Return (decoded completion, prompt length in tokens)."""
        prompt: Any = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        enc = self.tokenizer(prompt, return_tensors="pt")
        with self._torch.inference_mode():
            out = self.model.generate(
                **enc,
                max_new_tokens=self.spec.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        n_prompt = int(enc["input_ids"].shape[1])
        text = self.tokenizer.decode(out[0, n_prompt:], skip_special_tokens=True)
        return text, n_prompt
