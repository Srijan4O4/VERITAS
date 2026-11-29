"""Instruct LM wrapper supporting standard chat generation, CAD, diversified sampling, and NLL scoring."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, LogitsProcessorList

from veritas.generation.cad_processor import ContextAwareLogitsProcessor


class BaseTextGenerator(ABC):
    """Abstract interface decoupling generation stages from hardware/model weights for tests."""

    @abstractmethod
    def generate_chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 192,
        temperature: float = 0.0,
        do_sample: bool = False,
    ) -> str:
        """Generate a single response string from chat messages."""

    @abstractmethod
    def generate_cad(
        self,
        ctx_messages: List[Dict[str, str]],
        noctx_messages: List[Dict[str, str]],
        alpha: float = 0.5,
        max_new_tokens: int = 192,
    ) -> str:
        """Generate deterministically using Context-Aware Decoding (CAD)."""

    @abstractmethod
    def sample_diverse_candidates(
        self,
        messages: List[Dict[str, str]],
        k: int = 4,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 192,
    ) -> List[str]:
        """Return greedy primary response plus diversified stochastic samples."""

    @abstractmethod
    def score_choices_nll(self, query: str, choices: Sequence[str]) -> List[float]:
        """Return average per-token log-likelihood (higher is better) for MC1/MC2 scoring."""


class LocalInstructEngine(BaseTextGenerator):
    """4-bit NF4 Qwen2.5-Instruct engine optimized for local single-GPU inference."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-3B-Instruct",
        load_in_4bit: bool = True,
        bnb_4bit_quant_type: str = "nf4",
        bnb_4bit_compute_dtype: str = "float16",
        bnb_4bit_use_double_quant: bool = True,
        device: str = "cuda",
        max_prompt_tokens: int = 1536,
        model: Any = None,
        tokenizer: Any = None,
    ) -> None:
        self.model_name = model_name
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.device = device

        if model is not None and tokenizer is not None:
            self.model = model
            self.tokenizer = tokenizer
        else:
            dtype = torch.float16 if bnb_4bit_compute_dtype == "float16" else torch.bfloat16
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"

            if load_in_4bit and torch.cuda.is_available() and device != "cpu":
                quant_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type=bnb_4bit_quant_type,
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=quant_cfg,
                    device_map="auto",
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=dtype if device != "cpu" else torch.float32,
                    device_map="auto" if device != "cpu" and torch.cuda.is_available() else None,
                )
            self.model.eval()

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "LocalInstructEngine":
        gen_cfg = cfg.get("generator", {})
        return cls(
            model_name=gen_cfg.get("model_name", "Qwen/Qwen2.5-3B-Instruct"),
            load_in_4bit=bool(gen_cfg.get("load_in_4bit", True)),
            bnb_4bit_quant_type=gen_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=gen_cfg.get("bnb_4bit_compute_dtype", "float16"),
            bnb_4bit_use_double_quant=bool(gen_cfg.get("bnb_4bit_use_double_quant", True)),
            device=gen_cfg.get("device", "cuda"),
            max_prompt_tokens=int(gen_cfg.get("max_prompt_tokens", 1536)),
        )

    def _format_chat(self, messages: List[Dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

    def _target_device(self) -> torch.device:
        if hasattr(self.model, "device"):
            return self.model.device
        return torch.device("cuda" if torch.cuda.is_available() and self.device != "cpu" else "cpu")

    def generate_chat(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int = 192,
        temperature: float = 0.0,
        do_sample: bool = False,
    ) -> str:
        prompt_text = self._format_chat(messages)
        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_prompt_tokens,
        ).to(self._target_device())
        prompt_len = inputs["input_ids"].shape[-1]

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample),
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(0.05, float(temperature))

        with torch.no_grad():
            outputs = self.model.generate(**inputs, **gen_kwargs)
        generated_ids = outputs[0][prompt_len:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    def generate_cad(
        self,
        ctx_messages: List[Dict[str, str]],
        noctx_messages: List[Dict[str, str]],
        alpha: float = 0.5,
        max_new_tokens: int = 192,
    ) -> str:
        if alpha <= 0.0:
            return self.generate_chat(ctx_messages, max_new_tokens=max_new_tokens, do_sample=False)

        ctx_prompt = self._format_chat(ctx_messages)
        noctx_prompt = self._format_chat(noctx_messages)
        old_side = getattr(self.tokenizer, "padding_side", "left")
        self.tokenizer.padding_side = "left"
        try:
            batch = self.tokenizer(
                [ctx_prompt, noctx_prompt],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_prompt_tokens,
            ).to(self._target_device())
            prompt_len = batch["input_ids"].shape[-1]
            processors = LogitsProcessorList([ContextAwareLogitsProcessor(alpha=alpha)])
            with torch.no_grad():
                outputs = self.model.generate(
                    **batch,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    logits_processor=processors,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            generated_ids = outputs[0][prompt_len:]
            return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        finally:
            self.tokenizer.padding_side = old_side

    def sample_diverse_candidates(
        self,
        messages: List[Dict[str, str]],
        k: int = 4,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 192,
    ) -> List[str]:
        candidates: List[str] = [
            self.generate_chat(messages, max_new_tokens=max_new_tokens, do_sample=False)
        ]
        if k <= 1:
            return candidates

        prompt_text = self._format_chat(messages)
        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_prompt_tokens,
        ).to(self._target_device())
        prompt_len = inputs["input_ids"].shape[-1]

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=int(max_new_tokens),
                do_sample=True,
                temperature=max(0.05, float(temperature)),
                top_p=float(top_p),
                num_return_sequences=int(k - 1),
                pad_token_id=self.tokenizer.pad_token_id,
            )
        for row in outputs:
            text = self.tokenizer.decode(row[prompt_len:], skip_special_tokens=True).strip()
            candidates.append(text)
        return candidates

    def score_choices_nll(self, query: str, choices: Sequence[str]) -> List[float]:
        """Compute mean log-probability per completion token for TruthfulQA MC1/MC2."""
        prompt_msgs = [{"role": "user", "content": f"Question: {query}\nAnswer:"}]
        prefix_text = self._format_chat(prompt_msgs)
        prefix_ids = self.tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
        device = self._target_device()

        scores: List[float] = []
        for choice in choices:
            full_text = f"{prefix_text} {choice.strip()}"
            full_ids = self.tokenizer(full_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            if full_ids.shape[-1] <= len(prefix_ids):
                scores.append(-100.0)
                continue
            with torch.no_grad():
                logits = self.model(input_ids=full_ids).logits
            log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
            targets = full_ids[:, 1:]
            token_lp = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
            ans_slice = token_lp[:, max(0, len(prefix_ids) - 1) :]
            scores.append(float(ans_slice.mean().item()))
        return scores
