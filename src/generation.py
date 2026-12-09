from collections.abc import Mapping
from typing import Any, Protocol, Self, cast

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL_NAME = "Qwen/Qwen3-0.6B"


class CausalLanguageModel(Protocol):
    """The model operations used by QwenGenerator."""

    def to(self, device: torch.device) -> Self:
        """Move model parameters to a device."""

    def eval(self) -> Self:
        """Switch the model to inference mode."""

    def generate(self, **kwargs: Any) -> torch.Tensor:
        """Generate token IDs from tokenized inputs."""


class QwenGenerator:

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # performance optimization
        self.dtype = (
            torch.float16
            if self.device.type == "cuda"
            else torch.float32
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model: CausalLanguageModel = cast(
            CausalLanguageModel,
            AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=self.dtype,
            ),
        )
        self.model.to(self.device)
        self.model.eval()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
    ) -> str:

        if max_new_tokens < 1:
            raise ValueError(
                "max_new_tokens must be greater than or equal to 1"
            )

        messages = [
            {
                "role": "user",
                "content": prompt,
            }
        ]

        encoded_inputs = cast(
            Mapping[str, torch.Tensor],
            self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ),
        )
        inputs = {
            name: tensor.to(self.device)
            for name, tensor in encoded_inputs.items()
        }

        prompt_token_count = inputs["input_ids"].shape[1]

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        answer_ids = output_ids[0][prompt_token_count:]

        decoded_answer = self.tokenizer.decode(
            answer_ids,
            skip_special_tokens=True,
        )
        if not isinstance(decoded_answer, str):
            raise TypeError("Tokenizer decode must return a string")

        return decoded_answer.strip()
