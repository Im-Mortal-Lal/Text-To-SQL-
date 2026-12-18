"""Greedy local generation with Hugging Face Transformers.

4-bit loading is the QLoRA inference path and needs a CUDA GPU plus
bitsandbytes. CPU runs use float32 and are only a smoke test: they are not
the eval numbers in a model card.
"""

from __future__ import annotations

from pathlib import Path


class HFGenerator:
    def __init__(
        self,
        model_name: str,
        adapter_path: str | None = None,
        load_in_4bit: bool = False,
        max_new_tokens: int = 256,
        cpu_dtype: str = "float32",
    ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.adapter_path = adapter_path
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model_kwargs: dict = {}
        if load_in_4bit:
            if not torch.cuda.is_available():
                raise SystemExit("4-bit loading needs a CUDA GPU. Refusing to start this eval.")
            from transformers import BitsAndBytesConfig

            compute = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute,
            )
            model_kwargs["device_map"] = "auto"
        elif torch.cuda.is_available():
            model_kwargs["dtype"] = torch.float16
            model_kwargs["device_map"] = "auto"
        else:
            cpu_dtypes = {
                "float32": torch.float32,
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            }
            if cpu_dtype not in cpu_dtypes:
                raise SystemExit(f"Unknown cpu_dtype {cpu_dtype!r}. Use float32, float16, or bfloat16.")
            model_kwargs["dtype"] = cpu_dtypes[cpu_dtype]
            model_kwargs["device_map"] = None

        model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        if adapter_path:
            from peft import PeftModel

            if not Path(adapter_path).is_dir():
                raise SystemExit(f"Adapter directory does not exist: {adapter_path}")
            model = PeftModel.from_pretrained(model, adapter_path)
        model.eval()
        self.model = model
        self.torch = torch

    def generate(self, messages: list[dict]) -> str:
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with self.torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        new_tokens = output[0, inputs["input_ids"].shape[-1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)
