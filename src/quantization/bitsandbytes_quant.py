"""Bitsandbytes weight quantization via HuggingFace integration.

Loads a pre-trained model with 8-bit or 4-bit quantized weights using the
bitsandbytes library. The library handles blockwise quantization, dynamic
range computation, and mixed-precision storage automatically.

- 8-bit quantization: ~50% memory reduction with minimal quality loss.
- 4-bit quantization: ~75% memory reduction with moderate quality impact.

Reference: code/9.3 bitsandbytes实践.py from LLMBook-zh
"""

from __future__ import annotations

import logging
from typing import Literal, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

logger = logging.getLogger(__name__)


def load_model_bnb(
    model_name: str,
    bits: Literal[4, 8] = 8,
    device_map: str = "auto",
    torch_dtype: Optional[torch.dtype] = None,
) -> tuple[PreTrainedModel, AutoTokenizer]:
    """Load a pre-trained model with bitsandbytes quantization.

    Args:
        model_name: HuggingFace model ID or local path
            (e.g. ``"yulan-team/YuLan-Chat-2-13b-fp16"``).
        bits: Quantization bit-width. Must be 4 or 8.
        device_map: Device placement strategy. ``"auto"`` distributes
            layers across available GPUs.
        torch_dtype: Optional dtype for non-quantized parameters.

    Returns:
        Tuple of (quantized model, tokenizer).

    Raises:
        ValueError: If bits is not 4 or 8.

    Example::

        model, tokenizer = load_model_bnb(
            "meta-llama/Llama-2-7b-hf",
            bits=8,
        )
        print(f"Memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    """
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")

    logger.info("Loading %s with %d-bit bitsandbytes quantization", model_name, bits)

    kwargs: dict = {"device_map": device_map}
    if torch_dtype is not None:
        kwargs["torch_dtype"] = torch_dtype

    if bits == 8:
        kwargs["load_in_8bit"] = True
    else:
        kwargs["load_in_4bit"] = True

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if torch.cuda.is_available():
        mem_gb = torch.cuda.memory_allocated() / 1e9
        logger.info("GPU memory usage: %.2f GB", mem_gb)

    return model, tokenizer
