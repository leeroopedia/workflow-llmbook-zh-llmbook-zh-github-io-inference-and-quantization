"""GPTQ post-training quantization with calibration data.

GPTQ (Generative Pre-trained Transformer Quantization) solves a layer-wise
reconstruction problem to find optimal quantized weights that minimize the
output error on a calibration dataset. This produces higher quality quantized
models than naive round-to-nearest approaches.

Reference: code/9.4 GPTQ实践.py from LLMBook-zh
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GPTQConfig, PreTrainedModel

logger = logging.getLogger(__name__)


def load_model_gptq(
    model_name: str,
    bits: int = 4,
    calibration_dataset: str = "c4",
    device_map: str = "auto",
    torch_dtype: Optional[torch.dtype] = None,
) -> tuple[PreTrainedModel, AutoTokenizer]:
    """Load a model with GPTQ post-training quantization.

    GPTQ requires a calibration dataset to compute per-layer optimal
    quantization parameters. The process is one-time; the quantized model
    can be saved and reloaded afterward.

    Args:
        model_name: HuggingFace model ID or local path
            (e.g. ``"yulan-team/YuLan-Chat-2-13b-fp16"``).
        bits: Target quantization bit-width. Defaults to 4.
        calibration_dataset: Name of the calibration dataset.
            Defaults to ``"c4"``.
        device_map: Device placement strategy.
        torch_dtype: Optional dtype for non-quantized parameters.

    Returns:
        Tuple of (GPTQ-quantized model, tokenizer).

    Example::

        model, tokenizer = load_model_gptq(
            "meta-llama/Llama-2-7b-hf",
            bits=4,
            calibration_dataset="c4",
        )
        print(f"Memory: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    """
    logger.info(
        "Loading %s with %d-bit GPTQ quantization (calibration: %s)",
        model_name, bits, calibration_dataset,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    quantization_config = GPTQConfig(
        bits=bits,
        dataset=calibration_dataset,
        tokenizer=tokenizer,
    )

    kwargs: dict = {
        "device_map": device_map,
        "quantization_config": quantization_config,
    }
    if torch_dtype is not None:
        kwargs["torch_dtype"] = torch_dtype

    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

    if torch.cuda.is_available():
        mem_gb = torch.cuda.memory_allocated() / 1e9
        logger.info("GPU memory usage: %.2f GB", mem_gb)

    return model, tokenizer


def save_quantized_model(
    model: PreTrainedModel,
    tokenizer: AutoTokenizer,
    output_dir: str,
) -> None:
    """Save a GPTQ-quantized model to disk for later reuse.

    Args:
        model: The quantized model.
        tokenizer: The associated tokenizer.
        output_dir: Directory to save the model and tokenizer.
    """
    logger.info("Saving quantized model to %s", output_dir)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("Quantized model saved")
