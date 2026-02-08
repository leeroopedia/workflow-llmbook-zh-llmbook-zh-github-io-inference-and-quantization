#!/usr/bin/env python3
"""Quantize a pre-trained model using bitsandbytes or GPTQ.

Usage:
    python scripts/run_quantization.py --model meta-llama/Llama-2-7b-hf --method bnb --bits 8
    python scripts/run_quantization.py --model meta-llama/Llama-2-7b-hf --method gptq --bits 4
    python scripts/run_quantization.py --model meta-llama/Llama-2-7b-hf --method gptq --bits 4 --save-dir ./quantized_model
    python scripts/run_quantization.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HuggingFace model ID or local path (e.g. meta-llama/Llama-2-7b-hf).",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["bnb", "gptq"],
        required=True,
        help="Quantization method: 'bnb' (bitsandbytes) or 'gptq' (GPTQ).",
    )
    parser.add_argument(
        "--bits",
        type=int,
        choices=[4, 8],
        default=4,
        help="Quantization bit-width (default: 4).",
    )
    parser.add_argument(
        "--calibration-dataset",
        type=str,
        default="c4",
        help="Calibration dataset for GPTQ (default: c4). Ignored for bnb.",
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default="auto",
        help="Device mapping strategy (default: auto).",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=None,
        help="Directory to save the quantized model (GPTQ only).",
    )

    args = parser.parse_args()

    logger.info("Model: %s", args.model)
    logger.info("Method: %s, Bits: %d", args.method, args.bits)

    if args.method == "bnb":
        from src.quantization.bitsandbytes_quant import load_model_bnb

        if args.bits not in (4, 8):
            parser.error("bitsandbytes supports 4 or 8 bits")

        model, tokenizer = load_model_bnb(
            model_name=args.model,
            bits=args.bits,
            device_map=args.device_map,
        )

    elif args.method == "gptq":
        from src.quantization.gptq_quant import load_model_gptq, save_quantized_model

        model, tokenizer = load_model_gptq(
            model_name=args.model,
            bits=args.bits,
            calibration_dataset=args.calibration_dataset,
            device_map=args.device_map,
        )

        if args.save_dir:
            save_quantized_model(model, tokenizer, args.save_dir)

    # Report memory usage
    if torch.cuda.is_available():
        mem_gb = torch.cuda.memory_allocated() / 1e9
        logger.info("Final GPU memory usage: %.2f GB", mem_gb)
    else:
        logger.info("No CUDA device available; model loaded on CPU")

    logger.info("Quantization complete")


if __name__ == "__main__":
    main()
