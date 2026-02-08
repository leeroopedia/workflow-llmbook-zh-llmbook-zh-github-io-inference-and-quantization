#!/usr/bin/env python3
"""Demonstrate basic 8-bit symmetric quantization from first principles.

This script shows how floating-point tensors are mapped to integer
representations and back, illustrating the fundamental math behind
all quantization methods. No GPU required.

Usage:
    python scripts/demo_basic_quantization.py
    python scripts/demo_basic_quantization.py --n-bits 4
    python scripts/demo_basic_quantization.py --alpha -100 --beta 80
    python scripts/demo_basic_quantization.py --help
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.quantization.basic import compute_quantization_params, dequantize, quantize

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
        "--n-bits", type=int, default=8,
        help="Quantization bit-width (default: 8).",
    )
    parser.add_argument(
        "--alpha", type=float, default=-100.0,
        help="Minimum input value (default: -100.0).",
    )
    parser.add_argument(
        "--beta", type=float, default=80.0,
        help="Maximum input value (default: 80.0).",
    )
    parser.add_argument(
        "--rows", type=int, default=2,
        help="Number of rows in the sample tensor (default: 2).",
    )
    parser.add_argument(
        "--cols", type=int, default=3,
        help="Number of columns in the sample tensor (default: 3).",
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Random seed (default: 0).",
    )
    args = parser.parse_args()

    np.random.seed(args.seed)

    # Create a random float tensor in the specified range
    x_np = np.random.uniform(
        low=args.alpha, high=args.beta,
        size=(args.rows, args.cols),
    ).astype(np.float32)
    x = torch.from_numpy(x_np)

    print(f"{'='*60}")
    print(f"Basic {args.n_bits}-bit Symmetric Quantization Demo")
    print(f"{'='*60}")
    print(f"\nInput range: [{args.alpha}, {args.beta}]")
    print(f"Input tensor ({args.rows}x{args.cols}):")
    print(x)

    # Compute quantization parameters
    params = compute_quantization_params(args.alpha, args.beta, args.n_bits)
    print(f"\nQuantization parameters:")
    print(f"  Scale (S)     = {params.scale:.6f}")
    print(f"  Zero point (Z)= {params.zero_point}")
    print(f"  Int range     = [{params.alpha_q}, {params.beta_q}]")

    # Quantize
    x_q, _ = quantize(x, params)
    print(f"\n{args.n_bits}-bit quantized tensor:")
    print(x_q)

    # Dequantize
    x_hat = dequantize(x_q, params)
    print(f"\nDequantized (reconstructed) tensor:")
    print(x_hat)

    # Compute error
    error = (x - x_hat).abs()
    print(f"\nAbsolute error:")
    print(error)
    print(f"\nMax absolute error: {error.max().item():.6f}")
    print(f"Mean absolute error: {error.mean().item():.6f}")
    print(f"Theoretical max error (S/2): {params.scale / 2:.6f}")

    logger.info("Demo complete")


if __name__ == "__main__":
    main()
