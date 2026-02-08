"""Basic symmetric quantization and dequantization.

Implements the fundamental quantization/dequantization operations that map
floating-point tensors to lower-bit integer representations and back.
This demonstrates the core math behind all quantization methods.

The quantization formula:
    x_q = round(x / S + Z)          (clamped to [alpha_q, beta_q])

The dequantization formula:
    x_hat = S * (x_q - Z)

Where:
    S = (beta - alpha) / (beta_q - alpha_q)   (scale factor)
    Z = round((beta * alpha_q - alpha * beta_q) / (beta - alpha))  (zero point)

Reference: code/9.2 量化示例.py from LLMBook-zh
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch

logger = logging.getLogger(__name__)


@dataclass
class QuantizationParams:
    """Parameters for symmetric quantization.

    Attributes:
        scale: Scale factor mapping float range to int range.
        zero_point: Offset ensuring correct zero mapping.
        alpha_q: Minimum representable quantized value.
        beta_q: Maximum representable quantized value.
        n_bits: Number of quantization bits.
    """

    scale: float
    zero_point: int
    alpha_q: int
    beta_q: int
    n_bits: int


def compute_quantization_params(
    alpha: float,
    beta: float,
    n_bits: int = 8,
) -> QuantizationParams:
    """Compute quantization scale and zero-point from the input value range.

    Args:
        alpha: Minimum value in the input tensor (or desired clipping min).
        beta: Maximum value in the input tensor (or desired clipping max).
        n_bits: Target quantization bit-width. Defaults to 8.

    Returns:
        QuantizationParams with computed scale, zero point, and int range.

    Raises:
        ValueError: If alpha >= beta or n_bits < 2.
    """
    if alpha >= beta:
        raise ValueError(f"alpha ({alpha}) must be less than beta ({beta})")
    if n_bits < 2:
        raise ValueError(f"n_bits ({n_bits}) must be >= 2")

    alpha_q = -(2 ** (n_bits - 1))
    beta_q = 2 ** (n_bits - 1) - 1

    scale = (beta - alpha) / (beta_q - alpha_q)
    zero_point = int(round((beta * alpha_q - alpha * beta_q) / (beta - alpha)))

    logger.debug(
        "Computed quantization params: S=%.6f, Z=%d, range=[%d, %d]",
        scale, zero_point, alpha_q, beta_q,
    )

    return QuantizationParams(
        scale=scale,
        zero_point=zero_point,
        alpha_q=alpha_q,
        beta_q=beta_q,
        n_bits=n_bits,
    )


def quantize(
    x: torch.Tensor,
    params: Optional[QuantizationParams] = None,
    n_bits: int = 8,
) -> tuple[torch.Tensor, QuantizationParams]:
    """Quantize a floating-point tensor to n-bit integer representation.

    Args:
        x: Input floating-point tensor to quantize.
        params: Pre-computed quantization parameters. If None, parameters
            are computed from the tensor's min/max values.
        n_bits: Bit-width for quantization (used only when params is None).

    Returns:
        Tuple of (quantized integer tensor, quantization parameters used).

    Example::

        x = torch.randn(3, 4)
        x_q, params = quantize(x, n_bits=8)
        x_hat = dequantize(x_q, params)
        error = (x - x_hat).abs().max()
    """
    if params is None:
        alpha = x.min().item()
        beta = x.max().item()
        # Avoid degenerate case where all values are equal
        if alpha == beta:
            beta = alpha + 1.0
        params = compute_quantization_params(alpha, beta, n_bits)

    x_q = (x / params.scale + params.zero_point).round()
    x_q = torch.clamp(x_q, min=params.alpha_q, max=params.beta_q)

    return x_q, params


def dequantize(x_q: torch.Tensor, params: QuantizationParams) -> torch.Tensor:
    """Dequantize an integer tensor back to floating-point representation.

    Args:
        x_q: Quantized integer tensor.
        params: Quantization parameters used during quantization.

    Returns:
        Reconstructed floating-point tensor (approximate).
    """
    x_q_int = x_q.to(torch.int32)
    x = params.scale * (x_q_int - params.zero_point)
    return x.to(torch.float32)
