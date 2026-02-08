"""Tests for the basic quantization module.

These tests verify the core quantization/dequantization math without
requiring a GPU or any model downloads.
"""

import pytest
import torch

from src.quantization.basic import (
    QuantizationParams,
    compute_quantization_params,
    dequantize,
    quantize,
)


class TestComputeQuantizationParams:
    def test_8bit_standard_range(self):
        params = compute_quantization_params(alpha=-100.0, beta=80.0, n_bits=8)
        assert params.alpha_q == -128
        assert params.beta_q == 127
        assert params.n_bits == 8
        assert params.scale > 0

    def test_4bit_range(self):
        params = compute_quantization_params(alpha=-1.0, beta=1.0, n_bits=4)
        assert params.alpha_q == -8
        assert params.beta_q == 7

    def test_invalid_range(self):
        with pytest.raises(ValueError, match="alpha.*must be less than beta"):
            compute_quantization_params(alpha=10.0, beta=5.0)

    def test_invalid_bits(self):
        with pytest.raises(ValueError, match="n_bits.*must be >= 2"):
            compute_quantization_params(alpha=-1.0, beta=1.0, n_bits=1)


class TestQuantize:
    def test_output_in_range(self):
        x = torch.randn(5, 5)
        x_q, params = quantize(x, n_bits=8)
        assert x_q.min().item() >= params.alpha_q
        assert x_q.max().item() <= params.beta_q

    def test_with_precomputed_params(self):
        params = compute_quantization_params(-100.0, 80.0, n_bits=8)
        x = torch.tensor([-50.0, 0.0, 40.0])
        x_q, returned_params = quantize(x, params)
        assert returned_params is params
        assert x_q.shape == x.shape

    def test_constant_tensor(self):
        x = torch.ones(3, 3) * 5.0
        x_q, params = quantize(x, n_bits=8)
        # All values should quantize to the same integer
        assert (x_q == x_q[0, 0]).all()


class TestDequantize:
    def test_roundtrip_error_bounded(self):
        params = compute_quantization_params(-100.0, 80.0, n_bits=8)
        x = torch.tensor([-50.0, 0.0, 40.0, -100.0, 80.0])
        x_q, _ = quantize(x, params)
        x_hat = dequantize(x_q, params)
        max_error = (x - x_hat).abs().max().item()
        # Error should be bounded by half the scale factor
        assert max_error <= params.scale / 2 + 1e-5

    def test_output_dtype(self):
        params = compute_quantization_params(-1.0, 1.0, n_bits=8)
        x_q = torch.tensor([0, 1, -1], dtype=torch.float32)
        x_hat = dequantize(x_q, params)
        assert x_hat.dtype == torch.float32


class TestEndToEnd:
    def test_8bit_quantization(self):
        torch.manual_seed(42)
        x = torch.randn(10, 10) * 50
        x_q, params = quantize(x, n_bits=8)
        x_hat = dequantize(x_q, params)

        # Reconstructed values should be close to originals
        max_error = (x - x_hat).abs().max().item()
        assert max_error < params.scale

    def test_4bit_quantization_higher_error(self):
        torch.manual_seed(42)
        x = torch.randn(10, 10) * 50
        x_q_8, params_8 = quantize(x, n_bits=8)
        x_q_4, params_4 = quantize(x, n_bits=4)
        x_hat_8 = dequantize(x_q_8, params_8)
        x_hat_4 = dequantize(x_q_4, params_4)

        error_8 = (x - x_hat_8).abs().mean().item()
        error_4 = (x - x_hat_4).abs().mean().item()

        # 4-bit should have higher error than 8-bit
        assert error_4 > error_8
