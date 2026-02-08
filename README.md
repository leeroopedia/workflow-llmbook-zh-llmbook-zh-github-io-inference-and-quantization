# LLM Inference and Quantization

> High-throughput LLM inference with vLLM and model compression via quantization (basic, bitsandbytes, GPTQ).

## Overview

### What is this?

A practical toolkit for deploying large language models efficiently. It covers two complementary concerns: **fast inference** (generating text from a model at high throughput) and **model compression** (reducing the memory footprint of a model so it fits on smaller or fewer GPUs). The code is based on the [LLMBook-zh](https://github.com/LLMBook-zh/LLMBook-zh.github.io) educational project.

### Why use this?

Large language models often require tens of gigabytes of GPU memory at full precision, making them expensive or impossible to deploy on consumer hardware. This workflow provides three approaches to shrink that footprint (8-bit and 4-bit quantization), plus a high-throughput serving engine (vLLM) that maximizes GPU utilization through PagedAttention and continuous batching. Without these techniques, you would need to either use expensive multi-GPU setups or accept much slower inference.

### When to use this?

- You have a trained model and need to **serve it for inference** with maximum throughput.
- Your model **does not fit in GPU memory** at full precision and you need quantization to reduce its footprint.
- You want to **reduce serving costs** by fitting a model on fewer or smaller GPUs.
- You want to **understand quantization fundamentals** before applying them in production.

**Example use cases:**
- Deploying LLaMA-2 7B Chat for a conversational application using vLLM
- Compressing a 13B parameter model from 26 GB to ~7 GB with 4-bit quantization
- Running a basic quantization demo to understand the scale/zero-point math

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (for inference and GPU-based quantization)
- The basic quantization demo runs on CPU only

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-llmbook-zh-llmbook-zh-github-io-inference-and-quantization.git
cd workflow-llmbook-zh-llmbook-zh-github-io-inference-and-quantization
pip install -r requirements.txt
```

### Basic Usage

**Run the basic quantization demo (no GPU needed):**

```bash
python scripts/demo_basic_quantization.py
```

**Run vLLM inference (requires GPU + model access):**

```bash
python scripts/run_inference.py --model meta-llama/Llama-2-7b-chat-hf
```

**Quantize a model with bitsandbytes (requires GPU):**

```bash
python scripts/run_quantization.py --model meta-llama/Llama-2-7b-hf --method bnb --bits 8
```

---

## Project Structure

```
workflow-llmbook-zh-llmbook-zh-github-io-inference-and-quantization/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── inference.yaml          # vLLM inference configuration
│   └── quantization.yaml       # Quantization configuration
├── src/
│   ├── __init__.py
│   ├── inference/
│   │   ├── __init__.py
│   │   └── vllm_engine.py      # vLLM wrapper with batch generation
│   └── quantization/
│       ├── __init__.py
│       ├── basic.py            # Quantize/dequantize from first principles
│       ├── bitsandbytes_quant.py  # 8-bit and 4-bit via bitsandbytes
│       └── gptq_quant.py       # GPTQ post-training quantization
├── scripts/
│   ├── run_inference.py        # Entry point: vLLM batch inference
│   ├── run_quantization.py     # Entry point: quantize a model
│   └── demo_basic_quantization.py  # Entry point: quantization math demo
├── examples/
│   └── prompts.json            # Sample prompts for inference
└── tests/
    └── test_basic_quantization.py  # Unit tests for quantization math
```

**Why this structure?** This is an inference/serving workflow with a model compression component. The `src/` directory separates inference (vLLM engine) from quantization (three methods), reflecting their distinct responsibilities. The `scripts/` directory provides clear entry points for each workflow step. Configuration is externalized to YAML files in `config/` so you can adjust parameters without modifying code.

---

## Configuration

### Inference Parameters (`config/inference.yaml`)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model` | HuggingFace model ID or local path | `meta-llama/Llama-2-7b-chat-hf` |
| `temperature` | Sampling temperature (0 = greedy) | `0.0` |
| `max_tokens` | Maximum new tokens to generate | `2048` |
| `presence_penalty` | Penalty for tokens that have appeared | `0.0` |
| `frequency_penalty` | Penalty proportional to token frequency | `0.0` |
| `tensor_parallel_size` | Number of GPUs for tensor parallelism | `1` |
| `gpu_memory_utilization` | Fraction of GPU memory to use | `0.90` |

### Quantization Parameters (`config/quantization.yaml`)

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model` | HuggingFace model ID or local path | `meta-llama/Llama-2-7b-hf` |
| `method` | Quantization method (`bnb` or `gptq`) | `bnb` |
| `bits` | Bit-width (4 or 8) | `8` |
| `device_map` | Device placement strategy | `auto` |
| `gptq.calibration_dataset` | Calibration dataset for GPTQ | `c4` |

---

## Detailed Usage

### Step 1: High-Throughput Inference with vLLM

vLLM uses PagedAttention for efficient KV-cache management and continuous batching for maximum GPU utilization.

```bash
# Greedy decoding with default prompts
python scripts/run_inference.py --model meta-llama/Llama-2-7b-chat-hf

# Custom prompts
python scripts/run_inference.py \
    --model meta-llama/Llama-2-7b-chat-hf \
    --prompts "Explain gravity" "What is Python?"

# From a prompts file
python scripts/run_inference.py \
    --model meta-llama/Llama-2-7b-chat-hf \
    --prompts-file examples/prompts.json \
    --output results.json

# Using a config file
python scripts/run_inference.py --config config/inference.yaml

# Multi-GPU tensor parallelism
python scripts/run_inference.py \
    --model meta-llama/Llama-2-70b-chat-hf \
    --tensor-parallel-size 4
```

### Step 2: Basic Quantization Principles (CPU Demo)

Understand the math behind quantization without needing a GPU or downloading a model.

```bash
# Default: 8-bit quantization over [-100, 80]
python scripts/demo_basic_quantization.py

# 4-bit quantization
python scripts/demo_basic_quantization.py --n-bits 4

# Custom input range
python scripts/demo_basic_quantization.py --alpha -50 --beta 50 --n-bits 8
```

### Step 3: Bitsandbytes Quantization

Reduce model memory with a single flag. No calibration data needed.

```bash
# 8-bit (~50% memory reduction)
python scripts/run_quantization.py --model meta-llama/Llama-2-7b-hf --method bnb --bits 8

# 4-bit (~75% memory reduction)
python scripts/run_quantization.py --model meta-llama/Llama-2-7b-hf --method bnb --bits 4
```

### Step 4: GPTQ Quantization

Higher-quality 4-bit quantization using calibration data.

```bash
# 4-bit GPTQ with c4 calibration
python scripts/run_quantization.py \
    --model meta-llama/Llama-2-7b-hf \
    --method gptq \
    --bits 4

# Save the quantized model for reuse
python scripts/run_quantization.py \
    --model meta-llama/Llama-2-7b-hf \
    --method gptq \
    --bits 4 \
    --save-dir ./quantized_model
```

---

## Development

### Running Tests

The basic quantization tests run on CPU without any model downloads:

```bash
pytest tests/ -v
```

### Code Style

The project uses type hints throughout and follows standard Python conventions. Logging is used at INFO level for progress and DEBUG level for implementation details.

---

## References

- [LLMBook-zh](https://github.com/LLMBook-zh/LLMBook-zh.github.io) - Source educational repository
- [vLLM Documentation](https://docs.vllm.ai) - vLLM inference engine
- [Bitsandbytes](https://huggingface.co/docs/bitsandbytes) - 8-bit and 4-bit quantization
- [AutoGPTQ](https://github.com/AutoGPTQ/AutoGPTQ) - GPTQ quantization implementation
- [HuggingFace Quantization Guide](https://huggingface.co/docs/transformers/quantization) - Overview of quantization methods in Transformers

---

## License

This project is for educational purposes, based on the LLMBook-zh materials.
