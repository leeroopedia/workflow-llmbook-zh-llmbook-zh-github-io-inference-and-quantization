#!/usr/bin/env python3
"""Run high-throughput inference using the vLLM engine.

Usage:
    python scripts/run_inference.py --model meta-llama/Llama-2-7b-chat-hf
    python scripts/run_inference.py --model meta-llama/Llama-2-7b-chat-hf --prompts "How are you?" "Tell me a joke"
    python scripts/run_inference.py --config config/inference.yaml
    python scripts/run_inference.py --help
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.vllm_engine import SamplingConfig, VLLMEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


DEFAULT_PROMPTS = [
    "How are you?",
    "1 + 1 = ?",
    "Can you tell me a joke?",
]


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file."""
    import yaml

    with open(config_path) as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default="meta-llama/Llama-2-7b-chat-hf",
        help="HuggingFace model ID or local path (default: meta-llama/Llama-2-7b-chat-hf)",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        type=str,
        default=None,
        help="Prompts to generate from. If not set, uses built-in examples.",
    )
    parser.add_argument(
        "--prompts-file",
        type=str,
        default=None,
        help="Path to a JSON file containing a list of prompt strings.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (overrides other arguments).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature. 0 = greedy decoding (default: 0.0).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Maximum number of new tokens to generate (default: 2048).",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Number of GPUs for tensor parallelism (default: 1).",
    )
    parser.add_argument(
        "--chat-format",
        action="store_true",
        default=True,
        help="Wrap prompts in LLaMA-2 Chat format [INST]...[/INST] (default: True).",
    )
    parser.add_argument(
        "--no-chat-format",
        action="store_true",
        help="Disable chat format wrapping.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save results as JSON.",
    )

    args = parser.parse_args()

    # Load config file if provided
    if args.config:
        config = load_config(args.config)
        model = config.get("model", args.model)
        temperature = config.get("temperature", args.temperature)
        max_tokens = config.get("max_tokens", args.max_tokens)
        tp_size = config.get("tensor_parallel_size", args.tensor_parallel_size)
    else:
        model = args.model
        temperature = args.temperature
        max_tokens = args.max_tokens
        tp_size = args.tensor_parallel_size

    # Resolve prompts
    if args.prompts_file:
        with open(args.prompts_file) as f:
            prompts = json.load(f)
    elif args.prompts:
        prompts = args.prompts
    else:
        prompts = DEFAULT_PROMPTS

    use_chat_format = not args.no_chat_format

    logger.info("Model: %s", model)
    logger.info("Prompts: %d", len(prompts))
    logger.info("Temperature: %.2f, Max tokens: %d", temperature, max_tokens)

    # Initialize engine
    engine = VLLMEngine(model=model, tensor_parallel_size=tp_size)

    # Format prompts if chat format is enabled
    if use_chat_format:
        formatted_prompts = [VLLMEngine.format_llama2_chat(p) for p in prompts]
    else:
        formatted_prompts = prompts

    # Generate
    sampling_config = SamplingConfig(
        temperature=temperature,
        max_tokens=max_tokens,
    )
    results = engine.generate(formatted_prompts, sampling_config)

    # Display results
    for prompt, output in zip(prompts, results):
        print(f"\n{'='*60}")
        print(f"Prompt: {prompt}")
        print(f"Output: {output}")

    # Optionally save to file
    if args.output:
        output_data = [
            {"prompt": p, "output": o} for p, o in zip(prompts, results)
        ]
        with open(args.output, "w") as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        logger.info("Results saved to %s", args.output)

    logger.info("Inference complete")


if __name__ == "__main__":
    main()
