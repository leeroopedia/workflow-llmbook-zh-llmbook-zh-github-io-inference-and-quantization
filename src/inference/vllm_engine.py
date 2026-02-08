"""High-throughput inference engine using vLLM.

vLLM leverages PagedAttention for efficient KV-cache management and
continuous batching for maximum GPU utilization. This module wraps the
vLLM API into a convenient interface for batch text generation.

Reference: code/9.1 vLLM实践.py from LLMBook-zh
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import vllm

logger = logging.getLogger(__name__)


@dataclass
class SamplingConfig:
    """Configuration for sampling / decoding parameters.

    Attributes:
        temperature: Sampling temperature. 0 means greedy decoding.
        max_tokens: Maximum number of new tokens to generate.
        presence_penalty: Penalizes tokens that have appeared at least once.
        frequency_penalty: Penalizes tokens proportional to their frequency.
        top_p: Nucleus sampling probability threshold.
    """

    temperature: float = 0.0
    max_tokens: int = 2048
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    top_p: float = 1.0


class VLLMEngine:
    """Wrapper around the vLLM inference engine.

    Args:
        model: HuggingFace model ID or local path
            (e.g. ``"meta-llama/Llama-2-7b-chat-hf"``).
        tensor_parallel_size: Number of GPUs for tensor parallelism.
        dtype: Data type for model weights (``"auto"``, ``"float16"``, ``"bfloat16"``).
        gpu_memory_utilization: Fraction of GPU memory to reserve for vLLM.

    Example::

        engine = VLLMEngine("meta-llama/Llama-2-7b-chat-hf")
        results = engine.generate(["[INST] Hello! [/INST]"])
        print(results[0])
    """

    def __init__(
        self,
        model: str,
        tensor_parallel_size: int = 1,
        dtype: str = "auto",
        gpu_memory_utilization: float = 0.90,
    ) -> None:
        logger.info("Initializing vLLM engine with model=%s", model)
        self.model_name = model
        self.llm = vllm.LLM(
            model=model,
            tensor_parallel_size=tensor_parallel_size,
            dtype=dtype,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        logger.info("vLLM engine ready")

    def generate(
        self,
        prompts: list[str],
        sampling_config: Optional[SamplingConfig] = None,
    ) -> list[str]:
        """Generate text completions for a batch of prompts.

        Args:
            prompts: List of prompt strings. For chat models, use the
                appropriate chat template (e.g. ``[INST] ... [/INST]``
                for LLaMA-2 Chat).
            sampling_config: Decoding configuration. Uses greedy defaults
                if not provided.

        Returns:
            List of generated text strings, one per prompt.
        """
        if sampling_config is None:
            sampling_config = SamplingConfig()

        sampling_params = vllm.SamplingParams(
            temperature=sampling_config.temperature,
            max_tokens=sampling_config.max_tokens,
            presence_penalty=sampling_config.presence_penalty,
            frequency_penalty=sampling_config.frequency_penalty,
            top_p=sampling_config.top_p,
        )

        logger.info("Generating for %d prompts", len(prompts))
        outputs = self.llm.generate(prompts, sampling_params=sampling_params)

        results = [output.outputs[0].text for output in outputs]
        logger.info("Generation complete")
        return results

    @staticmethod
    def format_llama2_chat(user_message: str) -> str:
        """Format a user message into LLaMA-2 Chat template.

        Args:
            user_message: The user's input message.

        Returns:
            Formatted prompt string with [INST] markers.
        """
        return f"[INST] {user_message} [/INST]"
