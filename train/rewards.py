"""Re-export verifiable GRPO rewards from the core `ling_compress` package."""

from ling_compress.rewards import grpo_reward_func, score_single_completion

__all__ = ["grpo_reward_func", "score_single_completion"]
