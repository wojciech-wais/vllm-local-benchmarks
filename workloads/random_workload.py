"""Scenario 1 — Random Workload.

Baseline with essentially zero cache reuse. Every request is a unique random
token sequence, so (apart from incidental block-hash collisions) no prefix
blocks are shared. This establishes the honest "no caching benefit" baseline:
if APC shows an improvement here, the benchmark is lying.
"""

from __future__ import annotations

from workloads.base_workload import BaseWorkload, Session, SingleTurnSession, TurnRequest


class RandomWorkload(BaseWorkload):
    workload_type = "random"
    arrival_rate = 5.0  # 5 rps Poisson

    def __init__(
        self,
        *,
        seed: int,
        vocab_size: int,
        block_size: int = 16,
        num_requests: int = 500,
        prompt_len_min: int = 256,
        prompt_len_max: int = 512,
        output_len: int = 128,
        **kwargs,
    ):
        super().__init__(seed=seed, vocab_size=vocab_size, block_size=block_size, **kwargs)
        self.num_requests = num_requests
        self.prompt_len_min = prompt_len_min
        self.prompt_len_max = prompt_len_max
        self.output_len = output_len

    def build_sessions(self) -> list[Session]:
        sessions: list[Session] = []
        for _ in range(self.num_requests):
            plen = int(self.rng.integers(self.prompt_len_min, self.prompt_len_max + 1))
            prompt = self.random_tokens(plen)
            sessions.append(
                SingleTurnSession(
                    TurnRequest(
                        prompt_token_ids=prompt,
                        max_tokens=self.output_len,
                        config_label="random",
                    )
                )
            )
        return sessions

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            num_requests=self.num_requests,
            prompt_len=f"uniform({self.prompt_len_min},{self.prompt_len_max})",
            output_len=self.output_len,
            expected_hit_rate="~0%",
        )
        return d
