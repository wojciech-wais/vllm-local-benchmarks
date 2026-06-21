"""Scenario 2 — Shared System Prompt.

Models RAG pipelines and chat assistants that prepend a fixed system prompt
(instructions + retrieved documents) to every request. With APC enabled, after
the first request computes the system-prompt blocks, every later request reuses
them for free; only the unique user query must be computed.

Expected steady-state block hit rate ≈ system_prompt_len / total_prompt_len.

The class also supports ``num_distinct_prompts > 1`` (a *bank* of distinct
system prompts cycled across requests). This is used by the eviction-pressure
experiment to make many prefixes compete for limited cache blocks.
"""

from __future__ import annotations

import numpy as np

from workloads.base_workload import BaseWorkload, Session, SingleTurnSession, TurnRequest


class SharedSystemPromptWorkload(BaseWorkload):
    workload_type = "shared_prompt"
    arrival_rate = 5.0  # 5 rps Poisson

    def __init__(
        self,
        *,
        seed: int,
        vocab_size: int,
        block_size: int = 16,
        system_prompt_len: int = 512,
        num_requests: int = 500,
        query_len_min: int = 64,
        query_len_max: int = 128,
        output_len: int = 128,
        num_distinct_prompts: int = 1,
        **kwargs,
    ):
        super().__init__(seed=seed, vocab_size=vocab_size, block_size=block_size, **kwargs)
        # Round the system prompt to whole blocks so the entire prefix is reusable.
        self.system_prompt_len = self.round_to_block(system_prompt_len)
        self.num_requests = num_requests
        self.query_len_min = query_len_min
        self.query_len_max = query_len_max
        self.output_len = output_len
        self.num_distinct_prompts = max(1, num_distinct_prompts)

        # Generate the bank of fixed system prompts with a dedicated, separate
        # RNG so the exact same prompt token ids are reproduced run-to-run
        # (identical token ids are what make the blocks cache-hittable).
        sys_rng = np.random.default_rng(seed + 1)
        self.system_prompts: list[list[int]] = [
            self.random_tokens(self.system_prompt_len, rng=sys_rng)
            for _ in range(self.num_distinct_prompts)
        ]

    def build_sessions(self) -> list[Session]:
        sessions: list[Session] = []
        label = (
            f"sys{self.system_prompt_len}"
            if self.num_distinct_prompts == 1
            else f"sys{self.system_prompt_len}_n{self.num_distinct_prompts}"
        )
        for i in range(self.num_requests):
            sys_tokens = self.system_prompts[i % self.num_distinct_prompts]
            qlen = int(self.rng.integers(self.query_len_min, self.query_len_max + 1))
            user_query = self.random_tokens(qlen)
            prompt = list(sys_tokens) + user_query
            sessions.append(
                SingleTurnSession(
                    TurnRequest(
                        prompt_token_ids=prompt,
                        max_tokens=self.output_len,
                        config_label=label,
                    )
                )
            )
        return sessions

    @property
    def expected_steady_hit_rate(self) -> float:
        avg_query = (self.query_len_min + self.query_len_max) / 2
        total = self.system_prompt_len + avg_query
        return self.system_prompt_len / total

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            system_prompt_len=self.system_prompt_len,
            num_requests=self.num_requests,
            num_distinct_prompts=self.num_distinct_prompts,
            query_len=f"uniform({self.query_len_min},{self.query_len_max})",
            output_len=self.output_len,
            expected_steady_hit_rate=round(self.expected_steady_hit_rate, 3),
        )
        return d
