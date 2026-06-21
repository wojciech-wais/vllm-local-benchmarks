"""Scenario 3 — Multi-Turn Chat.

Simulates many concurrent users each holding a multi-turn conversation. The
conversation history grows every turn, and crucially turn ``k+1``'s prompt is
``turn_k_prompt + turn_k_generated_reply + new_user_message`` — i.e. it reuses
the *actual* tokens vLLM produced and cached in the previous turn. So every
turn after the first should hit a growing fraction of its prompt from cache,
and TTFT should fall as the conversation warms up.

    Turn 1: system(512) + user_msg_1(64)
    Turn 2: system + user_msg_1 + assistant_reply_1 + user_msg_2
    Turn N: <all previous history> + user_msg_N

Each user gets a distinct system prompt, so prefixes are shared *within* a user
but not across users.
"""

from __future__ import annotations

import numpy as np

from workloads.base_workload import BaseWorkload, Session, TurnRequest


class _ConversationSession(Session):
    def __init__(
        self,
        user_id: int,
        system_tokens: list[int],
        user_messages: list[list[int]],
        reply_len: int,
    ):
        self.user_id = user_id
        self.system_tokens = system_tokens
        self.user_messages = user_messages  # one per turn
        self.reply_len = reply_len
        self._turn = 0

    def first(self) -> TurnRequest:
        self._turn = 0
        prompt = list(self.system_tokens) + list(self.user_messages[0])
        return TurnRequest(
            prompt_token_ids=prompt,
            max_tokens=self.reply_len,
            turn_number=0,
            user_id=self.user_id,
            config_label="multiturn",
        )

    def advance(self, prev_full_token_ids: list[int]) -> TurnRequest | None:
        self._turn += 1
        if self._turn >= len(self.user_messages):
            return None
        # prev_full already = history + assistant reply for the previous turn.
        prompt = list(prev_full_token_ids) + list(self.user_messages[self._turn])
        return TurnRequest(
            prompt_token_ids=prompt,
            max_tokens=self.reply_len,
            turn_number=self._turn,
            user_id=self.user_id,
            config_label="multiturn",
        )


class MultiTurnChatWorkload(BaseWorkload):
    workload_type = "multiturn"
    arrival_rate = 3.0  # 3 rps total across all users/turns

    def __init__(
        self,
        *,
        seed: int,
        vocab_size: int,
        block_size: int = 16,
        num_users: int = 50,
        num_turns: int = 10,
        system_prompt_len: int = 512,
        user_msg_len_min: int = 64,
        user_msg_len_max: int = 128,
        reply_len: int = 128,
        **kwargs,
    ):
        super().__init__(seed=seed, vocab_size=vocab_size, block_size=block_size, **kwargs)
        self.num_users = num_users
        self.num_turns = num_turns
        self.system_prompt_len = self.round_to_block(system_prompt_len)
        self.user_msg_len_min = user_msg_len_min
        self.user_msg_len_max = user_msg_len_max
        self.reply_len = reply_len

    def build_sessions(self) -> list[Session]:
        sessions: list[Session] = []
        for uid in range(self.num_users):
            # Deterministic per-user content so runs are reproducible.
            user_rng = np.random.default_rng(self.seed + 1000 + uid)
            system_tokens = self.random_tokens(self.system_prompt_len, rng=user_rng)
            messages = []
            for _ in range(self.num_turns):
                mlen = int(
                    user_rng.integers(self.user_msg_len_min, self.user_msg_len_max + 1)
                )
                messages.append(self.random_tokens(mlen, rng=user_rng))
            sessions.append(
                _ConversationSession(uid, system_tokens, messages, self.reply_len)
            )
        return sessions

    def describe(self) -> dict:
        d = super().describe()
        d.update(
            num_users=self.num_users,
            num_turns=self.num_turns,
            system_prompt_len=self.system_prompt_len,
            reply_len=self.reply_len,
            total_requests=self.num_users * self.num_turns,
            note="prefix grows ~reply_len + user_msg per turn; hit rate grows with turn",
        )
        return d
