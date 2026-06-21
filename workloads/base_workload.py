"""Abstract workload model.

A workload produces a list of :class:`Session` objects. A *session* is a
sequence of one or more turns; turn ``k+1``'s prompt may depend on the tokens
produced in turn ``k`` (this is what makes the multi-turn scenario realistic —
the assistant reply generated in one turn becomes cached prefix for the next).

Prompts are expressed directly as token-id lists. Working at the token level
(rather than text) gives us exact control over prompt length and over which
prefixes are byte-for-byte identical, which is exactly what determines prefix
cache hits. The KV block size is 16 tokens, so shared prefixes are generated as
multiples of the block size where full-block reuse is intended.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass
class TurnRequest:
    """One request to submit to the engine."""

    prompt_token_ids: list[int]
    max_tokens: int
    turn_number: int = 0
    user_id: int = -1
    config_label: str = ""


class Session(ABC):
    """A sequence of turns. Single-turn workloads override only :meth:`first`."""

    @abstractmethod
    def first(self) -> TurnRequest:
        ...

    def advance(self, prev_full_token_ids: list[int]) -> TurnRequest | None:
        """Given the full token sequence (prompt + generated output) of the
        previous turn, return the next turn, or ``None`` if the session is done.
        """
        return None


class SingleTurnSession(Session):
    def __init__(self, request: TurnRequest):
        self._request = request

    def first(self) -> TurnRequest:
        return self._request


class BaseWorkload(ABC):
    """Base class for all workload scenarios."""

    #: one of "random" | "shared_prompt" | "multiturn"
    workload_type: str = "base"
    #: target aggregate arrival rate (requests/turns per second)
    arrival_rate: float = 5.0

    def __init__(
        self,
        *,
        seed: int,
        vocab_size: int,
        block_size: int = 16,
        min_token_id: int = 256,
    ):
        self.seed = seed
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.min_token_id = min_token_id
        self.rng = np.random.default_rng(seed)

    # -- token helpers ------------------------------------------------------ #
    def random_tokens(self, n: int, rng: np.random.Generator | None = None) -> list[int]:
        """Generate ``n`` random token ids in ``[min_token_id, vocab_size)``.

        Low ids (special tokens) are avoided so prompts behave like ordinary
        text; the exact ids do not matter for KV-cache behaviour, only that
        identical prefixes produce identical token sequences.
        """
        r = rng if rng is not None else self.rng
        hi = max(self.min_token_id + 1024, self.vocab_size)
        return r.integers(self.min_token_id, hi, size=n).tolist()

    def round_to_block(self, n: int) -> int:
        """Round a length down to a whole number of KV blocks."""
        return max(self.block_size, (n // self.block_size) * self.block_size)

    # -- workload interface ------------------------------------------------- #
    @abstractmethod
    def build_sessions(self) -> list[Session]:
        """Return all sessions for this workload (already in submission order)."""
        ...

    def describe(self) -> dict:
        """Human-readable summary for logging / summary.json."""
        return {
            "workload_type": self.workload_type,
            "arrival_rate": self.arrival_rate,
            "seed": self.seed,
            "block_size": self.block_size,
        }
