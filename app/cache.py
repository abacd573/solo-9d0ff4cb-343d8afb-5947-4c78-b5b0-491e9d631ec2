"""Per-session score cache for restricted-vocabulary predictions.

A cached raw score for the pair ``(input_id, cand_id)`` is valid only while
the three parameter rows it depends on stay untouched:

* ``embed[input_id]``  -- the input token's embedding (shared weight)
* ``bias[input_id]``   -- the input token's independent weight
* ``embed[cand_id]``   -- the output weight of the candidate, which lives in
                          ``head = embed.T`` and therefore is the same row

Each parameter row carries a monotonically increasing version.  An entry
stores the versions captured when its score was computed; the entry is
reused only when all three versions still match.  Every cache is bound to
one browser session and holds at most ``SCORE_CACHE_LIMIT`` entries; the
least recently used entry is evicted once the cap is reached.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

# Requirement: at most 64 cached scores per session.
SCORE_CACHE_LIMIT = 64


def fresh_versions() -> dict[str, list[int]]:
    """All rows start at version 0."""
    from .model import V

    return {
        "embed": [0] * V,
        "bias": [0] * V,
    }


def fresh_cache() -> "ScoreCache":
    return ScoreCache()


class ScoreCache:
    """Ordered LRU mapping ``"input_id:cand_id"`` -> cache entry."""

    def __init__(self, limit: int = SCORE_CACHE_LIMIT) -> None:
        self._entries: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.limit = limit

    # -- (de)serialisation -------------------------------------------------

    def to_state(self) -> list[dict[str, Any]]:
        """JSON-friendly dump, preserving LRU (oldest-first) order."""
        return [
            {
                "key": key,
                "input_id": entry["input_id"],
                "cand_id": entry["cand_id"],
                "score": entry["score"],
                "embed_ver_in": entry["embed_ver_in"],
                "bias_ver_in": entry["bias_ver_in"],
                "embed_ver_cand": entry["embed_ver_cand"],
            }
            for key, entry in self._entries.items()
        ]

    @classmethod
    def from_state(cls, raw: Any, limit: int = SCORE_CACHE_LIMIT) -> "ScoreCache":
        cache = cls(limit=limit)
        if not isinstance(raw, list):
            return cache
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                key = str(item["key"])
                entry = {
                    "input_id": int(item["input_id"]),
                    "cand_id": int(item["cand_id"]),
                    "score": float(item["score"]),
                    "embed_ver_in": int(item["embed_ver_in"]),
                    "bias_ver_in": int(item["bias_ver_in"]),
                    "embed_ver_cand": int(item["embed_ver_cand"]),
                }
            except (KeyError, TypeError, ValueError):
                # A hand-edited/corrupt state file must never crash a request.
                continue
            cache._entries[key] = entry
        # Re-apply the capacity if an older state somehow exceeded it.
        while len(cache._entries) > cache.limit:
            cache._entries.popitem(last=False)
        return cache

    # -- lookup / mutation -------------------------------------------------

    @staticmethod
    def key_for(input_id: int, cand_id: int) -> str:
        return f"{input_id}:{cand_id}"

    def get(
        self, input_id: int, cand_id: int, versions: dict[str, list[int]]
    ) -> float | None:
        """Return the still-valid cached score, or ``None``.

        A hit refreshes the entry's recency (LRU).  An entry whose captured
        row versions no longer match is treated as absent and dropped.
        """
        key = self.key_for(input_id, cand_id)
        entry = self._entries.get(key)
        if entry is None:
            return None
        if (
            entry["embed_ver_in"] != versions["embed"][input_id]
            or entry["bias_ver_in"] != versions["bias"][input_id]
            or entry["embed_ver_cand"] != versions["embed"][cand_id]
        ):
            # Stale entry: its dependency rows changed since the score was
            # computed. Drop it immediately rather than wait for eviction.
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return entry["score"]

    def put(
        self,
        input_id: int,
        cand_id: int,
        score: float,
        versions: dict[str, list[int]],
    ) -> None:
        """Store a freshly computed score with the current row versions."""
        key = self.key_for(input_id, cand_id)
        self._entries[key] = {
            "input_id": input_id,
            "cand_id": cand_id,
            "score": float(score),
            "embed_ver_in": versions["embed"][input_id],
            "bias_ver_in": versions["bias"][input_id],
            "embed_ver_cand": versions["embed"][cand_id],
        }
        self._entries.move_to_end(key)
        while len(self._entries) > self.limit:
            self._entries.popitem(last=False)

    def purge_invalid(self, versions: dict[str, list[int]]) -> int:
        """Drop every entry whose captured row versions are outdated.

        Returns the number of removed entries.  Called eagerly after a
        parameter mutation so the displayed cache size never counts scores
        that could not be reused anyway.
        """
        stale_keys = [
            key
            for key, entry in self._entries.items()
            if (
                entry["embed_ver_in"] != versions["embed"][entry["input_id"]]
                or entry["bias_ver_in"] != versions["bias"][entry["input_id"]]
                or entry["embed_ver_cand"]
                != versions["embed"][entry["cand_id"]]
            )
        ]
        for key in stale_keys:
            self._entries.pop(key, None)
        return len(stale_keys)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
