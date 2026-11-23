"""Train, validation and test splits by target article (Phase 4, item 1).

Test targets are never seen in training, so the models cannot look good by memorizing
particular targets (proposal, risk table: data leakage). Only the target articles are
split: start pages and pages along a path may appear in every split, since the agent
can pass through any page; only the target is new.
"""
import numpy as np

SPLITS = ("train", "validation", "test")
FRACTIONS = (0.70, 0.15, 0.15)


def split_targets(nodes: np.ndarray, seed: int, fractions: tuple[float, ...] = FRACTIONS) -> dict[str, np.ndarray]:
    """Shuffles the nodes and splits them into train, validation and test target sets (each sorted)."""
    if len(fractions) != len(SPLITS) or not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"Oranlar {len(SPLITS)} bölüm için toplamı 1 olmalı: {fractions}")
    shuffled = np.random.default_rng(seed).permutation(np.sort(np.asarray(nodes)))
    cuts = np.round(np.cumsum(fractions)[:-1] * len(shuffled)).astype(int)
    return {name: np.sort(part) for name, part in zip(SPLITS, np.split(shuffled, cuts), strict=True)}
