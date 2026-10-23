"""Hedef maddelere göre ayrılmış eğitim, doğrulama ve test bölümleri (4. aşama, 1. madde).

Test hedefleri eğitimde hiç görülmez; böylece modeller belirli hedefleri ezberleyerek
iyi görünemez (öneri belgesi, risk tablosu: veri sızıntısı). Bölme yalnızca hedef
maddeler üzerindedir: başlangıç sayfaları ve yol üzerindeki sayfalar her bölümde
görülebilir, çünkü ajan da her sayfadan geçebilir; yalnızca hedef yenidir.
"""
import numpy as np

SPLITS = ("train", "validation", "test")
FRACTIONS = (0.70, 0.15, 0.15)


def split_targets(nodes: np.ndarray, seed: int, fractions: tuple[float, ...] = FRACTIONS) -> dict[str, np.ndarray]:
    """Düğümleri karıştırıp eğitim, doğrulama ve test hedef kümelerine böler (her biri sıralı)."""
    if len(fractions) != len(SPLITS) or not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"Oranlar {len(SPLITS)} bölüm için toplamı 1 olmalı: {fractions}")
    shuffled = np.random.default_rng(seed).permutation(np.sort(np.asarray(nodes)))
    cuts = np.round(np.cumsum(fractions)[:-1] * len(shuffled)).astype(int)
    return {name: np.sort(part) for name, part in zip(SPLITS, np.split(shuffled, cuts), strict=True)}
