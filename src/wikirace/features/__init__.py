"""Reuse the same text matrices in each model's original feature order."""

from features import FeatureBuilder


def build_features(graph, texts, names):
    return FeatureBuilder(graph, {name: texts[name] for name in names})
