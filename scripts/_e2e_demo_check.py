"""Minimal E2E browser-to-Kaggle workflow verification script."""

from __future__ import annotations


def compute_demo_ratio(numerator: int, denominator: int) -> float:
    if denominator == 0:
        raise ValueError("denominator must be non-zero")
    return float(numerator / denominator)


if __name__ == "__main__":
    val = compute_demo_ratio(10, 2)
    print("E2E_DEMO_PASS:", val)
