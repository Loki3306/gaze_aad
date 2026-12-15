"""Minimal E2E browser-to-Kaggle workflow verification script."""

from __future__ import annotations


def compute_demo_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator)


if __name__ == "__main__":
    # Intentional bug for E2E error-detection & fix demo: denominator=0
    val = compute_demo_ratio(10, 0)
    print("E2E_DEMO_PASS:", val)
