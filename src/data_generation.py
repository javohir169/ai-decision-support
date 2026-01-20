#!/usr/bin/env python3
"""
Generate a synthetic dataset for a generic resource-allocation risk scoring problem.

Output: data/synthetic_data.csv
Each row represents an "option" to fund/approve/execute.
Target:
    risk_label: 1 = high risk, 0 = low risk
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from pathlib import Path
print("__file__ =", Path(__file__).resolve())

@dataclass
class GenConfig:
    n: int = 5000
    seed: int = 42

    out_path: Path | None = None

    def __post_init__(self):
        if self.out_path is None:
            project_root = Path(__file__).resolve().parents[1]  # ai_decision_support
            self.out_path = project_root / "data" / "synthetic_data.csv"
        else:
            self.out_path = Path(self.out_path).resolve()



def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_dataframe(cfg: GenConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)

    # Core numeric features (scaled to plausible ranges)
    cost = rng.lognormal(mean=10.2, sigma=0.35, size=cfg.n)          # ~ 15k to 80k-ish
    duration_days = rng.integers(7, 365, size=cfg.n)                  # 1 week to 1 year
    resource_usage = rng.uniform(0.05, 1.0, size=cfg.n)               # fraction of capacity
    uncertainty = rng.beta(a=2.0, b=2.5, size=cfg.n)                  # 0..1
    past_success_rate = rng.beta(a=6.0, b=2.0, size=cfg.n)            # skewed higher
    expected_return = rng.normal(loc=0.12, scale=0.08, size=cfg.n)    # could be negative
    expected_return = np.clip(expected_return, -0.20, 0.50)

    # Extra features to help models learn interactions
    complexity = rng.integers(1, 11, size=cfg.n)                      # 1..10
    stakeholder_count = rng.integers(1, 51, size=cfg.n)               # 1..50
    vendor_reliability = rng.beta(a=5.0, b=2.0, size=cfg.n)           # 0..1

    # Normalize some for the risk function
    cost_norm = (np.log(cost) - np.log(cost).mean()) / (np.log(cost).std() + 1e-9)
    dur_norm = (duration_days - duration_days.mean()) / (duration_days.std() + 1e-9)
    stake_norm = (stakeholder_count - stakeholder_count.mean()) / (stakeholder_count.std() + 1e-9)
    comp_norm = (complexity - complexity.mean()) / (complexity.std() + 1e-9)

    # Risk score function (hidden "ground truth" + noise)
    # Positive weights increase risk, negative weights decrease risk.
    linear = (
        0.90 * uncertainty
        + 0.65 * resource_usage
        + 0.40 * cost_norm
        + 0.35 * dur_norm
        + 0.30 * comp_norm
        + 0.22 * stake_norm
        - 1.00 * past_success_rate
        - 0.75 * vendor_reliability
        - 0.80 * expected_return
    )

    # Add interaction terms (to reward tree models)
    interaction = (
        0.55 * uncertainty * resource_usage
        + 0.25 * uncertainty * (1.0 - vendor_reliability)
        + 0.20 * (complexity / 10.0) * (stakeholder_count / 50.0)
        - 0.30 * past_success_rate * vendor_reliability
    )

    noise = rng.normal(0.0, 0.35, size=cfg.n)

    risk_probability = _sigmoid(linear + interaction + noise)

    # Threshold chosen to get a reasonable class balance (tweakable)
    risk_label = (risk_probability >= 0.5).astype(int)

    df = pd.DataFrame(
        {
            "cost": cost.round(2),
            "duration_days": duration_days,
            "resource_usage": resource_usage.round(4),
            "uncertainty": uncertainty.round(4),
            "past_success_rate": past_success_rate.round(4),
            "expected_return": expected_return.round(4),
            "complexity": complexity,
            "stakeholder_count": stakeholder_count,
            "vendor_reliability": vendor_reliability.round(4),
            "risk_probability_true": risk_probability.round(6),  # keep for debugging; can remove later
            "risk_label": risk_label,
        }
    )

    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5000, help="Number of rows")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", type=str, default=None, help="Output CSV path")
    args = parser.parse_args()

    cfg = GenConfig(n=args.n, seed=args.seed, out_path=args.out)
    df = generate_dataframe(cfg)

    out_path = Path(cfg.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    pos_rate = df["risk_label"].mean()
    print(f"✅ Wrote {len(df):,} rows to {out_path}")
    print(f"Class balance: high-risk = {pos_rate:.3f}, low-risk = {1-pos_rate:.3f}")
    print("Columns:", ", ".join(df.columns))


if __name__ == "__main__":
    main()
