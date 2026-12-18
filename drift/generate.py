"""A synthetic credit-style dataset, a model trained on it, and twelve weekly batches with drift injected on a known schedule.

Week  1-3  stable
Week  4-5  covariate drift: income distribution moves up (+15%, then +30%)  -> inputs change, model still works fine
Week  6    new category: a region code the model never saw ('R9') appears (8% of rows)
Week  7    stable again
Week  8-9  concept drift: the debt_ratio -> default relationship weakens, inputs look IDENTICAL -> only performance drops
Week 10    pipeline bug: tenure_years is null for 30% of rows
Week 11    pipeline bug: income reported in thousands instead of units (unit change) for 40% of rows
Week 12    stable
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REGIONS = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8"]
DEVICES = ["mobile", "desktop", "branch"]
NUMERIC = ["income", "age", "debt_ratio", "tenure_years"]
CATEGORICAL = ["region", "device"]
FEATURES = NUMERIC + CATEGORICAL

SCHEDULE = {1: "stable", 2: "stable", 3: "stable", 4: "income +15%", 5: "income +30%", 6: "new region R9", 7: "stable",
            8: "concept drift", 9: "concept drift (stronger)", 10: "tenure null spike", 11: "income unit bug", 12: "stable"}


def _draw(rng: np.random.Generator, n: int, income_shift: float = 0.0, new_region: float = 0.0, debt_effect: float = 6.0) -> pd.DataFrame:
    income = rng.lognormal(10.8 + income_shift, 0.5, n)
    age = rng.normal(42, 12, n).clip(18, 85)
    debt = rng.beta(2.2, 5, n)
    tenure = rng.gamma(2.0, 3.0, n).clip(0, 40)
    region = rng.choice(REGIONS, n, p=[.22, .2, .16, .13, .1, .08, .07, .04])
    device = rng.choice(DEVICES, n, p=[.55, .35, .10])
    if new_region:
        region = np.where(rng.random(n) < new_region, "R9", region)
    z = -2.7 + debt_effect * (debt - 0.31) - 1.2 * (np.log(income) - 10.8) - 0.03 * (age - 42) - 0.08 * (tenure - 6) + 0.25 * (region == "R1") + 0.2 * (device == "mobile")
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return pd.DataFrame({"income": income, "age": age, "debt_ratio": debt, "tenure_years": tenure, "region": region, "device": device, "default": y})


def make_reference(n: int = 20_000, seed: int = 0) -> pd.DataFrame:
    return _draw(np.random.default_rng(seed), n)


def make_week(week: int, n: int = 2_000, seed: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(seed + week)
    kw: dict = {}
    if week == 4: kw["income_shift"] = np.log(1.15)
    if week == 5: kw["income_shift"] = np.log(1.30)
    if week == 6: kw["new_region"] = 0.08
    if week == 8: kw["debt_effect"] = 3.0
    if week == 9: kw["debt_effect"] = 1.0
    df = _draw(rng, n, **kw)
    if week == 10:
        df.loc[rng.random(n) < 0.30, "tenure_years"] = np.nan
    if week == 11:
        m = rng.random(n) < 0.40
        df.loc[m, "income"] = df.loc[m, "income"] / 1000
    df["week"] = week
    return df
