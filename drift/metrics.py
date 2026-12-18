"""Drift statistics. PSI rule of thumb (credit-risk convention): < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 major shift."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EPS = 1e-4
WARN, ALERT = 0.10, 0.25


def psi_from_fractions(expected: np.ndarray, actual: np.ndarray) -> float:
    e, a = np.clip(expected, EPS, None), np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def numeric_bins(reference: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Bin edges are the reference's quantiles, fixed once at training time and reused for every later batch."""
    ref = reference[~np.isnan(reference)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def psi_numeric(reference: np.ndarray, current: np.ndarray, edges: np.ndarray | None = None) -> float:
    """PSI of a numeric feature. NaNs form their own bin, so a missing-value spike shows up as drift too."""
    edges = numeric_bins(reference) if edges is None else edges
    def frac(x):
        nan = np.isnan(x).mean() if len(x) else 0.0
        counts = np.histogram(x[~np.isnan(x)], bins=edges)[0]
        return np.r_[counts / max(len(x), 1), nan]
    return psi_from_fractions(frac(reference), frac(current))


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    """PSI of a categorical feature. Levels never seen in the reference are pooled into '__unseen__' so a brand-new category is counted."""
    levels = list(pd.Series(reference).dropna().unique())
    def frac(s):
        s = pd.Series(s)
        vc = s.where(s.isin(levels), "__unseen__").fillna("__missing__").value_counts(normalize=True)
        return np.array([vc.get(l, 0.0) for l in levels + ["__unseen__", "__missing__"]])
    return psi_from_fractions(frac(reference), frac(current))


def ks_pvalue(reference: np.ndarray, current: np.ndarray) -> float:
    r, c = reference[~np.isnan(reference)], current[~np.isnan(current)]
    return float(stats.ks_2samp(r, c).pvalue) if len(r) and len(c) else 1.0


def chi2_pvalue(reference: pd.Series, current: pd.Series) -> float:
    levels = list(pd.Series(reference).dropna().unique()) + ["__unseen__"]
    r = pd.Series(reference).where(pd.Series(reference).isin(levels), "__unseen__").value_counts().reindex(levels, fill_value=0)
    c = pd.Series(current).where(pd.Series(current).isin(levels), "__unseen__").value_counts().reindex(levels, fill_value=0)
    table = np.vstack([r.values, c.values])
    table = table[:, table.sum(axis=0) > 0]
    return float(stats.chi2_contingency(table)[1]) if table.shape[1] > 1 else 1.0


def severity(value: float) -> str:
    return "ALERT" if value >= ALERT else "warn" if value >= WARN else "ok"
