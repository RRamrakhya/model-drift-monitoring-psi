from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder

from .generate import CATEGORICAL, FEATURES, NUMERIC
from .metrics import ALERT, WARN, chi2_pvalue, ks_pvalue, numeric_bins, psi_categorical, psi_numeric, severity


def train_model(ref: pd.DataFrame, seed: int = 0) -> Pipeline:
    pre = ColumnTransformer([("num", "passthrough", NUMERIC),
                             ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL)])
    m = Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=seed))])
    return m.fit(ref[FEATURES], ref["default"])


@dataclass
class WeekReport:
    week: int
    psi: dict[str, float]
    missing_delta: dict[str, float]
    ks_p: dict[str, float]
    chi2_p: dict[str, float]
    score_psi: float
    labelled_auc: float | None = None            # AUC of the batch whose labels have just arrived (an older week)
    labelled_week: int | None = None
    alerts: list[str] = field(default_factory=list)
    retrain: bool = False


class Monitor:
    """Fit once on the reference data, then call ``check(batch)`` for every new batch of production traffic.

    ``reference`` must be HOLD-OUT data the model was not trained on. Scores and AUC on the training set are optimistic, so
    using them as the baseline makes every healthy production week look like a performance drop."""

    def __init__(self, model, reference: pd.DataFrame, label_delay_weeks: int = 2, auc_drop_trigger: float = 0.05, score_psi_streak: int = 2):
        self.model, self.ref = model, reference
        self.label_delay, self.auc_drop, self.streak_n = label_delay_weeks, auc_drop_trigger, score_psi_streak
        self.edges = {c: numeric_bins(reference[c].values) for c in NUMERIC}
        self.ref_scores = model.predict_proba(reference[FEATURES])[:, 1]
        self.score_edges = numeric_bins(self.ref_scores)
        self.ref_missing = reference[FEATURES].isna().mean()
        self.ref_auc = float(roc_auc_score(reference["default"], self.ref_scores))
        self.history: list[WeekReport] = []
        self._pending: dict[int, tuple[np.ndarray, np.ndarray]] = {}       # week -> (scores, labels) kept until labels "arrive"
        self._score_alert_streak = 0

    def check(self, batch: pd.DataFrame, week: int, labels_for_week: pd.DataFrame | None = None) -> WeekReport:
        """``batch`` is the new week's inputs (labels unknown yet). Labels of the week ``label_delay`` weeks ago are looked up in ``self._pending``."""
        scores = self.model.predict_proba(batch[FEATURES])[:, 1]
        psi = {c: psi_numeric(self.ref[c].values, batch[c].values, self.edges[c]) for c in NUMERIC}
        psi.update({c: psi_categorical(self.ref[c], batch[c]) for c in CATEGORICAL})
        rep = WeekReport(week=week, psi=psi,
                         missing_delta={c: float(batch[c].isna().mean() - self.ref_missing[c]) for c in FEATURES},
                         ks_p={c: ks_pvalue(self.ref[c].values, batch[c].values) for c in NUMERIC},
                         chi2_p={c: chi2_pvalue(self.ref[c], batch[c]) for c in CATEGORICAL},
                         score_psi=psi_numeric(self.ref_scores, scores, self.score_edges))
        self._pending[week] = (scores, batch["default"].values if "default" in batch else None)   # labels are stored but only USED after the delay
        due = week - self.label_delay
        if due in self._pending and self._pending[due][1] is not None and len(set(self._pending[due][1])) > 1:
            s, y = self._pending[due]
            rep.labelled_auc, rep.labelled_week = float(roc_auc_score(y, s)), due

        for c, v in psi.items():
            if v >= WARN:
                rep.alerts.append(f"{severity(v)}: PSI({c})={v:.2f}")
        for c, d in rep.missing_delta.items():
            if d > 0.05:
                rep.alerts.append(f"ALERT: {c} missing rate +{d:.0%}")
        if rep.score_psi >= WARN:
            rep.alerts.append(f"{severity(rep.score_psi)}: prediction-score PSI={rep.score_psi:.2f}")
        if rep.labelled_auc is not None and self.ref_auc - rep.labelled_auc > self.auc_drop:
            rep.alerts.append(f"ALERT: AUC of week {rep.labelled_week} is {rep.labelled_auc:.3f}, {self.ref_auc - rep.labelled_auc:.3f} below reference {self.ref_auc:.3f}")
        self._score_alert_streak = self._score_alert_streak + 1 if rep.score_psi >= ALERT else 0
        rep.retrain = any("AUC of week" in a for a in rep.alerts) or self._score_alert_streak >= self.streak_n
        self.history.append(rep)
        return rep
