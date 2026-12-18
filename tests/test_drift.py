import numpy as np
import pandas as pd
import pytest

from drift.generate import make_reference, make_week
from drift.metrics import chi2_pvalue, ks_pvalue, numeric_bins, psi_categorical, psi_from_fractions, psi_numeric, severity
from drift.monitor import Monitor, train_model


@pytest.fixture(scope="module")
def setup():
    return make_reference(5000, seed=1), train_model(make_reference(15_000, seed=0))


def test_psi_known_values():
    assert psi_from_fractions(np.array([.5, .5]), np.array([.5, .5])) == 0
    # hand calculation: (0.6-0.5)ln(0.6/0.5) + (0.4-0.5)ln(0.4/0.5) = 0.1*0.18232 + (-0.1)*(-0.22314)
    assert psi_from_fractions(np.array([.5, .5]), np.array([.6, .4])) == pytest.approx(0.04054651, abs=1e-6)
    assert psi_from_fractions(np.array([.5, .5]), np.array([0.0, 1.0])) > 1.0          # empty bin handled by smoothing, not inf/nan


def test_psi_numeric_identical_zero_and_grows_with_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 20_000)
    edges = numeric_bins(ref)
    vals = [psi_numeric(ref, rng.normal(s, 1, 20_000), edges) for s in (0, 0.2, 0.5, 1.0)]
    assert vals[0] < 0.01 and vals == sorted(vals) and vals[-1] > 0.25
    assert severity(0.05) == "ok" and severity(0.15) == "warn" and severity(0.3) == "ALERT"


def test_numeric_psi_sees_nulls():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=10_000)
    cur = ref.copy()
    cur[:3000] = np.nan
    assert psi_numeric(ref, cur) > 0.25


def test_categorical_psi_sees_unseen_level():
    ref = pd.Series(["a"] * 500 + ["b"] * 500)
    assert psi_categorical(ref, pd.Series(["a"] * 500 + ["b"] * 500)) == pytest.approx(0, abs=1e-9)
    assert psi_categorical(ref, pd.Series(["a"] * 460 + ["b"] * 460 + ["NEW"] * 80)) > 0.1
    assert chi2_pvalue(ref, pd.Series(["a"] * 460 + ["b"] * 460 + ["NEW"] * 80)) < 0.001


def test_ks_detects_shift_not_noise():
    rng = np.random.default_rng(2)
    a = rng.normal(size=5000)
    assert ks_pvalue(a, rng.normal(size=5000)) > 0.01 and ks_pvalue(a, rng.normal(0.3, 1, 5000)) < 1e-6


def test_stable_weeks_do_not_alarm(setup):
    ref, model = setup
    alarms = sum(bool(Monitor(model, ref).check(make_week(1, seed=900 + s), 1).alerts) for s in range(25))
    assert alarms <= 1


def test_each_injected_problem_is_caught_by_the_right_signal(setup):
    ref, model = setup
    mon = Monitor(model, ref)
    reps = {w: mon.check(make_week(w), w) for w in range(1, 13)}
    assert reps[5].psi["income"] > 0.1 and reps[5].ks_p["income"] < 1e-6                # covariate drift
    assert reps[6].psi["region"] > 0.1 and reps[6].chi2_p["region"] < 1e-6              # unseen category
    assert reps[10].missing_delta["tenure_years"] > 0.25 and any("tenure_years missing" in a for a in reps[10].alerts)   # null spike
    assert reps[11].psi["income"] > 0.25                                                # unit bug
    assert max(reps[8].psi.values()) < 0.1                                              # concept drift is INVISIBLE to input monitoring...
    assert reps[10].labelled_week == 8 and reps[10].labelled_auc < mon.ref_auc - 0.03   # ...but visible in labelled AUC, two weeks later
    assert reps[8].labelled_auc is not None and reps[8].labelled_week == 6


def test_labels_are_only_used_after_the_delay(setup):
    ref, model = setup
    mon = Monitor(model, ref, label_delay_weeks=2)
    r1, r2, r3 = (mon.check(make_week(w), w) for w in (1, 2, 3))
    assert r1.labelled_auc is None and r2.labelled_auc is None and r3.labelled_week == 1


def test_retrain_trigger_fires_on_auc_drop_and_not_on_stable(setup):
    ref, model = setup
    mon = Monitor(model, ref)
    flags = {w: mon.check(make_week(w), w).retrain for w in range(1, 13)}
    assert not any(flags[w] for w in (1, 2, 3, 4)) and any(flags[w] for w in (10, 11))
