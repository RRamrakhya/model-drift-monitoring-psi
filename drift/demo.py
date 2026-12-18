"""Run: python -m drift.demo      (writes reports/figures/drift_heatmap.png)"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .generate import FEATURES, SCHEDULE, make_reference, make_week
from .monitor import Monitor, train_model

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    train = make_reference(20_000, seed=0)
    ref = make_reference(6_000, seed=1)              # HOLD-OUT reference: data the model has never seen (training-set scores/AUC are inflated)
    model = train_model(train)
    mon = Monitor(model, ref)
    print(f"Model trained on {len(train):,} rows. Monitoring reference = separate hold-out of {len(ref):,} rows "
          f"(default rate {ref.default.mean():.1%}, hold-out AUC {mon.ref_auc:.3f})")
    print("Thresholds: PSI < 0.10 ok, 0.10-0.25 warn, >= 0.25 ALERT. Labels arrive 2 weeks late, so AUC lags. Weekly batch = 2,000 rows.\n")

    reports = []
    for w in range(1, 13):
        reports.append(mon.check(make_week(w), w))

    print("== 1. Week by week (PSI per feature; 'AUC' is for the batch whose labels just arrived)")
    hdr = f"  {'wk':>2} {'injected event':<26}" + "".join(f"{c[:8]:>9}" for c in FEATURES) + f"{'score':>8}{'AUC(wk)':>14}  retrain"
    print(hdr)
    for r in reports:
        cells = "".join(f"{r.psi[c]:>9.3f}" for c in FEATURES)
        auc = f"{r.labelled_auc:.3f} (w{r.labelled_week})" if r.labelled_auc is not None else "-"
        print(f"  {r.week:>2} {SCHEDULE[r.week]:<26}{cells}{r.score_psi:>8.3f}{auc:>14}  {'YES' if r.retrain else ''}")

    print("\n== 2. Alerts raised")
    for r in reports:
        if r.alerts:
            print(f"  week {r.week:>2} [{SCHEDULE[r.week]}]")
            for a in r.alerts:
                print(f"           {a}")
    quiet = [r.week for r in reports if not r.alerts]
    print(f"  weeks with no alert: {quiet}")

    print("\n== 3. What each statistic can and cannot see")
    r8 = reports[7]
    print(f"  concept drift (week 8): max feature PSI = {max(r8.psi.values()):.3f} -> inputs look normal. Only labelled AUC moves:")
    print("     " + ", ".join(f"AUC of week {r.labelled_week} = {r.labelled_auc:.3f}" for r in reports if r.labelled_auc is not None and r.labelled_week in (6, 7, 8, 9, 10)))
    r4, r5 = reports[3], reports[4]
    print(f"  covariate drift (weeks 4-5): income PSI {r4.psi['income']:.3f} -> {r5.psi['income']:.3f}, KS p-values {r4.ks_p['income']:.1e} / {r5.ks_p['income']:.1e}")
    r6 = reports[5]
    print(f"  new category (week 6): region PSI {r6.psi['region']:.3f}, chi-square p={r6.chi2_p['region']:.1e}")
    r10 = reports[9]
    print(f"  null spike (week 10): tenure_years missing rate +{r10.missing_delta['tenure_years']:.0%}, PSI {r10.psi['tenure_years']:.3f}")

    print("\n== 4. Noise floor: how often does a perfectly stable week trigger a false alarm?")
    false = 0
    n_trials = 60
    for s in range(n_trials):
        rep = Monitor(model, ref).check(make_week(1, seed=5000 + s), 1)
        false += bool(rep.alerts)
    print(f"  {false}/{n_trials} simulated stable weeks raised any alert; max feature PSI on stable weeks is typically ~0.01")
    null = [max(Monitor(model, ref).check(make_week(1, seed=7000 + s), 1).psi.values()) for s in range(30)]
    print(f"  stable-week max PSI over 30 trials: mean {np.mean(null):.4f}, worst {np.max(null):.4f} (0.10 warn threshold is {0.10 / max(np.max(null), 1e-9):.0f}x the worst)")

    plot(reports)
    print("\nSaved reports/figures/drift_heatmap.png")


def plot(reports) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    cols = FEATURES + ["score"]
    data = np.array([[r.psi[c] for c in FEATURES] + [r.score_psi] for r in reports]).T
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), gridspec_kw={"height_ratios": [3, 1.4]}, sharex=True)
    im = ax.imshow(np.clip(data, 0, 0.6), aspect="auto", cmap=LinearSegmentedColormap.from_list("d", ["#f4f1ea", "#e0a458", "#c8553d"]), vmin=0, vmax=0.6)
    ax.set_yticks(range(len(cols)), cols)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=8, color="#222")
    ax.set_title("PSI by feature and week (0.10 warn, 0.25 alert)")
    fig.colorbar(im, ax=ax, pad=0.01)
    wk = [r.week for r in reports if r.labelled_auc is not None]
    auc = [r.labelled_auc for r in reports if r.labelled_auc is not None]
    ax2.plot([w + 2 for w in wk], auc, marker="o", color="#2a6f97")
    ax2.set_ylabel("AUC (labels\narrive 2 weeks late)")
    ax2.set_xticks(range(len(reports)), [f"{r.week}\n{SCHEDULE[r.week].split(' ')[0]}" for r in reports], fontsize=8)
    ax2.set_xlim(-0.5, len(reports) - 0.5)
    ax2.set_xlabel("week of monitoring (label under the number = injected event)")
    fig.tight_layout()
    fig.savefig(fig_dir / "drift_heatmap.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
