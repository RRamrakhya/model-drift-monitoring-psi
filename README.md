# Model Drift Monitoring: PSI, KS, Chi-Square and Delayed-Label Performance

Detect when a deployed model's inputs, scores or accuracy have changed, tell *which kind* of change it is, and decide when to retrain, demonstrated on twelve simulated weeks with problems injected on a known schedule.

[![CI](https://github.com/RRamrakhya/model-drift-monitoring-psi/actions/workflows/ci.yml/badge.svg)](https://github.com/RRamrakhya/model-drift-monitoring-psi/actions/workflows/ci.yml)

**Author:** Kareena Ramrakhya · [github.com/RRamrakhya](https://github.com/RRamrakhya)

## The production problem

A model that was accurate at launch degrades silently. Nothing throws an exception; the predictions are just slowly or suddenly wrong. Causes differ, and so do the signals that reveal them:

| Problem | Example | Which signal sees it |
|---|---|---|
| **Covariate (data) drift** | customers' incomes rise | feature PSI, KS test |
| **New category** | a region code the model never saw | categorical PSI (with an "unseen" bucket), chi-square |
| **Pipeline bug: nulls** | an upstream change nulls a field for 30% of rows | missing-rate delta |
| **Pipeline bug: units** | income suddenly reported in thousands | feature PSI (very large) |
| **Concept drift** | the relationship between debt ratio and default weakens, inputs look *identical* | **only** performance on labelled data |

The last row is the important one: **monitoring inputs alone cannot detect concept drift.** Labels usually arrive late (a loan defaults months later), so accuracy lags and must be monitored alongside the faster input signals.

## What is implemented

* **PSI** (Population Stability Index) for numeric features (bin edges fixed from the reference's deciles; NaN gets its own bin) and categorical features (unseen levels pooled into one bucket). Conventional reading: below 0.10 stable, 0.10 to 0.25 moderate, above 0.25 major.
* **KS test** (numeric) and **chi-square test** (categorical) for statistical significance.
* **Missing-rate drift**, **prediction-score PSI** (the model's own output distribution), and **delayed-label AUC** (labels arrive two weeks late; the monitor scores the batch whose labels just arrived).
* **Alert levels and a retrain trigger**: PSI warn/alert thresholds, a null-rate alert, an AUC drop of more than 0.05 below the *hold-out* baseline, or score PSI above 0.25 twice in a row.
* A **noise-floor experiment** that measures false alarms on perfectly stable weeks.

```
reference (hold-out) ──▶ fixed bin edges, baseline score distribution, baseline AUC
weekly batch ──▶ PSI / KS / chi² / missing rate / score PSI ──▶ alerts ──┐
labels (2 weeks late) ──▶ AUC of the older batch ───────────────────────┴──▶ retrain trigger
```

## Architecture

```mermaid
flowchart LR
  REF["Reference data<br/>training period"] --> BINS["bin edges and category lists<br/>fixed from reference"]
  WEEK["Weekly production data"] --> MON["Monitor"]
  BINS --> MON
  MON --> M1["PSI per feature"]
  MON --> M2["KS test (numeric)<br/>chi-square (categorical)"]
  MON --> M3["Delayed-label performance<br/>AUC when labels arrive"]
  M1 --> SEV{"severity<br/>ok / warn / ALERT"}
  M2 --> SEV
  M3 --> SEV
  SEV --> REP["WeekReport + figures"]
```

The diagram above is Mermaid, which GitHub renders directly. The same diagram is exported as an image at `docs/architecture.png` (source: `docs/architecture.mmd`).

![Architecture diagram](docs/architecture.png)

### How this maps to Azure, Snowflake, Databricks and SQL Server

| Piece in this repo | Azure / Databricks equivalent |
|---|---|
| Reference and weekly datasets | Delta tables: a frozen training snapshot and the scoring-output table |
| `Monitor` run per week | A weekly Databricks Workflow task (or ADF trigger calling a notebook) |
| `WeekReport` results | A Delta table of metrics per feature per week |
| Alerting on `ALERT` severity | ADF / Workflows failure notification, or an Azure Monitor alert |
| Trend view | A Power BI report over the metrics table: PSI by feature over time with the warn and alert thresholds drawn as lines |

Reference mapping only; nothing here calls those services.

## Data

Fully **synthetic**: a credit-style dataset (income, age, debt ratio, tenure, region, device, default flag) with a known generating process. A gradient-boosting model is trained on 20,000 rows; a **separate 6,000-row hold-out** is the monitoring reference; then twelve weekly batches of 2,000 rows are generated with this schedule:

| Weeks | Injected event |
|---|---|
| 1 to 3, 7, 12 | stable |
| 4, 5 | income shifts up 15%, then 30% (covariate drift) |
| 6 | new region `R9` appears in 8% of rows |
| 8, 9 | concept drift: debt ratio's effect on default is halved, then cut to about a sixth (input distributions unchanged) |
| 10 | `tenure_years` null for 30% of rows |
| 11 | income in thousands instead of units for 40% of rows |

## Real output

Unedited output of `python -m drift.demo` (also in `docs/demo_output.txt`):

```text
Model trained on 20,000 rows. Monitoring reference = separate hold-out of 6,000 rows (default rate 11.5%, hold-out AUC 0.794)
Thresholds: PSI < 0.10 ok, 0.10-0.25 warn, >= 0.25 ALERT. Labels arrive 2 weeks late, so AUC lags. Weekly batch = 2,000 rows.

== 1. Week by week (PSI per feature; 'AUC' is for the batch whose labels just arrived)
  wk injected event               income      age debt_rat tenure_y   region   device   score       AUC(wk)  retrain
   1 stable                        0.011    0.002    0.010    0.008    0.005    0.002   0.008             -  
   2 stable                        0.003    0.003    0.007    0.004    0.007    0.001   0.005             -  
   3 stable                        0.009    0.011    0.007    0.003    0.001    0.000   0.005    0.782 (w1)  
   4 income +15%                   0.075    0.003    0.003    0.006    0.012    0.001   0.031    0.786 (w2)  
   5 income +30%                   0.304    0.005    0.004    0.004    0.004    0.000   0.079    0.780 (w3)  
   6 new region R9                 0.004    0.006    0.003    0.009    0.601    0.002   0.009    0.807 (w4)  
   7 stable                        0.004    0.005    0.010    0.008    0.002    0.001   0.007    0.817 (w5)  
   8 concept drift                 0.007    0.006    0.004    0.006    0.005    0.001   0.005    0.778 (w6)  
   9 concept drift (stronger)      0.012    0.004    0.008    0.004    0.006    0.003   0.005    0.782 (w7)  
  10 tenure null spike             0.003    0.005    0.008    2.514    0.002    0.000   0.013    0.671 (w8)  YES
  11 income unit bug               0.712    0.005    0.007    0.004    0.009    0.000   0.159    0.664 (w9)  YES
  12 stable                        0.011    0.006    0.006    0.007    0.002    0.002   0.010   0.788 (w10)  

== 2. Alerts raised
  week  5 [income +30%]
           ALERT: PSI(income)=0.30
  week  6 [new region R9]
           ALERT: PSI(region)=0.60
  week 10 [tenure null spike]
           ALERT: PSI(tenure_years)=2.51
           ALERT: tenure_years missing rate +30%
           ALERT: AUC of week 8 is 0.671, 0.123 below reference 0.794
  week 11 [income unit bug]
           ALERT: PSI(income)=0.71
           warn: prediction-score PSI=0.16
           ALERT: AUC of week 9 is 0.664, 0.129 below reference 0.794
  weeks with no alert: [1, 2, 3, 4, 7, 8, 9, 12]

== 3. What each statistic can and cannot see
  concept drift (week 8): max feature PSI = 0.007 -> inputs look normal. Only labelled AUC moves:
     AUC of week 6 = 0.778, AUC of week 7 = 0.782, AUC of week 8 = 0.671, AUC of week 9 = 0.664, AUC of week 10 = 0.788
  covariate drift (weeks 4-5): income PSI 0.075 -> 0.304, KS p-values 8.8e-19 / 2.4e-70
  new category (week 6): region PSI 0.601, chi-square p=1.2e-111
  null spike (week 10): tenure_years missing rate +30%, PSI 2.514

== 4. Noise floor: how often does a perfectly stable week trigger a false alarm?
  0/60 simulated stable weeks raised any alert; max feature PSI on stable weeks is typically ~0.01
  stable-week max PSI over 30 trials: mean 0.0097, worst 0.0184 (0.10 warn threshold is 5x the worst)

Saved reports/figures/drift_heatmap.png
```

![PSI heatmap and AUC over time](reports/figures/drift_heatmap.png)

### Reading the output

* **Covariate drift**: income PSI goes 0.075 (week 4, below the warn line) to 0.30 (week 5, ALERT). The KS p-values are astronomically small in both weeks: with 2,000 rows, significance tests flag even small shifts, which is why **PSI thresholds, not p-values, drive alerts**.
* **New category**: the region PSI jumps to 0.60 and chi-square agrees.
* **Pipeline bugs** (weeks 10 and 11) are loud: PSI of 2.5 on `tenure_years` (plus a +30% missing-rate alert) and 0.71 on income.
* **Concept drift (weeks 8 and 9)**: every feature PSI stays at about 0.01 or below. **No input alarm fires.** The damage is visible only in the labelled AUC, which falls from 0.78 to **0.67 and 0.66**, and only two weeks later, when the labels arrive. That is exactly what the "AUC (wk)" column shows (label in brackets is the week being scored).
* **Noise floor**: 0 of 60 stable weeks raised any alert; the worst max-PSI on a stable week was about 0.018, five times below the 0.10 warn line.
* **Baseline matters**: the baseline AUC is computed on a **hold-out**, not on the training data. Training-set AUC is optimistic; using it makes every healthy production week look like degradation (see the docstring of `Monitor` in `drift/monitor.py`).

## Design decisions and trade-offs

* **Fix bin edges at training time** from the reference, and reuse them. Recomputing edges per batch hides the drift you are looking for.
* **PSI for alerting, KS/chi-square for corroboration.** They answer different questions (how much vs. whether).
* **Monitor the score distribution too.** It compresses many feature changes into one number and works for models with hundreds of features.
* **Alert fatigue is a failure mode.** The noise-floor experiment is how you choose thresholds with evidence rather than convention.
* **Retrain on performance, not on every shift.** A drifted input that the model handles well should not trigger a retrain; a stable input with a collapsing AUC must.

## Limitations

* PSI depends on bin count and sample size (smaller batches are noisier); the thresholds here are conventions from credit scoring, not laws of nature.
* Univariate checks miss changes in feature *correlations*. Multivariate approaches (a classifier distinguishing reference from current data, or monitoring embeddings) catch those.
* When labels never arrive (or arrive months later), proxy metrics and score drift are all you have.

## Tests

`python -m pytest -q` runs 9 tests: PSI against a hand-calculated value (0.0405), growth with shift size, NaN and unseen-category handling, KS power, **no false alarms on stable weeks**, each injected problem caught by the right signal, **concept drift invisible to input checks but visible in delayed AUC**, labels used only after the delay, and the retrain trigger.

## Further reading (search by title)

* "Population Stability Index" in credit-risk model monitoring guides.
* Rabanser et al., "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift" (NeurIPS 2019).

## Run it yourself

Requires Python 3.12 or newer (CI uses 3.12). Everything runs locally and offline; no accounts, keys or downloads are needed.

```bash
git clone https://github.com/RRamrakhya/model-drift-monitoring-psi.git
cd model-drift-monitoring-psi
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                # 9 tests
python -m drift.demo
```

## Project layout

```text
model-drift-monitoring-psi/
├── .github/
│   └── workflows/
│       └── ci.yml
├── docs/
│   ├── architecture.mmd
│   ├── architecture.png
│   └── demo_output.txt
├── drift/
│   ├── __init__.py
│   ├── demo.py
│   ├── generate.py
│   ├── metrics.py
│   └── monitor.py
├── reports/
│   └── figures/
│       └── drift_heatmap.png
├── tests/
│   └── test_drift.py
├── .gitignore
├── README.md
└── requirements.txt
```

A GitHub Actions workflow (`.github/workflows/ci.yml`) installs the pinned requirements, runs the tests and the demo on every push.

