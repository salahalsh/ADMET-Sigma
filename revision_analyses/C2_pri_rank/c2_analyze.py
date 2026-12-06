"""C2 step 2: does PRI rank predictions by how likely they are to be right?

Input: c2_predictions.csv (one row per labelled (compound, Tox21 task) in the
held-out scaffold test set, scored by the production pipeline).

A prediction is CORRECT when the model's call at the task's own threshold
equals the experimental label. Every reliability signal is scored by how well
it separates correct from incorrect calls (AUROC, 0.5 = no information):

  pri            per-endpoint PRI (production)
  ad             applicability-domain component (compound level)
  ensemble       1 - 2*sigma, RF/GB disagreement
  conformal      1 if the split-conformal set is a single class, else 0
  confidence     |logit(p) - logit(threshold)|: the model's OWN margin.
                 This is the honest baseline: a reliability score is only
                 useful beyond the probability if it beats this.

Reported pooled AND within task (mean of per-task AUROCs), because the
performance component is constant within a task and would otherwise score
"task difficulty" rather than per-prediction reliability. Confidence
intervals: bootstrap resampling COMPOUNDS (predictions of one compound are
not independent), 1000 replicates.

Also: model AUROC and balanced accuracy within PRI tertiles, risk-coverage
(keep the top x% by PRI), per-endpoint PRI category distribution, and the
compound-level relation between overall PRI and the fraction of correct calls.

Outputs: c2_summary.json, c2_signal_auroc.csv, c2_pri_bins.csv,
         c2_risk_coverage.csv, c2_per_task.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent
df = pd.read_csv(HERE / "c2_predictions.csv")
df = df.dropna(subset=["prob", "pri_endpoint"]).copy()

eps = 1e-6


def logit(x):
    x = np.clip(x, eps, 1 - eps)
    return np.log(x / (1 - x))


df["confidence"] = np.abs(logit(df["prob"]) - logit(df["threshold"]))
df["ensemble"] = np.clip(1 - 2 * df["ensemble_std"].astype(float), 0, 1)
df["conformal"] = (df["conformal_set_size"] == 1).astype(float)
df["ad"] = df["ad_component"].astype(float)
df["pri"] = df["pri_endpoint"].astype(float)
SIGNALS = ["pri", "ad", "ensemble", "conformal", "confidence"]


def safe_auc(y, s):
    y = np.asarray(y)
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def within_task_auc(d, sig):
    vals = [safe_auc(g["correct"], g[sig]) for _, g in d.groupby("task")]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else np.nan


rng = np.random.default_rng(0)
compounds = df["compound_idx"].unique()
groups = {c: g.index.values for c, g in df.groupby("compound_idx")}


def boot(fn, n=1000):
    vals = []
    for _ in range(n):
        pick = rng.choice(compounds, size=len(compounds), replace=True)
        idx = np.concatenate([groups[c] for c in pick])
        vals.append(fn(df.loc[idx]))
    vals = np.array([v for v in vals if not np.isnan(v)])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


rows = []
for s in SIGNALS:
    pooled = safe_auc(df["correct"], df[s])
    within = within_task_auc(df, s)
    rows.append({
        "signal": s,
        "auroc_pooled": pooled, "auroc_pooled_95ci": boot(lambda d: safe_auc(d["correct"], d[s])),
        "auroc_within_task": within, "auroc_within_task_95ci": boot(lambda d: within_task_auc(d, s)),
    })
sig_df = pd.DataFrame(rows)
sig_df.to_csv(HERE / "c2_signal_auroc.csv", index=False)

# Does PRI add anything once the model's own margin is known? Partial check:
# AUROC of PRI for correctness within confidence quintiles (per task).
df["conf_q"] = df.groupby("task")["confidence"].transform(
    lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
pri_within_conf = []
for q, g in df.groupby("conf_q"):
    pri_within_conf.append({"confidence_quintile": int(q), "n": len(g),
                            "auroc_pri_for_correct_within_task": within_task_auc(g, "pri")})

# PRI tertiles (within task) -> model discrimination inside each bin
df["pri_bin"] = df.groupby("task")["pri"].transform(
    lambda x: pd.qcut(x.rank(method="first"), 3, labels=["low", "mid", "high"]))
bins = []
for b, g in df.groupby("pri_bin", observed=True):
    per_task_auc = [safe_auc(t["label"], t["prob"]) for _, t in g.groupby("task")]
    per_task_bacc = [balanced_accuracy_score(t["label"], t["call"]) for _, t in g.groupby("task")
                     if t["label"].nunique() == 2]
    bins.append({"pri_tertile_within_task": b, "n": len(g),
                 "mean_pri": g["pri"].mean(),
                 "accuracy": g["correct"].mean(),
                 "model_auroc_mean_over_tasks": float(np.nanmean(per_task_auc)),
                 "balanced_accuracy_mean_over_tasks": float(np.mean(per_task_bacc)) if per_task_bacc else None,
                 "n_positive": int(g["label"].sum())})
pd.DataFrame(bins).to_csv(HERE / "c2_pri_bins.csv", index=False)

# Risk-coverage: keep the highest-PRI fraction of each task's predictions
rc = []
for cov in [1.0, 0.9, 0.75, 0.5, 0.25]:
    for sig in ["pri", "confidence"]:
        kept = df[df.groupby("task")[sig].rank(ascending=False, pct=True) <= cov]
        per_task_bacc = [balanced_accuracy_score(t["label"], t["call"]) for _, t in kept.groupby("task")
                         if t["label"].nunique() == 2]
        rc.append({"coverage": cov, "ranked_by": sig, "n": len(kept),
                   "accuracy": kept["correct"].mean(),
                   "balanced_accuracy_mean_over_tasks": float(np.mean(per_task_bacc)) if per_task_bacc else None})
pd.DataFrame(rc).to_csv(HERE / "c2_risk_coverage.csv", index=False)

# Per task
pt = []
for t, g in df.groupby("task"):
    pt.append({"task": t, "n": len(g), "n_pos": int(g["label"].sum()),
               "model_auroc": safe_auc(g["label"], g["prob"]),
               "auroc_pri_for_correct": safe_auc(g["correct"], g["pri"]),
               "auroc_conf_for_correct": safe_auc(g["correct"], g["confidence"]),
               "pri_mean": g["pri"].mean(), "pri_sd": g["pri"].std()})
pd.DataFrame(pt).to_csv(HERE / "c2_per_task.csv", index=False)

# Compound level
comp = df.groupby("compound_idx").agg(pri_overall=("pri_overall", "first"),
                                      frac_correct=("correct", "mean"),
                                      brier=("prob", lambda p: np.nan))
comp["brier"] = df.assign(b=(df["prob"] - df["label"]) ** 2).groupby("compound_idx")["b"].mean()
rho_c, p_c = spearmanr(comp["pri_overall"], comp["frac_correct"])
rho_b, p_b = spearmanr(comp["pri_overall"], comp["brier"])

cats = df["pri_category_endpoint"].value_counts(normalize=True).to_dict()
summary = {
    "n_predictions": int(len(df)), "n_compounds": int(df["compound_idx"].nunique()),
    "n_tasks": int(df["task"].nunique()),
    "base_accuracy": float(df["correct"].mean()),
    "pri_endpoint_distribution": {"mean": float(df["pri"].mean()), "sd": float(df["pri"].std()),
                                  "min": float(df["pri"].min()), "max": float(df["pri"].max())},
    "pri_endpoint_category_fraction": cats,
    "signal_auroc_for_correctness": sig_df.to_dict(orient="records"),
    "pri_auroc_within_confidence_quintiles": pri_within_conf,
    "pri_tertiles": bins,
    "risk_coverage": rc,
    "compound_level": {"spearman_pri_vs_fraction_correct": [float(rho_c), float(p_c)],
                       "spearman_pri_vs_brier": [float(rho_b), float(p_b)], "n": int(len(comp))},
    "correlation_between_signals_spearman": df[SIGNALS].corr(method="spearman").round(3).to_dict(),
}
json.dump(summary, open(HERE / "c2_summary.json", "w"), indent=2, default=float)
print(sig_df.to_string(index=False))
print(pd.DataFrame(bins).to_string(index=False))
print(json.dumps({k: summary[k] for k in ["n_predictions", "n_compounds", "base_accuracy",
                                         "pri_endpoint_distribution", "pri_endpoint_category_fraction",
                                         "compound_level"]}, indent=1, default=float))
