import os
import numpy as np
import pandas as pd

from build_features import DATA_PATH, FEATURE_COLS, RESULTS_DIR, gini_coefficient


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)
    df["created_dt"] = pd.to_datetime(df["created_at"])

    print("=== 1. OVERALL SHAPE & INTEGRITY ===")
    print(f"Total rows: {len(df):,} | Total columns: {df.shape[1]}")
    print(f"Missing values in feature columns: {df[FEATURE_COLS].isna().sum().sum()}")
    print(f"Unique PRs: {df[['repo', 'pr_number']].drop_duplicates().shape[0]:,}")
    print(f"Unique candidates: {df['candidate'].nunique():,}\n")

    print("=== 2. SPLIT BREAKDOWN, DATE RANGES & CLASS IMBALANCE BY REPO ===")
    split_rows = []
    for (repo, split), g in df.groupby(["repo", "split"], sort=False):
        cands_per_pr = g.groupby("pr_number").size()
        split_rows.append({
            "repo": repo,
            "split": split,
            "start_date": g["created_at"].min()[:10],
            "end_date": g["created_at"].max()[:10],
            "unique_prs": g["pr_number"].nunique(),
            "total_pairs": len(g),
            "avg_cands_per_pr": round(cands_per_pr.mean(), 1),
            "max_cands_per_pr": int(cands_per_pr.max()),
            "pos_rate_pct": round(g["label"].mean() * 100.0, 2),
        })
    split_df = pd.DataFrame(split_rows)
    print(split_df.to_string(index=False))
    split_df.to_csv(os.path.join(RESULTS_DIR, "dataset_eda_summary.csv"), index=False)
    print()

    print("=== 3. TEST SET CONCURRENT PR BATCH DENSITY ===")
    test_prs = df[df["split"] == "test"][["repo", "pr_number", "created_dt", "is_cross_language"]].drop_duplicates()
    test_prs["batch_day"] = test_prs["created_dt"].dt.floor("D")
    batch_rows = []
    for repo, g in test_prs.groupby("repo"):
        daily_counts = g.groupby("batch_day").size()
        batch_rows.append({
            "repo": repo,
            "test_days": len(daily_counts),
            "mean_prs_per_day": round(daily_counts.mean(), 2),
            "median_prs_per_day": round(daily_counts.median(), 1),
            "p90_prs_per_day": round(np.percentile(daily_counts, 90), 1),
            "max_prs_per_day": int(daily_counts.max()),
            "single_pr_days_pct": round((daily_counts == 1).mean() * 100.0, 1),
            "cross_lang_pr_pct": round(g["is_cross_language"].mean() * 100.0, 1),
        })
    print(pd.DataFrame(batch_rows).to_string(index=False))
    print()

    print("=== 4. ACTUAL TURNAROUND TIME DISTRIBUTION (HOURS, POSITIVE REVIEWS) ===")
    pos_df = df[df["label"] == 1].dropna(subset=["turnaround_hours"])
    ta_rows = []
    for repo, g in pos_df.groupby("repo"):
        vals = g["turnaround_hours"].values
        ta_rows.append({
            "repo": repo,
            "pos_reviews": len(vals),
            "median_hrs": round(np.median(vals), 2),
            "mean_hrs": round(np.mean(vals), 2),
            "p90_hrs": round(np.percentile(vals, 90), 2),
            "max_hrs": round(np.max(vals), 1),
            "over_14d_pct": round((vals > 336).mean() * 100.0, 2),
        })
    print(pd.DataFrame(ta_rows).to_string(index=False))
    print()

    print("=== 5. HISTORICAL REVIEWER WORKLOAD INEQUALITY (GROUND TRUTH GINI) ===")
    gini_rows = []
    for repo, g in pos_df.groupby("repo"):
        counts = g.groupby("candidate").size().values
        top3_share = np.sort(counts)[-3:].sum() / counts.sum() * 100.0
        gini_rows.append({
            "repo": repo,
            "active_reviewers": len(counts),
            "historical_gini": round(gini_coefficient(counts), 4),
            "top3_reviewers_share_pct": round(top3_share, 1),
        })
    print(pd.DataFrame(gini_rows).to_string(index=False))
    print()

    print("=== 6. FEATURE SUMMARY & CORRELATION WITH REVIEWER SELECTION ===")
    test_df = df[df["split"] == "test"]
    y_all = df["label"].values
    y_test = test_df["label"].values
    feat_rows = []
    for col in FEATURE_COLS:
        vals = df[col].values
        t_vals = test_df[col].values
        corr_all = np.corrcoef(vals, y_all)[0, 1] if np.std(vals) > 0 else 0.0
        corr_test = np.corrcoef(t_vals, y_test)[0, 1] if np.std(t_vals) > 0 else 0.0
        feat_rows.append({
            "feature": col,
            "zero_pct": round((vals == 0).mean() * 100.0, 1),
            "median": round(float(np.median(vals)), 4),
            "mean": round(float(np.mean(vals)), 4),
            "p95": round(float(np.percentile(vals, 95)), 4),
            "max": round(float(np.max(vals)), 2),
            "corr_pooled": round(float(corr_all), 4),
            "corr_test_only": round(float(corr_test), 4),
        })
    feat_df = pd.DataFrame(feat_rows).sort_values("corr_pooled", ascending=False)
    print(feat_df.to_string(index=False))


if __name__ == "__main__":
    main()