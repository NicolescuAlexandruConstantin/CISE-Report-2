import os
import time
import warnings
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.optimize import minimize
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score

from build_features import DATA_PATH, ML_FEATURE_COLS, RESULTS_DIR, gini_coefficient

warnings.filterwarnings("ignore", category=UserWarning)

BATCH_SIZE = 10
TOP_K_CANDIDATES = 15
MAX_TURNAROUND_HRS = 336.0
NSGA_POP_SIZE = 60
NSGA_GENERATIONS = 60
RANDOM_SEED = 42


class ReviewerAssignmentProblem(Problem):

    def __init__(
        self,
        utility_matrix: np.ndarray,
        cand_dev_indices: np.ndarray,
        base_loads: np.ndarray,
    ):
        self.utility_matrix = utility_matrix
        self.cand_dev_indices = cand_dev_indices
        self.base_loads = base_loads
        n_prs, k_cands = utility_matrix.shape

        super().__init__(
            n_var=n_prs,
            n_obj=2,
            n_ieq_constr=0,
            xl=np.zeros(n_prs, dtype=int),
            xu=np.full(n_prs, k_cands - 1, dtype=int),
            vtype=int,
        )

    def _evaluate(self, x: np.ndarray, out: dict, *args, **kwargs) -> None:
        pop_size, n_prs = x.shape
        f1 = np.zeros(pop_size, dtype=float)
        f2 = np.zeros(pop_size, dtype=float)
        pr_indices = np.arange(n_prs)

        for idx in range(pop_size):
            choices = x[idx].astype(int)
            f1[idx] = -np.sum(self.utility_matrix[pr_indices, choices])

            updated_loads = self.base_loads.copy()
            np.add.at(updated_loads, self.cand_dev_indices[pr_indices, choices], 1.0)
            f2[idx] = np.std(updated_loads)

        out["F"] = np.column_stack([f1, f2])


def select_knee_point(F: np.ndarray) -> int:
    if len(F) == 1:
        return 0
    f_min, f_max = F.min(axis=0), F.max(axis=0)
    denom = np.where((f_max - f_min) == 0, 1.0, f_max - f_min)
    norm_F = (F - f_min) / denom
    return int(np.argmin(np.linalg.norm(norm_F, axis=1)))


def fit_surrogate_models(train_df: pd.DataFrame) -> tuple[lgb.LGBMClassifier, lgb.LGBMRegressor, float]:
    clf = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        class_weight="balanced",
        deterministic=True,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    clf.fit(train_df[ML_FEATURE_COLS], train_df["label"].values)

    pos_train = train_df[train_df["label"] == 1].dropna(subset=["turnaround_hours"])
    y_tr_hours = np.clip(pos_train["turnaround_hours"].values, 0.05, MAX_TURNAROUND_HRS)
    train_median_hours = float(np.median(y_tr_hours))

    reg = lgb.LGBMRegressor(
        objective="regression_l1",
        n_estimators=250,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        deterministic=True,
        random_state=RANDOM_SEED,
        verbose=-1,
    )
    reg.fit(pos_train[ML_FEATURE_COLS], np.log1p(y_tr_hours))
    return clf, reg, train_median_hours


def score_candidates(
    df: pd.DataFrame,
    clf: lgb.LGBMClassifier,
    reg: lgb.LGBMRegressor,
) -> pd.DataFrame:
    scored = df.copy()
    X = scored[ML_FEATURE_COLS]
    scored["pred_prob"] = clf.predict_proba(X)[:, 1]
    scored["pred_hours"] = np.expm1(np.clip(reg.predict(X), 0, np.log1p(MAX_TURNAROUND_HRS)))
    scored["utility"] = scored["pred_prob"] / (1.0 + 0.5 * np.log1p(scored["pred_hours"]))
    return scored


def evaluate_surrogate_metrics(eval_df: pd.DataFrame, train_median_hours: float, header: str) -> None:
    y_true = eval_df["label"].values
    roc = roc_auc_score(y_true, eval_df["pred_prob"])
    pr_auc = average_precision_score(y_true, eval_df["pred_prob"])

    pos_df = eval_df[eval_df["label"] == 1].dropna(subset=["turnaround_hours"])
    y_pos_capped = np.clip(pos_df["turnaround_hours"].values, 0.05, MAX_TURNAROUND_HRS)
    mae_hours = mean_absolute_error(y_pos_capped, pos_df["pred_hours"].values)
    naive_mae_hours = mean_absolute_error(y_pos_capped, np.full_like(y_pos_capped, train_median_hours))

    print(f"=== {header} ===")
    print(f"  Evaluation PRs:                  {eval_df['pr_number'].nunique():,}")
    print(f"  Candidate pairs scored:          {len(eval_df):,}")
    print(f"  Suitability ROC-AUC:             {roc:.4f}")
    print(f"  Suitability PR-AUC:              {pr_auc:.4f} (random baseline: {y_true.mean():.4f})")
    print(f"  Turnaround MAE (<=14d capped):   {mae_hours:.2f} hrs (naive train-median baseline: {naive_mae_hours:.2f} hrs)")


def _save_pareto_plot(
    pareto_F: np.ndarray,
    rand_F: np.ndarray,
    knee_idx: int,
    repo_name: str,
    n_prs: int,
) -> None:
    order = np.argsort(pareto_F[:, 0])
    pf_sorted = pareto_F[order]

    rng_plot = np.random.default_rng(RANDOM_SEED)
    plot_idx = rng_plot.choice(len(rand_F), size=min(300, len(rand_F)), replace=False)

    plt.figure(figsize=(7.5, 4.8))
    plt.scatter(
        rand_F[plot_idx, 1],
        -rand_F[plot_idx, 0],
        alpha=0.28,
        label=f"Random Search ({len(rand_F):,} evals, 300 shown)",
        color="gray",
    )
    plt.plot(pf_sorted[:, 1], -pf_sorted[:, 0], "-o", color="#1f77b4", label="NSGA-II Pareto Front (3,600 evals)")
    plt.scatter(
        pareto_F[knee_idx, 1],
        -pareto_F[knee_idx, 0],
        color="#d62728",
        s=120,
        zorder=5,
        label="Selected Knee-Point Schedule",
    )
    plt.xlabel("Team Workload Std. Dev. (Lower = Fairer Distribution)")
    plt.ylabel("Batch Expertise-Speed Utility (Higher = Better Match)")
    plt.title(f"Pareto Trade-Off on {repo_name} (Batch of {n_prs} Consecutive PRs)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "pareto_tradeoff.png"), dpi=220)
    plt.close()


def evaluate_repository_replay(
    repo_df: pd.DataFrame,
    repo_name: str,
    save_plot: bool = False,
    collect_case_studies: bool = False,
    max_case_studies: int = 12,
) -> tuple[list[dict], list[dict]]:
    repo_df = repo_df.copy()
    repo_df["created_dt"] = pd.to_datetime(repo_df["created_at"])
    repo_df["closed_dt"] = pd.to_datetime(repo_df["closed_at"])

    meta_cols = ["pr_number", "created_dt", "closed_dt", "is_cross_language", "changed_files"]
    if "title" in repo_df.columns:
        meta_cols.append("title")

    pr_meta = (
        repo_df[meta_cols]
        .drop_duplicates(subset=["pr_number"])
        .sort_values("created_dt")
        .reset_index(drop=True)
    )
    pr_meta["batch_id"] = pr_meta.index // BATCH_SIZE
    repo_df = repo_df.merge(pr_meta[["pr_number", "batch_id"]], on="pr_number", how="left")

    all_devs = sorted(repo_df["candidate"].unique())
    dev_to_idx = {d: i for i, d in enumerate(all_devs)}
    num_devs = len(all_devs)

    strategies = [
        "Actual History",
        "Least-Loaded (Top-K)",
        "Greedy ML",
        "ML + NSGA-II",
    ]
    open_queues = {s: {d: [] for d in all_devs} for s in strategies}
    stats = {
        s: {"hits": 0, "total_prs": 0, "utilities": [], "pred_hours": [], "batch_ginis": [], "max_loads": []}
        for s in strategies
    }
    hv_nsga_list, hv_rand_list, solve_times_ms = [], [], []
    case_studies: list[dict] = []
    sample_pareto_saved = False
    eval_budget = NSGA_POP_SIZE * NSGA_GENERATIONS

    for batch_id in sorted(pr_meta["batch_id"].unique()):
        batch_df = repo_df[repo_df["batch_id"] == batch_id]
        batch_prs_meta = pr_meta[pr_meta["batch_id"] == batch_id]
        dispatch_time = batch_prs_meta["created_dt"].iloc[-1]

        current_loads = {}
        for s in strategies:
            loads_vec = np.zeros(num_devs, dtype=float)
            for d_idx, dev in enumerate(all_devs):
                open_queues[s][dev] = [dt for dt in open_queues[s][dev] if dt > dispatch_time]
                loads_vec[d_idx] = len(open_queues[s][dev])
            current_loads[s] = loads_vec

        pr_groups = [
            (row, batch_df[batch_df["pr_number"] == row.pr_number])
            for row in batch_prs_meta.itertuples()
        ]
        n_prs = len(pr_groups)

        utility_mat = np.zeros((n_prs, TOP_K_CANDIDATES), dtype=float)
        cand_dev_mat = np.zeros((n_prs, TOP_K_CANDIDATES), dtype=int)
        cand_rows_per_pr = []

        for i, (_, g) in enumerate(pr_groups):
            g_sorted = g.sort_values("utility", ascending=False).head(TOP_K_CANDIDATES).reset_index(drop=True)
            if len(g_sorted) < TOP_K_CANDIDATES:
                pad_idx = np.resize(np.arange(len(g_sorted)), TOP_K_CANDIDATES)
                g_sorted = g_sorted.iloc[pad_idx].reset_index(drop=True)
            cand_rows_per_pr.append(g_sorted)
            utility_mat[i] = g_sorted["utility"].values
            cand_dev_mat[i] = [dev_to_idx[d] for d in g_sorted["candidate"].values]

        if n_prs >= 2:
            t0 = time.perf_counter()
            problem = ReviewerAssignmentProblem(
                utility_matrix=utility_mat,
                cand_dev_indices=cand_dev_mat,
                base_loads=current_loads["ML + NSGA-II"],
            )
            algorithm = NSGA2(
                pop_size=NSGA_POP_SIZE,
                sampling=IntegerRandomSampling(),
                crossover=UniformCrossover(),
                mutation=PM(eta=20, vtype=float, repair=RoundingRepair()),
                eliminate_duplicates=True,
            )
            res = minimize(
                problem,
                algorithm,
                ("n_gen", NSGA_GENERATIONS),
                seed=RANDOM_SEED + int(batch_id),
                verbose=False,
            )
            solve_times_ms.append((time.perf_counter() - t0) * 1000.0)

            pareto_F = res.F
            pareto_X = res.X.astype(int)
            knee_idx = select_knee_point(pareto_F)
            nsga_choices = pareto_X[knee_idx]

            rng = np.random.default_rng(RANDOM_SEED + int(batch_id))
            rand_X = rng.integers(0, TOP_K_CANDIDATES, size=(eval_budget, n_prs))
            rand_out = {}
            problem._evaluate(rand_X, rand_out)
            rand_F = rand_out["F"]

            ref_point = np.vstack([pareto_F, rand_F]).max(axis=0) + 1e-3
            hv_ind = HV(ref_point=ref_point)
            hv_nsga_list.append(float(hv_ind(pareto_F)))
            hv_rand_list.append(float(hv_ind(rand_F)))

            if save_plot and not sample_pareto_saved and len(pareto_F) >= 6:
                _save_pareto_plot(pareto_F, rand_F, knee_idx, repo_name, n_prs)
                sample_pareto_saved = True
        else:
            nsga_choices = np.zeros(n_prs, dtype=int)

        ll_loads = current_loads["Least-Loaded (Top-K)"].copy()

        for i, (meta_row, full_g) in enumerate(pr_groups):
            pos_rows = full_g[full_g["label"] == 1].sort_values(["turnaround_hours", "candidate"])
            actual_reviewers = set(pos_rows["candidate"].values)
            close_dt = meta_row.closed_dt
            top_k_df = cand_rows_per_pr[i]

            cand_indices = [dev_to_idx[d] for d in top_k_df["candidate"].values]
            best_ll_pos = int(np.argmin(ll_loads[cand_indices]))
            ll_dev = top_k_df.iloc[best_ll_pos]["candidate"]
            ll_loads[dev_to_idx[ll_dev]] += 1.0

            picks = {
                "Actual History": (pos_rows.iloc[0], pos_rows["candidate"].to_list()),
                "Least-Loaded (Top-K)": (top_k_df.iloc[best_ll_pos], [ll_dev]),
                "Greedy ML": (top_k_df.iloc[0], [top_k_df.iloc[0]["candidate"]]),
                "ML + NSGA-II": (top_k_df.iloc[int(nsga_choices[i])], [top_k_df.iloc[int(nsga_choices[i])]["candidate"]]),
            }

            greedy_dev = picks["Greedy ML"][0]["candidate"]
            greedy_queue_before = len(open_queues["Greedy ML"][greedy_dev])
            nsga_dev = picks["ML + NSGA-II"][0]["candidate"]
            nsga_queue_before = len(open_queues["ML + NSGA-II"][nsga_dev])

            for s, (chosen_row, queue_devs) in picks.items():
                chosen_dev = chosen_row["candidate"]
                stats[s]["hits"] += int(chosen_dev in actual_reviewers)
                stats[s]["total_prs"] += 1
                stats[s]["utilities"].append(chosen_row["utility"])
                stats[s]["pred_hours"].append(chosen_row["pred_hours"])
                for q_dev in queue_devs:
                    open_queues[s][q_dev].append(close_dt)

            if (
                collect_case_studies
                and len(case_studies) < max_case_studies
                and meta_row.is_cross_language == 1
                and greedy_dev != nsga_dev
                and greedy_queue_before > nsga_queue_before
            ):
                greedy_row = picks["Greedy ML"][0]
                nsga_row = picks["ML + NSGA-II"][0]
                case_studies.append({
                    "pr_number": int(meta_row.pr_number),
                    "title": getattr(meta_row, "title", "")[:80],
                    "github_url": f"https://github.com/{repo_name}/pull/{int(meta_row.pr_number)}",
                    "changed_files": int(meta_row.changed_files),
                    "actual_reviewers": ", ".join(sorted(actual_reviewers)),
                    "greedy_ml_pick": greedy_dev,
                    "greedy_sim_queue": greedy_queue_before,
                    "greedy_dir_prefix": round(float(greedy_row["dir_prefix_score"]), 3),
                    "greedy_ext_affinity": round(float(greedy_row["ext_affinity"]), 3),
                    "nsga2_pick": nsga_dev,
                    "nsga2_sim_queue": nsga_queue_before,
                    "nsga2_dir_prefix": round(float(nsga_row["dir_prefix_score"]), 3),
                    "nsga2_ext_affinity": round(float(nsga_row["ext_affinity"]), 3),
                    "nsga2_matched_actual": int(nsga_dev in actual_reviewers),
                })

        for s in strategies:
            post_loads = np.array([len(open_queues[s][d]) for d in all_devs], dtype=float)
            stats[s]["batch_ginis"].append(gini_coefficient(post_loads))
            stats[s]["max_loads"].append(float(np.max(post_loads)))

    print(
        f"[{repo_name}] Batches: {len(hv_nsga_list)} | "
        f"Mean HV ({eval_budget} evals) -> NSGA-II: {np.mean(hv_nsga_list):.4f} vs. Random: {np.mean(hv_rand_list):.4f} | "
        f"Avg Solve Time: {np.mean(solve_times_ms):.1f} ms/batch"
    )

    summary_rows = [
        {
            "repo": repo_name,
            "method": s,
            "test_prs": st["total_prs"],
            "top1_hit_rate_pct": round(100.0 * st["hits"] / max(1, st["total_prs"]), 2),
            "mean_utility": round(float(np.mean(st["utilities"])), 4),
            "mean_pred_turnaround_hrs": round(float(np.mean(st["pred_hours"])), 2),
            "mean_workload_gini": round(float(np.mean(st["batch_ginis"])), 4),
            "peak_single_dev_queue": int(np.max(st["max_loads"])),
        }
        for s, st in stats.items()
    ]
    return summary_rows, case_studies


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"Loading dataset from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} rows and {df.shape[1]} columns.\n")

    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]

    clf, reg, train_median_hours = fit_surrogate_models(train_df)
    test_df = score_candidates(test_df, clf, reg)
    evaluate_surrogate_metrics(
        test_df,
        train_median_hours,
        "Standalone ML Surrogate Evaluation",
    )

    importances = pd.Series(clf.feature_importances_, index=ML_FEATURE_COLS).sort_values(ascending=False)
    importances.to_csv(os.path.join(RESULTS_DIR, "feature_importances.csv"), header=["split_importance"])
    print("  Top 6 Pure-Expertise Features:")
    for feat, imp in importances.head(6).items():
        print(f"    - {feat:<20s}: {imp}")
    print()

    all_results = []
    for repo_name in sorted(test_df["repo"].unique()):
        repo_test = test_df[test_df["repo"] == repo_name]
        rows, _ = evaluate_repository_replay(
            repo_test,
            repo_name,
            save_plot=(repo_name == "pola-rs_polars"),
        )
        all_results.extend(rows)

    results_df = pd.DataFrame(all_results)
    out_csv = os.path.join(RESULTS_DIR, "evaluation_summary.csv")
    results_df.to_csv(out_csv, index=False)

    print("\n=== Cross-Repository Mean Comparison ===")
    agg = (
        results_df.groupby("method", sort=False)[
            ["top1_hit_rate_pct", "mean_utility", "mean_pred_turnaround_hrs", "mean_workload_gini", "peak_single_dev_queue"]
        ]
        .mean()
        .round(3)
    )
    print(agg.to_string())
    print(f"\nSaved per-repository results to {out_csv}")
    print(f"Saved feature importances to {os.path.join(RESULTS_DIR, 'feature_importances.csv')}")
    print(f"Saved Pareto trade-off chart to {os.path.join(RESULTS_DIR, 'pareto_tradeoff.png')}")