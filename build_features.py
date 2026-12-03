import json
import math
import os
import random
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
DATA_PATH = "data/processed/pr_reviewer_features.csv"
RESULTS_DIR = "results"

REPOS = [
    "apache_arrow",
    "grafana_grafana",
    "pola-rs_polars",
    "numpy_numpy",
    "getsentry_sentry",
]

WARMUP_PRS = 300
TRAIN_RATIO = 0.80
NEGATIVES_PER_TRAIN_PR = 15
MIN_HISTORY_ACTIONS = 2
RANDOM_SEED = 42

SOURCE_EXTENSIONS = {
    ".py", ".pyi", ".pyx", ".c", ".cc", ".cpp", ".h", ".hpp",
    ".rs", ".go", ".ts", ".tsx", ".js", ".jsx", ".rb", ".java",
    ".scala", ".kt", ".r", ".m", ".cue", ".sql",
}

FEATURE_COLS = [
    "dir_prefix_score",
    "exact_file_touches",
    "ext_affinity",
    "past_reviews",
    "past_commits",
    "days_since_active",
    "recent_14d_reviews",
    "collab_count",
    "active_open_reviews",
    "log_churn",
    "changed_files",
    "num_extensions",
    "is_cross_language",
]

ML_FEATURE_COLS = [c for c in FEATURE_COLS if c != "active_open_reviews"]


def gini_coefficient(loads: np.ndarray) -> float:
    if len(loads) == 0 or np.sum(loads) == 0:
        return 0.0
    sorted_loads = np.sort(loads)
    n = len(sorted_loads)
    index = np.arange(1, n + 1)
    return float(np.sum((2 * index - n - 1) * sorted_loads) / (n * np.sum(sorted_loads)))


def parse_ts(ts_str: str | None) -> datetime | None:
    if not ts_str:
        return None
    return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))


def get_ext(path: str) -> str:
    _, ext = os.path.splitext(path)
    return ext.lower() if ext else "<no_ext>"


def get_dir_prefixes(path: str) -> list[tuple[str, int]]:
    parts = path.split("/")[:-1]
    return [("/".join(parts[:i]), i) for i in range(1, len(parts) + 1)]


def cosine_sim_counters(c1: Counter, c2: Counter) -> float:
    if not c1 or not c2:
        return 0.0
    common = set(c1.keys()) & set(c2.keys())
    dot = sum(c1[k] * c2[k] for k in common)
    norm1 = math.sqrt(sum(v * v for v in c1.values()))
    norm2 = math.sqrt(sum(v * v for v in c2.values()))
    return dot / (norm1 * norm2) if norm1 > 0.0 and norm2 > 0.0 else 0.0


def _record_user_activity(
    user: str,
    files: list[dict],
    event_dt: datetime,
    user_files: dict[str, Counter],
    user_dirs: dict[str, Counter],
    user_exts: dict[str, Counter],
    user_last_active: dict[str, datetime],
) -> None:
    user_last_active[user] = event_dt
    for f in files:
        fp = f["path"]
        user_files[user][fp] += 1
        user_exts[user][get_ext(fp)] += 1
        for prefix, _ in get_dir_prefixes(fp):
            user_dirs[user][prefix] += 1


def extract_repo_features(
    prs: list[dict],
    repo_slug: str,
    train_ratio: float | None = TRAIN_RATIO,
    negatives_per_train_pr: int = NEGATIVES_PER_TRAIN_PR,
    rng: random.Random | None = None,
    include_title: bool = False,
) -> pd.DataFrame:
    prs = sorted(prs, key=lambda p: p["createdAt"])
    rng = rng or random.Random(RANDOM_SEED)

    split_cutoff_idx = len(prs)
    if train_ratio is not None:
        reviewed_indices = [
            idx for idx in range(WARMUP_PRS, len(prs)) if len(prs[idx]["reviews"]) > 0
        ]
        if reviewed_indices:
            split_cutoff_idx = reviewed_indices[int(len(reviewed_indices) * train_ratio)]

    user_files: dict[str, Counter] = defaultdict(Counter)
    user_dirs: dict[str, Counter] = defaultdict(Counter)
    user_exts: dict[str, Counter] = defaultdict(Counter)
    user_review_count: Counter = Counter()
    user_commit_count: Counter = Counter()
    user_last_active: dict[str, datetime] = {}
    user_review_timestamps: dict[str, list[datetime]] = defaultdict(list)
    pair_interactions: Counter = Counter()
    open_review_end_times: dict[str, list[datetime]] = defaultdict(list)

    rows = []
    for idx, pr in enumerate(prs):
        created_dt = parse_ts(pr["createdAt"])
        closed_dt = parse_ts(pr["closedAt"]) or parse_ts(pr["mergedAt"]) or (created_dt + timedelta(days=7))
        author = pr["author"]
        files = pr["files"]

        pr_file_paths = [f["path"] for f in files]
        pr_ext_weights: Counter = Counter()
        pr_prefixes: dict[str, int] = {}
        source_exts_in_pr = set()

        for f in files:
            ext = get_ext(f["path"])
            pr_ext_weights[ext] += 1 + f.get("additions", 0) + f.get("deletions", 0)
            if ext in SOURCE_EXTENSIONS:
                source_exts_in_pr.add(ext)
            for prefix, depth in get_dir_prefixes(f["path"]):
                pr_prefixes[prefix] = max(pr_prefixes.get(prefix, 0), depth)

        total_prefix_weight = sum(pr_prefixes.values()) or 1
        log_churn = math.log1p(pr.get("additions", 0) + pr.get("deletions", 0))
        changed_files = pr.get("changedFiles", len(files))
        num_extensions = len(pr_ext_weights)
        is_cross_language = int(len(source_exts_in_pr) >= 2)

        actual_reviewer_turnaround: dict[str, float] = {}
        for r in pr["reviews"]:
            rev = r["reviewer"]
            sub_dt = parse_ts(r["submittedAt"])
            if sub_dt and created_dt:
                hours = max(0.05, (sub_dt - created_dt).total_seconds() / 3600.0)
                if rev not in actual_reviewer_turnaround or hours < actual_reviewer_turnaround[rev]:
                    actual_reviewer_turnaround[rev] = hours

        if idx >= WARMUP_PRS and actual_reviewer_turnaround:
            split = "train" if (train_ratio is not None and idx < split_cutoff_idx) else "test"

            eligible_pool = [
                u for u in user_last_active
                if u != author
                and (user_review_count[u] + user_commit_count[u]) >= MIN_HISTORY_ACTIONS
            ]
            positives = [u for u in actual_reviewer_turnaround if u != author]
            negatives = [u for u in eligible_pool if u not in actual_reviewer_turnaround]

            if split == "train":
                sampled_negs = (
                    rng.sample(negatives, min(negatives_per_train_pr, len(negatives)))
                    if negatives else []
                )
                candidates = list(dict.fromkeys(positives + sampled_negs))
            else:
                candidates = list(dict.fromkeys(positives + negatives))

            fourteen_days_ago = created_dt - timedelta(days=14)

            for cand in candidates:
                active_ends = [dt for dt in open_review_end_times[cand] if dt > created_dt]
                open_review_end_times[cand] = active_ends

                recent_ts = [dt for dt in user_review_timestamps[cand] if dt >= fourteen_days_ago]
                user_review_timestamps[cand] = recent_ts

                exact_file_touches = sum(user_files[cand][fp] for fp in pr_file_paths)
                matched_prefix_weight = sum(
                    depth for pref, depth in pr_prefixes.items() if user_dirs[cand][pref] > 0
                )
                dir_prefix_score = matched_prefix_weight / total_prefix_weight
                ext_affinity = cosine_sim_counters(pr_ext_weights, user_exts[cand])

                last_dt = user_last_active.get(cand)
                days_since_active = (
                    max(0.0, (created_dt - last_dt).total_seconds() / 86400.0)
                    if last_dt else 365.0
                )
                is_pos = int(cand in actual_reviewer_turnaround)
                turnaround = actual_reviewer_turnaround.get(cand, np.nan)

                row = {
                    "repo": repo_slug,
                    "pr_number": pr["number"],
                    "created_at": pr["createdAt"],
                    "closed_at": closed_dt.isoformat(),
                    "split": split,
                    "author": author,
                    "candidate": cand,
                    "dir_prefix_score": round(dir_prefix_score, 5),
                    "exact_file_touches": exact_file_touches,
                    "ext_affinity": round(ext_affinity, 5),
                    "past_reviews": user_review_count[cand],
                    "past_commits": user_commit_count[cand],
                    "days_since_active": round(days_since_active, 3),
                    "recent_14d_reviews": len(recent_ts),
                    "collab_count": pair_interactions[(author, cand)] + pair_interactions[(cand, author)],
                    "active_open_reviews": len(active_ends),
                    "log_churn": round(log_churn, 4),
                    "changed_files": changed_files,
                    "num_extensions": num_extensions,
                    "is_cross_language": is_cross_language,
                    "label": is_pos,
                    "turnaround_hours": round(turnaround, 3) if is_pos else np.nan,
                }
                if include_title:
                    row["title"] = pr.get("title", "")
                rows.append(row)

        if author:
            user_commit_count[author] += 1
            _record_user_activity(author, files, created_dt, user_files, user_dirs, user_exts, user_last_active)

        for rev in actual_reviewer_turnaround:
            if rev == author:
                continue
            user_review_count[rev] += 1
            user_review_timestamps[rev].append(created_dt)
            pair_interactions[(author, rev)] += 1
            open_review_end_times[rev].append(closed_dt)
            _record_user_activity(rev, files, created_dt, user_files, user_dirs, user_exts, user_last_active)

    return pd.DataFrame(rows)


def process_repository(repo_slug: str, rng: random.Random) -> pd.DataFrame:
    path = os.path.join(RAW_DIR, f"{repo_slug}.json")
    with open(path, "r", encoding="utf-8") as f:
        prs = json.load(f)
    return extract_repo_features(prs, repo_slug=repo_slug, rng=rng)


if __name__ == "__main__":
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    rng = random.Random(RANDOM_SEED)

    all_dfs = []
    for repo_slug in REPOS:
        print(f"Building chronological features for {repo_slug}...")
        df_repo = process_repository(repo_slug, rng)
        train_rows = (df_repo["split"] == "train").sum()
        test_rows = (df_repo["split"] == "test").sum()
        pos_rate = df_repo[df_repo["split"] == "train"]["label"].mean() * 100
        print(
            f"  -> {len(df_repo):,} total pairs "
            f"(train: {train_rows:,}, test: {test_rows:,}, train positive rate: {pos_rate:.1f}%)"
        )
        all_dfs.append(df_repo)

    full_df = pd.concat(all_dfs, ignore_index=True)
    out_csv = os.path.join(PROCESSED_DIR, "pr_reviewer_features.csv")
    full_df.to_csv(out_csv, index=False)
    print(f"\nSaved combined dataset ({len(full_df):,} rows) to {out_csv}")