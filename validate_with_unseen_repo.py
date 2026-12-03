import json
import os
import pandas as pd

from build_features import extract_repo_features
from scrape_github_prs import print_summary, scrape_repository
from train_and_optimize import (
    DATA_PATH,
    RESULTS_DIR,
    evaluate_repository_replay,
    evaluate_surrogate_metrics,
    fit_surrogate_models,
    score_candidates,
)

UNSEEN_OWNER = "apache"
UNSEEN_REPO = "kafka"
UNSEEN_MAX_PRS = 1200


def run_unseen_validation() -> None:
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    repo_full = f"{UNSEEN_OWNER}/{UNSEEN_REPO}"
    raw_path = f"data/raw/{UNSEEN_OWNER}_{UNSEEN_REPO}.json"

    if os.path.exists(raw_path):
        print(f"Loading cached unseen repository data from {raw_path}...")
        with open(raw_path, "r", encoding="utf-8") as f:
            prs = json.load(f)
    else:
        print(f"Scraping {UNSEEN_MAX_PRS} PRs from unseen repository {repo_full}...")
        prs = scrape_repository(UNSEEN_OWNER, UNSEEN_REPO, max_prs=UNSEEN_MAX_PRS)
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump(prs, f, indent=2)

    print_summary(repo_full, prs)

    unseen_df = extract_repo_features(prs, repo_slug=repo_full, train_ratio=None, include_title=True)

    print(f"Fitting surrogate models strictly on the 5 training repositories ({DATA_PATH})...")
    train_df = pd.read_csv(DATA_PATH).query("split == 'train'")
    clf, reg, train_median_hours = fit_surrogate_models(train_df)

    unseen_df = score_candidates(unseen_df, clf, reg)
    evaluate_surrogate_metrics(
        unseen_df,
        train_median_hours,
        f"Zero-Shot ML Surrogate Performance on Unseen {repo_full}",
    )
    print()

    summary_rows, case_studies = evaluate_repository_replay(
        unseen_df,
        repo_name=repo_full,
        save_plot=False,
        collect_case_studies=True,
    )

    summary_df = pd.DataFrame(summary_rows).rename(columns={"repo": "unseen_repo"})
    print(f"\n=== Zero-Shot External Validation Results ({repo_full}) ===")
    print(summary_df.to_string(index=False))

    out_summary = os.path.join(RESULTS_DIR, "unseen_repo_summary.csv")
    out_cases = os.path.join(RESULTS_DIR, "unseen_repo_case_studies.csv")
    summary_df.to_csv(out_summary, index=False)
    pd.DataFrame(case_studies).to_csv(out_cases, index=False)
    print(f"\nSaved unseen repo benchmark to {out_summary}")
    print(f"Saved {len(case_studies)} real PR case studies to {out_cases}")


if __name__ == "__main__":
    run_unseen_validation()