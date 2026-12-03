import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
import requests

GRAPHQL_URL = "https://api.github.com/graphql"

REPOSITORIES = [
    ("apache", "arrow"),
    ("grafana", "grafana"),
    ("pola-rs", "polars"),
    ("numpy", "numpy"),
    ("getsentry", "sentry"),
]

TARGET_PRS_PER_REPO = 3000
PAGE_SIZE = 30

BOT_LOGINS = {
    "dependabot",
    "renovate",
    "github-actions",
    "codecov",
    "cla-bot",
    "sentry-bot",
    "grafana-delivery-bot",
    "arrow-bot",
    "bors",
    "mergify",
}

QUERY = """
query($owner: String!, $name: String!, $pageSize: Int!, $cursor: String) {
  rateLimit {
    cost
    remaining
    resetAt
  }
  repository(owner: $owner, name: $name) {
    pullRequests(
      first: $pageSize
      after: $cursor
      states: [MERGED, CLOSED]
      orderBy: {field: CREATED_AT, direction: DESC}
    ) {
      pageInfo {
        hasNextPage
        endCursor
      }
      nodes {
        number
        title
        state
        createdAt
        closedAt
        mergedAt
        additions
        deletions
        changedFiles
        author {
          login
        }
        files(first: 100) {
          nodes {
            path
            additions
            deletions
          }
        }
        reviews(first: 30) {
          nodes {
            author {
              login
            }
            state
            submittedAt
          }
        }
      }
    }
  }
}
"""


def get_auth_headers() -> dict[str, str]:
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise ValueError("Set the GITHUB_TOKEN environment variable before scraping from GitHub.")
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def is_bot(login: str | None) -> bool:
    if not login:
        return True
    lower = login.lower()
    return lower.endswith("[bot]") or lower in BOT_LOGINS


def post_graphql_with_retry(variables: dict, max_retries: int = 5) -> dict:
    headers = get_auth_headers()
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.post(
                GRAPHQL_URL,
                json={"query": QUERY, "variables": variables},
                headers=headers,
                timeout=45,
            )
            if resp.status_code in (502, 503, 504):
                wait = 2**attempt
                print(f"  HTTP {resp.status_code} from GitHub; retrying in {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()
            if "errors" in data and not data.get("data"):
                raise RuntimeError(f"GraphQL error: {data['errors']}")
            return data
        except (requests.RequestException, RuntimeError) as exc:
            if attempt == max_retries:
                raise
            wait = 2**attempt
            print(f"  Request error ({exc}); retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError("Exceeded max retries.")


def sleep_if_rate_limited(rate_limit: dict) -> None:
    if rate_limit["remaining"] >= 100:
        return
    reset_dt = datetime.fromisoformat(rate_limit["resetAt"].replace("Z", "+00:00"))
    sleep_seconds = max(10, int((reset_dt - datetime.now(timezone.utc)).total_seconds()) + 5)
    print(f"  Rate limit low ({rate_limit['remaining']} pts left). Sleeping {sleep_seconds}s...")
    time.sleep(sleep_seconds)


def scrape_repository(owner: str, repo: str, max_prs: int) -> list[dict]:
    collected = []
    cursor = None

    while len(collected) < max_prs:
        variables = {
            "owner": owner,
            "name": repo,
            "pageSize": PAGE_SIZE,
            "cursor": cursor,
        }
        payload = post_graphql_with_retry(variables)
        rate_limit = payload["data"]["rateLimit"]
        pr_conn = payload["data"]["repository"]["pullRequests"]

        for node in pr_conn["nodes"]:
            if not node:
                continue

            author = (node.get("author") or {}).get("login")
            if is_bot(author):
                continue

            human_reviews = [
                {
                    "reviewer": (r.get("author") or {}).get("login"),
                    "state": r["state"],
                    "submittedAt": r["submittedAt"],
                }
                for r in (node.get("reviews", {}).get("nodes") or [])
                if r
                and not is_bot((r.get("author") or {}).get("login"))
                and (r.get("author") or {}).get("login") != author
            ]

            files = [
                {
                    "path": f["path"],
                    "additions": f["additions"],
                    "deletions": f["deletions"],
                }
                for f in (node.get("files", {}).get("nodes") or [])
                if f
            ]

            collected.append({
                "repo": f"{owner}/{repo}",
                "number": node["number"],
                "title": node["title"],
                "state": node["state"],
                "createdAt": node["createdAt"],
                "closedAt": node["closedAt"],
                "mergedAt": node["mergedAt"],
                "additions": node["additions"],
                "deletions": node["deletions"],
                "changedFiles": node["changedFiles"],
                "author": author,
                "files": files,
                "reviews": human_reviews,
            })

        print(
            f"[{owner}/{repo}] Collected {len(collected)}/{max_prs} human PRs "
            f"(GraphQL points remaining: {rate_limit['remaining']})"
        )
        sleep_if_rate_limited(rate_limit)

        page_info = pr_conn["pageInfo"]
        if not page_info["hasNextPage"] or len(collected) >= max_prs:
            break

        cursor = page_info["endCursor"]
        time.sleep(0.3)

    collected = collected[:max_prs]
    collected.reverse()
    return collected


def print_summary(repo_name: str, prs: list[dict]) -> None:
    reviewed_prs = [p for p in prs if len(p["reviews"]) > 0]
    reviewers = {r["reviewer"] for p in reviewed_prs for r in p["reviews"]}
    ext_counts = Counter()
    for p in reviewed_prs:
        for f in p["files"]:
            _, ext = os.path.splitext(f["path"])
            ext_counts[ext.lower() if ext else "<no_ext>"] += 1

    start_date = prs[0]["createdAt"][:10] if prs else "N/A"
    end_date = prs[-1]["createdAt"][:10] if prs else "N/A"
    top_exts = ", ".join(f"{ext} ({cnt})" for ext, cnt in ext_counts.most_common(5))

    print(f"--- Summary: {repo_name} ---")
    print(f"  Total human PRs:      {len(prs)}")
    print(f"  PRs with >=1 review:  {len(reviewed_prs)}")
    print(f"  Unique reviewers:     {len(reviewers)}")
    print(f"  Date range:           {start_date} to {end_date}")
    print(f"  Top file extensions:  {top_exts}\n")


if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)

    for owner, repo in REPOSITORIES:
        out_path = f"data/raw/{owner}_{repo}.json"
        if os.path.exists(out_path):
            print(f"[{owner}/{repo}] Found existing {out_path}, loading summary...")
            with open(out_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            print_summary(f"{owner}/{repo}", existing)
            continue

        prs = scrape_repository(owner, repo, max_prs=TARGET_PRS_PER_REPO)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(prs, f, indent=2)
        print_summary(f"{owner}/{repo}", prs)