import os
import time
import pandas as pd
import numpy as np
import joblib
import requests
from datetime import datetime, timedelta, timezone
from prophet import Prophet
from dotenv import load_dotenv
from scipy.stats import linregress
import logging
import warnings

# ================= CONFIG =================
load_dotenv()
GITHUB_TOKEN = os.getenv("GITHUB_API_TOKEN")

REPOS = [
    "ruby/json"
]

LOOKBACK_MONTHS = 6
ANALYSIS_WEEKS = 12
MAX_STAR_PAGES = 10

MAIN_DATA_FILE = "final_main_metrics.csv"
TIMESERIES_FILE = "final_timeseries_data.csv"
OSV_URL = "https://api.osv.dev/v1/query"

logging.getLogger('cmdstanpy').setLevel(logging.WARNING)
warnings.filterwarnings("ignore")

# ================ LOAD MODELS ================
try:
    iso = joblib.load("./model1/hybrid_iforest.pkl")
    scaler = joblib.load("./model1/hybrid_scaler.pkl")
    pca = joblib.load("./model1/hybrid_pca.pkl")
    features = joblib.load("./model1/hybrid_features.pkl")
    if_range = joblib.load("./model1/hybrid_if_range.pkl")
    centroid = joblib.load("./model1/hybrid_centroid.pkl")

    center = centroid["center"]
    dist_min = centroid["min_dist"]
    dist_max = centroid["max_dist"]
    models_loaded = True
except Exception as e:
    print(f"Warning: Could not load ML models: {e}")
    models_loaded = False

# ================ HEADERS =================
REST_HEADERS = {"Authorization": f"token {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}
GRAPHQL_HEADERS = {"Authorization": f"bearer {GITHUB_TOKEN}"} if GITHUB_TOKEN else {}
GRAPHQL_URL = "https://api.github.com/graphql"

# ================ GRAPHQL =================
COMMITS_QUERY = """
query($owner: String!, $name: String!, $since: GitTimestamp!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    defaultBranchRef {
      target {
        ... on Commit {
          history(since: $since, first: 100, after: $cursor) {
            pageInfo { hasNextPage, endCursor }
            nodes {
              committedDate
              additions
              deletions
              author { user { login } }
            }
          }
        }
      }
    }
  }
}
"""

STARGAZERS_QUERY = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    stargazers(
      first: 100,
      after: $cursor,
      orderBy: {field: STARRED_AT, direction: DESC}
    ) {
      pageInfo { hasNextPage, endCursor }
      edges { starredAt }
    }
  }
}
"""


# ================ HELPERS =================
def _api_request(url, params=None):
    """Enhanced API request with rate limit handling"""
    try:
        r = requests.get(url, headers=REST_HEADERS, params=params)
        if r.status_code == 403 and 'secondary rate limit' in r.text:
            print(f"      -> Rate limit for {url}. Waiting 60s...")
            time.sleep(60)
            return _api_request(url, params)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"API request failed for {url}: {e}")
        return {}


def _graphql_request(query, variables):
    """Enhanced GraphQL request with error handling"""
    try:
        r = requests.post(GRAPHQL_URL, headers=GRAPHQL_HEADERS, json={"query": query, "variables": variables})
        if r.status_code == 200:
            json_data = r.json()
            if 'errors' in json_data:
                print(f"      -> GraphQL Error: {json_data['errors']}")
            return json_data.get('data', {})
        r.raise_for_status()
        return {}
    except Exception as e:
        print(f"GraphQL request failed: {e}")
        return {}


def _calculate_timeseries_stats(series: pd.Series) -> dict:
    """Calculate statistics for a time series - matching the second code's method"""
    if series.empty or len(series) < 2:
        return {'avg': 0, 'std': 0, 'median': 0, 'trend': 0}
    series = series.fillna(0)
    slope, *_ = linregress(x=np.arange(len(series)), y=series.values)
    return {
        'avg': round(series.mean(), 2),
        'std': round(series.std(), 2),
        'median': round(series.median(), 2),
        'trend': round(slope, 2)
    }


# ================ PROPHET TREND SCORER =================
def get_prophet_trend_score(repo_name, metric_name, full_df):
    """Enhanced Prophet trend scoring based on the new methodology"""
    df = full_df[
        (full_df["repository"] == repo_name) &
        (full_df["metric"] == metric_name)
    ].copy()

    if len(df) < 5:
        return 55

    df["ds"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df["y"] = pd.to_numeric(df["value"], errors="coerce").fillna(0)
    df = df.sort_values("ds")

    avg_activity = df["y"].mean()
    if avg_activity < 0.5:
        return 20

    model = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False,
        changepoint_prior_scale=0.18,
        seasonality_prior_scale=0.12,
        interval_width=0.90
    )

    if len(df) > 12:
        model.add_seasonality(name="monthly", period=30.5, fourier_order=5)

    model.fit(df)
    forecast = model.predict(df)

    results = pd.merge(
        df[["ds", "y"]],
        forecast[["ds", "yhat", "yhat_lower"]],
        on="ds"
    )

    recent = results.tail(ANALYSIS_WEEKS)
    if recent.empty:
        return 55

    score = 100.0

    # Crash penalty
    crash_penalty = 0.0
    for i, (_, row) in enumerate(recent.iterrows()):
        if row["y"] < row["yhat_lower"]:
            weight = (i + 1) / len(recent)
            baseline = max(1.0, row["yhat_lower"])
            severity = (row["yhat_lower"] - row["y"]) / baseline
            crash_penalty += severity * weight

    score -= min(35.0, crash_penalty * 180.0)

    # Trend slope
    x = np.arange(len(recent))
    slope = np.polyfit(x, recent["yhat"], 1)[0]
    mean_y = recent["y"].mean() + 1.0

    if slope < 0:
        score -= min(30.0, abs(slope) / mean_y * 250.0)
    else:
        score += min(15.0, slope / mean_y * 200.0)

    # Volatility penalty
    std_ratio = recent["y"].std() / (recent["y"].mean() + 1.0)
    if std_ratio > 1.2:
        score -= min(15.0, (std_ratio - 1.2) * 10.0)

    # Activity caps
    if avg_activity < 1.0:
        score = min(score, 75.0)
    elif avg_activity < 2.0:
        score = min(score, 85.0)

    return int(np.clip(score, 0, 100))


# ================ CACHE =================
def repo_in_dataset(repo):
    if not os.path.exists(MAIN_DATA_FILE):
        return False, None, None

    try:
        main_df = pd.read_csv(MAIN_DATA_FILE)
        ts_df = pd.read_csv(TIMESERIES_FILE) if os.path.exists(TIMESERIES_FILE) else pd.DataFrame()

        if repo in main_df["repository"].values:
            m = main_df[main_df["repository"] == repo].iloc[0].to_dict()
            ts = ts_df[ts_df["repository"] == repo] if not ts_df.empty else pd.DataFrame()
            return True, m, ts
    except Exception as e:
        print(f"Error reading cache: {e}")

    return False, None, None


# ================ ENHANCED COLLECTOR =================
def calculate_commit_features(repo, since):
    """Enhanced commit feature calculation matching the second code's structure"""
    owner, name = repo.split("/")
    features, all_commits_data = {}, []
    has_next_page, cursor = True, None

    print(f"   [{repo}] Fetching commit history...")

    while has_next_page:
        data = _graphql_request(COMMITS_QUERY, {
            "owner": owner, "name": name,
            "since": since.isoformat(), "cursor": cursor
        })

        history = (
            data.get("repository", {})
                .get("defaultBranchRef", {})
                .get("target", {})
                .get("history", {})
        )
        if not history:
            break

        all_commits_data.extend(history.get("nodes", []))
        page_info = history.get("pageInfo", {})
        has_next_page = page_info.get("hasNextPage", False)
        cursor = page_info.get("endCursor")

    if not all_commits_data:
        return {}

    parsed_commits = []
    for c in all_commits_data:
        if c is None:
            continue
        author_login = None
        if c.get('author') and c['author'].get('user'):
            author_login = c['author']['user'].get('login')

        parsed_commits.append({
            'date': c.get('committedDate'),
            'additions': c.get('additions', 0),
            'deletions': c.get('deletions', 0),
            'author': author_login
        })

    if not parsed_commits:
        return {}

    df_commits = pd.DataFrame(parsed_commits)
    df_commits = df_commits.dropna(subset=['date'])
    df_commits['date'] = pd.to_datetime(df_commits['date'])
    df_commits.set_index('date', inplace=True)

    # Store time series data with 'timeseries_' prefix like the second code
    features['timeseries_commit_velocity'] = df_commits.resample('W').size()
    features['timeseries_contributor_velocity'] = df_commits['author'].resample('W').nunique()

    authors = df_commits['author'].dropna().tolist()
    if authors:
        author_counts = pd.Series(authors).value_counts()
        target_commits = len(authors) * 0.8
        commits_sum, bus_factor = 0, 0

        for count in author_counts:
            commits_sum += count
            bus_factor += 1
            if commits_sum >= target_commits:
                break

        features['bus_factor'] = bus_factor

        new_authors = author_counts[author_counts == 1].index
        atyp_df = df_commits[df_commits['author'].isin(new_authors)]
        features['atypical_contributor_lines_added'] = (
            atyp_df['additions'] + atyp_df['deletions']
        ).sum()

    return features


def calculate_backlog_features(repo, since):
    """Calculate backlog rates for issues and PRs matching the second code's method"""
    print(f"   [{repo}] Fetching backlog rates...")
    features = {}
    since_str = since.strftime('%Y-%m-%d')

    try:
        for item_type in ['issue', 'pr']:
            opened_q = f"repo:{repo} is:{item_type} created:>{since_str}"
            closed_q = f"repo:{repo} is:{item_type} is:closed closed:>{since_str}"

            opened_data = _api_request(
                f"https://api.github.com/search/issues?q={opened_q}&per_page=1"
            )
            closed_data = _api_request(
                f"https://api.github.com/search/issues?q={closed_q}&per_page=1"
            )

            opened_count = opened_data.get('total_count', 0) if opened_data else 0
            closed_count = closed_data.get('total_count', 0) if closed_data else 0

            # Use the same calculation as second code
            features[f'{item_type}_backlog_rate_6mo'] = opened_count / (closed_count + 1)
    except Exception as e:
        print(f"      -> Could not fetch backlog data: {e}")

    return features


def calculate_community_features(repo):
    """Enhanced community feature calculation matching the second code's structure"""
    print(f"   [{repo}] Fetching community data...")
    owner, name = repo.split("/")
    features = {}

    try:
        # Basic repo info
        repo_info = _api_request(f"https://api.github.com/repos/{repo}")
        features['stargazers_count'] = repo_info.get('stargazers_count', 0)

        pushed_at = repo_info.get('pushed_at')
        if pushed_at:
            features['days_since_last_push'] = (
                datetime.now(timezone.utc) - pd.to_datetime(pushed_at)
            ).days
        else:
            features['days_since_last_push'] = 9999

        # Star history for velocity calculation
        print(f"      (Fetching a sample of recent stargazers: max {MAX_STAR_PAGES} pages)...")
        star_dates, has_next_page, cursor = [], True, None

        for _ in range(1, MAX_STAR_PAGES + 1):
            if not has_next_page:
                break
            variables = {"owner": owner, "name": name, "cursor": cursor}
            data = _graphql_request(STARGAZERS_QUERY, variables)
            stargazers_data = data.get('repository', {}).get('stargazers', {})
            if not stargazers_data:
                break

            star_dates.extend([edge['starredAt'] for edge in stargazers_data.get('edges', []) if edge.get('starredAt')])
            page_info = stargazers_data.get('pageInfo', {})
            has_next_page = page_info.get('hasNextPage', False)
            cursor = page_info.get('endCursor')

        # Store time series data with 'timeseries_' prefix
        if star_dates:
            df_stars = pd.DataFrame(star_dates, columns=['date'])
            df_stars['date'] = pd.to_datetime(df_stars['date'])
            features['timeseries_star_velocity'] = (
                df_stars.set_index('date').resample('W').size()
            )

    except Exception as e:
        print(f"      -> Could not fetch community data: {e}")
        features.update({
            'stargazers_count': 0,
            'days_since_last_push': 9999
        })

    return features


def calculate_vulnerability_features(repo):
    """Enhanced vulnerability feature calculation"""
    print(f"   [{repo}] Fetching vulnerability data...")

    # Extract package name
    package_name = repo.split("/")[-1]

    # Guess ecosystem
    npm_packages = ["left-pad", "node-ipc", "event-stream"]
    ecosystem = "npm" if package_name in npm_packages else None

    if ecosystem is None:
        return {
            "vuln_count": 0,
            "avg_cvss_score": 0
        }

    try:
        payload = {
            "package": {
                "name": package_name,
                "ecosystem": ecosystem
            }
        }

        response = requests.post(OSV_URL, json=payload, timeout=10)
        if response.status_code != 200:
            print(f"      -> OSV API error: {response.text}")
            return {"vuln_count": 0, "avg_cvss_score": 0}

        data = response.json()
        vulns = data.get("vulns", [])

        scores = []
        for v in vulns:
            sev = v.get("database_specific", {}).get("cvss", {}).get("score")
            if isinstance(sev, (int, float)):
                scores.append(sev)

        return {
            "vuln_count": len(vulns),
            "avg_cvss_score": round(np.mean(scores), 2) if scores else 0
        }

    except Exception as e:
        print(f"      -> OSV error: {str(e)}")
        return {"vuln_count": 0, "avg_cvss_score": 0}


def collect_repo(repo):
    """Enhanced repository data collection matching the second code's structure"""
    since = datetime.now(timezone.utc) - timedelta(days=LOOKBACK_MONTHS * 30)

    print(f"-> Starting processing for repository: {repo}")

    main_metrics, timeseries_data = {"repository": repo}, {}

    # Collect all feature groups (commits, backlog, community, vulnerabilities)
    all_features = {
        **calculate_commit_features(repo, since),
        **calculate_backlog_features(repo, since),
        **calculate_community_features(repo),
        **calculate_vulnerability_features(repo)
    }

    # Process timeseries + aggregate stats - matching the second code's method
    for key, value in all_features.items():
        if isinstance(value, pd.Series):
            metric_name = key.replace('timeseries_', '')
            timeseries_data[metric_name] = value
            stats = _calculate_timeseries_stats(value)
            for stat_name, stat_value in stats.items():
                main_metrics[f"{metric_name}_{stat_name}"] = stat_value
        else:
            main_metrics[key] = value

    # Clean NaN values
    for k in list(main_metrics.keys()):
        if k == "repository":
            continue
        try:
            val = main_metrics[k]

            # Convert numpy types
            if isinstance(val, (np.float32, np.float64, np.int32, np.int64)):
                val = float(val)

            # Hard safety cleanup
            if val is None or pd.isna(val) or np.isinf(val):
                val = 0

            main_metrics[k] = val

        except Exception:
            main_metrics[k] = 0

    print(f"   ✅ Successfully collected data for {repo}")
    return main_metrics, timeseries_data


# ================ MAIN PREDICTION FUNCTION =================
def predict_repo_health(repo):
    """
    Main function to predict repository health
    Returns: dict with anomaly_score and metrics (for app compatibility)
    """
    exists, stored, stored_ts = repo_in_dataset(repo)

    if exists:
        print(f"✅ Using cached data for {repo}")
        metrics = stored

        def ts(metric):
            if stored_ts.empty:
                return pd.Series(dtype=float)
            d = stored_ts[stored_ts["metric"] == metric]
            if d.empty:
                return pd.Series(dtype=float)
            d["date"] = pd.to_datetime(d["date"])
            return d.set_index("date")["value"]

        commit_ts = ts("commit_velocity")
        contrib_ts = ts("contributor_velocity")
        star_ts = ts("star_velocity")

    else:
        print(f"🌐 Collecting live data for {repo}")
        metrics, timeseries_data = collect_repo(repo)

        # Extract time series from the collected data
        commit_ts = timeseries_data.get('commit_velocity', pd.Series(dtype=float))
        contrib_ts = timeseries_data.get('contributor_velocity', pd.Series(dtype=float))
        star_ts = timeseries_data.get('star_velocity', pd.Series(dtype=float))

        # Save to cache
        try:
            # Save main metrics
            if os.path.exists(MAIN_DATA_FILE):

                main_df = pd.read_csv(MAIN_DATA_FILE)
                main_df = main_df[main_df["repository"] != repo]
            else:
                main_df = pd.DataFrame()


            new_row = pd.DataFrame([metrics])
            new_row = new_row.fillna(0)
            main_df = pd.concat([main_df, new_row], ignore_index=True)
            main_df.to_csv(MAIN_DATA_FILE, index=False)

            # Save timeseries data - matching the second code's format
            if os.path.exists(TIMESERIES_FILE):
                ts_df = pd.read_csv(TIMESERIES_FILE)
                ts_df = ts_df[ts_df["repository"] != repo]
            else:
                ts_df = pd.DataFrame(columns=["date", "value", "repository", "metric"])

            for metric_name, series in timeseries_data.items():
                if not series.empty:
                    df_ts = series.reset_index()
                    df_ts.columns = ['date', 'value']
                    df_ts['repository'] = repo
                    df_ts['metric'] = metric_name
                    df_ts["value"] = pd.to_numeric(df_ts["value"], errors="coerce").fillna(0)

                    ts_df = pd.concat([ts_df, df_ts], ignore_index=True)

            ts_df.to_csv(TIMESERIES_FILE, index=False)
            print(f"💾 Saved data for {repo} to cache")

        except Exception as e:
            print(f"Warning: Could not save cache for {repo}: {e}")

    # Load the full timeseries data for Prophet scoring
    try:
        full_ts_df = pd.read_csv(TIMESERIES_FILE) if os.path.exists(TIMESERIES_FILE) else pd.DataFrame()
    except:
        full_ts_df = pd.DataFrame()

    # ---- A. Hybrid model score (structural health) ----
    if models_loaded:
        try:
            # Prepare features for ML
            clean_vals = []
            for f in features:
                val = metrics.get(f, 0)
                if pd.isna(val) or val is None or np.isinf(val):
                    val = 0
                clean_vals.append(val)

            X = np.array(clean_vals).reshape(1, -1)
            Xs = scaler.transform(X)
            Xp = pca.transform(Xs)

            if_raw = iso.decision_function(Xp)[0]
            if_norm = (if_raw - if_range["min"]) / (if_range["max"] - if_range["min"])
            if_norm = float(np.clip(if_norm, 0, 1))

            dist = np.linalg.norm(Xp - center)
            dist_norm = (dist - dist_min) / (dist_max - dist_min)
            dist_norm = float(np.clip(dist_norm, 0, 1))

            healthy_sim = 1 - dist_norm
            hybrid_score = int(((0.6 * healthy_sim) + (0.4 * if_norm)) * 100)
        except Exception as e:
            print(f"Warning: Hybrid model failed: {e}")
            hybrid_score = 50
    else:
        hybrid_score = 50

    # ---- B. Prophet trend score (temporal health) ----
    commit_prophet_score = get_prophet_trend_score(repo, "commit_velocity", full_ts_df)
    contrib_prophet_score = get_prophet_trend_score(repo, "contributor_velocity", full_ts_df)
    star_prophet_score = get_prophet_trend_score(repo, "star_velocity", full_ts_df) if not star_ts.empty else 50

    prophet_score = int(
        (commit_prophet_score * 0.45) +
        (contrib_prophet_score * 0.35) +
        (star_prophet_score * 0.20)
    )

    # ---- C. Unified final score ----
    final_score = int(
        (hybrid_score * 0.35) +
        (prophet_score * 0.65)
    )

    # Convert to anomaly_score format for app compatibility (0-1 scale where lower is better)
    anomaly_score = 1 - (final_score / 100)

    # Return the format expected by the app
    return {
        "anomaly_score": anomaly_score,  # For app compatibility
        "metrics": metrics,
        "commit_timeseries": commit_ts,
        "contributor_timeseries": contrib_ts,
        # Additional fields for debugging/info (not used by app)
        "final_health_score": final_score,
        "hybrid_score": hybrid_score,
        "prophet_score": prophet_score,
        "commit_prophet_score": commit_prophet_score,
        "contrib_prophet_score": contrib_prophet_score,
        "star_prophet_score": star_prophet_score
    }


# ================ RUN =================
if __name__ == "__main__":
    results = []

    for r in REPOS:
        res = predict_repo_health(r)
        results.append({
            "Repository": r,
            "Anomaly_Score": res["anomaly_score"],
            "Final_Score": int((1 - res["anomaly_score"]) * 100)
        })
        print(res)

    pd.DataFrame(results).to_csv("combined_repo_health_scores.csv", index=False)
    print("\n✅ Saved combined_repo_health_scores.csv")