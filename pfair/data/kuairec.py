"""
Load KuaiRec (small_matrix) for fair provider exposure experiments.

Dataset: Gao et al., "KuaiRec: A Fully-observed Dataset and Insights for
Evaluating Recommender Systems", CIKM 2022. DOI:10.1145/3511808.3557220.
Download: https://kuairec.com  (request access via Google Form)

Directory layout expected:
    <data_dir>/
        small_matrix.csv          # 1,411 users × 3,327 videos, ~99.6% observed
        item_daily_features.csv   # video_id, date, author_id, video_duration, ...

Why small_matrix:
    The fully-observed dense matrix removes MNAR bias and lets us treat
    watch_ratio < threshold as genuine negatives, not missing data. This
    directly answers the brand-proxy objection on Amazon: author_id here is
    a native creator identifier, not a proxy.

Positive definition:
    watch_ratio >= pos_threshold (default 1.0) → event_type = "purchased".
    watch_ratio is play_duration / video_duration; >= 1.0 means at least one
    full watch. Rows below threshold are dropped so BPR negative sampling
    sees them as unobserved, consistent with standard KuaiRec CF protocols.

Output schema (identical to amazon_loader.py):
    buyers        : buyer_id, preferred_category, activity_level,
                    account_age_days, average_spending
    sellers       : seller_id (= author_id), seller_name
    products      : product_id (= video_id), product_name, seller_id,
                    category_id, num_reviews, rating, price
    interactions  : buyer_id, product_id, rating (= watch_ratio), timestamp,
                    event_type
"""

import collections
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


def load_kuairec(
    data_dir: str,
    pos_threshold: float = 1.0,
    core: int = 5,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Load KuaiRec small_matrix and return the standard data dict.

    Args:
        data_dir:      directory containing small_matrix.csv and
                       item_daily_features.csv
        pos_threshold: watch_ratio >= this value → positive interaction
                       (event_type="purchased"). Default 1.0 = fully watched.
        core:          keep users and videos with >= core positive interactions.
                       Applied after thresholding; removes cold-start entities.
        seed:          RNG seed (used only for synthetic price generation).
    """
    data_dir = Path(data_dir)
    rng = np.random.default_rng(seed)

    # ── Load small_matrix ────────────────────────────────────────────────────
    matrix_path = data_dir / "small_matrix.csv"
    if not matrix_path.exists():
        raise FileNotFoundError(
            f"small_matrix.csv not found in {data_dir}.\n"
            "Download KuaiRec from https://kuairec.com and place the files in "
            f"{data_dir}/"
        )

    df = pd.read_csv(matrix_path)

    # Normalise column names: dataset versions differ slightly in casing/naming
    df.columns = [c.strip().lower() for c in df.columns]

    # Require at minimum: user_id, video_id, watch_ratio
    _require_cols(df, ["user_id", "video_id", "watch_ratio"], matrix_path)

    # If multiple rows per (user, video) from different sessions, take max ratio
    if df.duplicated(["user_id", "video_id"]).any():
        df = (
            df.groupby(["user_id", "video_id"], sort=False)
            .agg(
                watch_ratio=("watch_ratio", "max"),
                timestamp=("timestamp", "first") if "timestamp" in df.columns else ("watch_ratio", "count"),
            )
            .reset_index()
        )

    # Timestamp: use column if present, otherwise synthesise from row order
    if "timestamp" not in df.columns:
        df["timestamp"] = np.arange(len(df), dtype=np.int64)

    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").fillna(0).astype(np.int64)

    # ── Threshold to positives ───────────────────────────────────────────────
    pos = df[df["watch_ratio"] >= pos_threshold].copy()

    # ── k-core filtering ─────────────────────────────────────────────────────
    pos = _kcore_filter(pos, "user_id", "video_id", core)

    if len(pos) == 0:
        raise ValueError(
            f"No interactions remain after pos_threshold={pos_threshold} and "
            f"core={core}. Lower threshold or core."
        )

    # ── Load author_id (the provider) from item_daily_features ───────────────
    feat_path = data_dir / "item_daily_features.csv"
    video_to_author = _load_author_map(feat_path, pos["video_id"].unique())

    # ── Build interactions ────────────────────────────────────────────────────
    interactions = pos[["user_id", "video_id", "watch_ratio", "timestamp"]].rename(
        columns={
            "user_id":     "buyer_id",
            "video_id":    "product_id",
            "watch_ratio": "rating",
        }
    ).copy()
    interactions["event_type"] = "purchased"
    interactions = interactions.reset_index(drop=True)

    # ── Build products ────────────────────────────────────────────────────────
    prod_ids = interactions["product_id"].unique()

    prod_stats = (
        interactions.groupby("product_id")
        .agg(num_reviews=("rating", "count"), rating=("rating", "mean"))
        .reset_index()
    )

    prod_stats["seller_id"] = prod_stats["product_id"].map(video_to_author).fillna("author_unknown")
    prod_stats["product_name"] = "video_" + prod_stats["product_id"].astype(str)
    prod_stats["category_id"] = "KuaiRec"
    prod_stats["rating"] = prod_stats["rating"].round(3)
    # No price in KuaiRec; synthesise uniform [0, 1] as a placeholder
    prod_stats["price"] = rng.uniform(0.0, 1.0, len(prod_stats)).round(3)

    # ── Build sellers (= creators / authors) ──────────────────────────────────
    seller_ids = prod_stats["seller_id"].unique()
    sellers = pd.DataFrame({"seller_id": seller_ids, "seller_name": seller_ids})

    # ── Build buyers ──────────────────────────────────────────────────────────
    buyer_ids = interactions["buyer_id"].unique()
    buyers = pd.DataFrame({
        "buyer_id":           buyer_ids,
        "preferred_category": "KuaiRec",
        "activity_level":     "medium",
        "account_age_days":   365,
        "average_spending":   0.0,
    })

    return {
        "buyers":       buyers,
        "sellers":      sellers,
        "products":     prod_stats,
        "interactions": interactions,
    }


# ── Helpers ──────────────────────────────────────────────────────────────────

def _require_cols(df: pd.DataFrame, cols: list, path: Path) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path.name} is missing columns: {missing}\n"
            f"Found: {list(df.columns)}"
        )


def _kcore_filter(df: pd.DataFrame, user_col: str, item_col: str, k: int) -> pd.DataFrame:
    """Iterative k-core: remove users/items with < k interactions until stable."""
    while True:
        before = len(df)
        uc = df[user_col].value_counts()
        ic = df[item_col].value_counts()
        df = df[df[user_col].isin(uc[uc >= k].index) & df[item_col].isin(ic[ic >= k].index)]
        if len(df) == before:
            break
    return df.reset_index(drop=True)


def _load_author_map(feat_path: Path, video_ids) -> dict:
    """
    Return {video_id: author_id} from item_daily_features.csv.
    If the file is absent, returns an empty dict (seller_id = "author_unknown").
    Takes the first author_id per video (they are stable across dates).
    """
    if not feat_path.exists():
        return {}

    feat = pd.read_csv(feat_path)
    feat.columns = [c.strip().lower() for c in feat.columns]

    if "video_id" not in feat.columns or "author_id" not in feat.columns:
        return {}

    video_ids_set = set(video_ids)
    feat = feat[feat["video_id"].isin(video_ids_set)]
    # One author per video (stable); take first occurrence
    author_map = feat.drop_duplicates("video_id").set_index("video_id")["author_id"].to_dict()
    return author_map
