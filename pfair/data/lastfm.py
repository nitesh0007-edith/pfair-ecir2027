"""
Load HetRec 2011 Last.fm dataset for fair provider exposure experiments.

Dataset: Cantador et al., "2nd Workshop on Information Heterogeneity and
Fusion in Recommender Systems", RecSys 2011.
Download: http://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip

Directory layout expected:
    <data_dir>/
        user_artists.dat    # userID \\t artistID \\t weight (play count)
        artists.dat         # id \\t name \\t url \\t pictureURL

Provider mapping:
    artist_id = seller_id = product_id.
    The artist IS the provider and IS the item being recommended.
    This is the standard setup used by FairRec (WWW 2020) on Last.fm,
    making results directly comparable.

Positive definition:
    Any (user, artist) pair with weight >= min_count (default 1).
    This is binary implicit feedback — any listening event is positive.
    weight is NOT used as a rating; we treat all positives equally (BPR).

Timestamps:
    user_artists.dat has no per-interaction timestamps. We synthesise them
    per user by ranking artists by weight descending (most-listened = earliest
    discovered = lowest timestamp). This gives the leave-one-out split a
    sensible notion of recency: the least-listened artist is held out as test.

Output schema (identical to amazon_loader.py and kuairec_loader.py):
    buyers        : buyer_id, preferred_category, activity_level,
                    account_age_days, average_spending
    sellers       : seller_id (= artist_id), seller_name
    products      : product_id (= artist_id), product_name, seller_id,
                    category_id, num_reviews, rating, price
    interactions  : buyer_id, product_id, rating, timestamp, event_type
"""

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


def load_lastfm(
    data_dir: str,
    min_count: int = 1,
    core: int = 5,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Load HetRec 2011 Last.fm and return the standard data dict.

    Args:
        data_dir:  directory containing user_artists.dat and artists.dat
        min_count: minimum play count to treat as a positive interaction.
                   Default 1 = any listening event counts.
        core:      keep users and artists with >= core positive interactions.
        seed:      RNG seed (used only for synthetic price generation).
    """
    data_dir = Path(data_dir)
    rng = np.random.default_rng(seed)

    ua_path = data_dir / "user_artists.dat"
    ar_path = data_dir / "artists.dat"

    if not ua_path.exists():
        raise FileNotFoundError(
            f"user_artists.dat not found in {data_dir}.\n"
            "Run: python scripts/download_lastfm.py"
        )

    # ── Load user-artist listening counts ────────────────────────────────────
    ua = pd.read_csv(ua_path, sep="\t")
    ua.columns = [c.strip().lower() for c in ua.columns]
    _require_cols(ua, ["userid", "artistid", "weight"], ua_path)

    ua = ua.rename(columns={"userid": "user_id", "artistid": "artist_id"})
    ua["weight"] = pd.to_numeric(ua["weight"], errors="coerce").fillna(0).astype(int)

    # ── Threshold ─────────────────────────────────────────────────────────────
    pos = ua[ua["weight"] >= min_count].copy()

    # ── k-core filtering ──────────────────────────────────────────────────────
    pos = _kcore_filter(pos, "user_id", "artist_id", core)

    if len(pos) == 0:
        raise ValueError(
            f"No interactions remain after min_count={min_count} and core={core}."
        )

    # ── Synthesise timestamps: most-listened artist gets lowest timestamp ─────
    # Within each user, rank artists by weight descending → rank 0 = earliest.
    pos = pos.sort_values(["user_id", "weight"], ascending=[True, False])
    pos["timestamp"] = pos.groupby("user_id").cumcount()

    # ── Load artist names ─────────────────────────────────────────────────────
    artist_names = _load_artist_names(ar_path)

    # ── Build interactions ────────────────────────────────────────────────────
    interactions = pos[["user_id", "artist_id", "weight", "timestamp"]].rename(
        columns={
            "user_id":   "buyer_id",
            "artist_id": "product_id",
            "weight":    "rating",
        }
    ).copy()
    interactions["event_type"] = "purchased"
    interactions = interactions.reset_index(drop=True)

    # ── Build products (artist = item = provider) ─────────────────────────────
    prod_stats = (
        interactions.groupby("product_id")
        .agg(num_reviews=("rating", "count"), rating=("rating", "mean"))
        .reset_index()
    )
    # artist_id = seller_id (same entity)
    prod_stats["seller_id"] = prod_stats["product_id"]
    prod_stats["product_name"] = prod_stats["product_id"].map(
        lambda aid: artist_names.get(aid, f"artist_{aid}")
    )
    prod_stats["category_id"] = "music"
    prod_stats["rating"] = prod_stats["rating"].round(1)
    prod_stats["price"] = rng.uniform(0.0, 1.0, len(prod_stats)).round(3)

    # ── Build sellers (= artists) ─────────────────────────────────────────────
    seller_ids = prod_stats["seller_id"].unique()
    sellers = pd.DataFrame({
        "seller_id":   seller_ids,
        "seller_name": [artist_names.get(sid, f"artist_{sid}") for sid in seller_ids],
    })

    # ── Build buyers ──────────────────────────────────────────────────────────
    buyer_ids = interactions["buyer_id"].unique()
    buyers = pd.DataFrame({
        "buyer_id":           buyer_ids,
        "preferred_category": "music",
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
        df = df[
            df[user_col].isin(uc[uc >= k].index) &
            df[item_col].isin(ic[ic >= k].index)
        ]
        if len(df) == before:
            break
    return df.reset_index(drop=True)


def _load_artist_names(ar_path: Path) -> dict:
    """Return {artist_id: name} from artists.dat. Returns {} if file absent."""
    if not ar_path.exists():
        return {}
    try:
        ar = pd.read_csv(ar_path, sep="\t", usecols=[0, 1], header=0,
                         names=["id", "name"], encoding="utf-8", on_bad_lines="skip")
        return dict(zip(ar["id"], ar["name"].astype(str)))
    except Exception:
        return {}
