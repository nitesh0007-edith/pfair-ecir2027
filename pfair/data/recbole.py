"""
Load RecBole atomic-format datasets (Ada2Fair distribution) for fair provider
exposure experiments: BeerAdvocate (provider = brewer) and Book-Crossing
(provider = publisher).

Source: https://github.com/Sherry-XLL/Ada2Fair (RecSys 2024) ships both datasets
as .inter/.item atomic files; place them in data/raw/beeradvocate and
data/raw/bookcrossing. Provider definitions match Ada2Fair ("publishers in book
domain ... brewers in beer domain"), giving direct literature precedent.

Output schema (identical to amazon_loader.py / lastfm_loader.py /
kuairec_loader.py):
    buyers        : buyer_id, preferred_category, activity_level,
                    account_age_days, average_spending
    sellers       : seller_id, seller_name
    products      : product_id, product_name, seller_id, category_id,
                    num_reviews, rating, price
    interactions  : buyer_id, product_id, rating, timestamp, event_type
"""

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from pfair.data.lastfm import _kcore_filter


def load_recbole_atomic(
    inter_path: str,
    item_path: str,
    item_col: str,
    provider_col: str,
    rating_col: str | None = None,
    timestamp_col: str | None = None,
    name_col: str | None = None,
    category_col: str | None = None,
    min_rating: float | None = None,
    core: int = 5,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Load a RecBole .inter/.item pair and return the standard data dict.

    Column arguments use the bare field name (without the ':token' type suffix).
    Items without a provider value are dropped, then k-core filtering is
    re-applied so the graph stays k-core after the drop. When the dataset has
    no timestamps they are synthesised per user from rating rank (higher
    rating = earlier), mirroring lastfm_loader.py.
    """
    inter_path, item_path = Path(inter_path), Path(item_path)
    rng = np.random.default_rng(seed)

    inter = _read_atomic(inter_path)
    items = _read_atomic(item_path)

    user_col = "user_id"
    inter = inter.rename(columns={item_col: "item_id"})
    items = items.rename(columns={item_col: "item_id"})
    item_col = "item_id"

    if min_rating is not None:
        if rating_col is None:
            raise ValueError("min_rating given but rating_col is None")
        inter[rating_col] = pd.to_numeric(inter[rating_col], errors="coerce")
        inter = inter[inter[rating_col] >= min_rating]

    inter = inter.drop_duplicates([user_col, item_col])

    # Provider map; drop provider-less items, then re-core
    items[provider_col] = items[provider_col].astype(str).str.strip()
    items = items[items[provider_col].ne("") & items[provider_col].notna()]
    item2prov = items.drop_duplicates(item_col).set_index(item_col)[provider_col]

    inter = _kcore_filter(inter, user_col, item_col, core)
    inter = inter[inter[item_col].isin(item2prov.index)]
    inter = _kcore_filter(inter, user_col, item_col, core)
    if len(inter) == 0:
        raise ValueError(f"No interactions remain after min_rating={min_rating}, core={core}.")

    # Rating column for the output (not used by BPR; kept for schema parity)
    if rating_col is not None and rating_col in inter.columns:
        inter["rating"] = pd.to_numeric(inter[rating_col], errors="coerce").fillna(0)
    else:
        inter["rating"] = 1.0

    if timestamp_col is not None and timestamp_col in inter.columns:
        inter["timestamp"] = pd.to_numeric(inter[timestamp_col], errors="coerce").fillna(0)
    else:
        # Synthesise: higher rating = earlier discovery (see lastfm_loader.py)
        inter = inter.sort_values([user_col, "rating"], ascending=[True, False])
        inter["timestamp"] = inter.groupby(user_col).cumcount()

    interactions = inter[[user_col, item_col, "rating", "timestamp"]].rename(
        columns={user_col: "buyer_id", item_col: "product_id"}
    ).copy()
    interactions["event_type"] = "purchased"
    interactions = interactions.reset_index(drop=True)

    # Products
    kept_items = items[items[item_col].isin(interactions["product_id"].unique())].copy()
    kept_items = kept_items.drop_duplicates(item_col)
    prod_stats = (
        interactions.groupby("product_id")
        .agg(num_reviews=("rating", "count"), rating=("rating", "mean"))
        .reset_index()
    )
    prod_stats["seller_id"] = prod_stats["product_id"].map(item2prov)
    name_map = (dict(zip(kept_items[item_col], kept_items[name_col].astype(str)))
                if name_col and name_col in kept_items.columns else {})
    prod_stats["product_name"] = prod_stats["product_id"].map(
        lambda i: name_map.get(i, f"item_{i}"))
    cat_map = (dict(zip(kept_items[item_col], kept_items[category_col].astype(str)))
               if category_col and category_col in kept_items.columns else {})
    prod_stats["category_id"] = prod_stats["product_id"].map(
        lambda i: cat_map.get(i, "unknown"))
    prod_stats["rating"] = prod_stats["rating"].round(1)
    prod_stats["price"] = rng.uniform(0.0, 1.0, len(prod_stats)).round(3)

    seller_ids = prod_stats["seller_id"].unique()
    sellers = pd.DataFrame({"seller_id": seller_ids, "seller_name": seller_ids})

    buyer_ids = interactions["buyer_id"].unique()
    buyers = pd.DataFrame({
        "buyer_id":           buyer_ids,
        "preferred_category": "unknown",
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


def load_beeradvocate(data_dir: str = "data/raw/beeradvocate",
                      core: int = 20, seed: int = 42) -> Dict[str, pd.DataFrame]:
    """BeerAdvocate, provider = brewer_id. Implicit positives, 20-core default."""
    d = Path(data_dir)
    return load_recbole_atomic(
        inter_path=d / "BeerAdvocate.inter", item_path=d / "BeerAdvocate.item",
        item_col="item_id", provider_col="brewer_id",
        rating_col="overall", timestamp_col="timestamp",
        name_col="name", category_col="style",
        min_rating=None, core=core, seed=seed,
    )


def load_bookcrossing(data_dir: str = "data/raw/bookcrossing",
                      min_rating: float = 6, core: int = 5,
                      seed: int = 42) -> Dict[str, pd.DataFrame]:
    """Book-Crossing, provider = publisher. Explicit rating >= 6, 5-core default."""
    d = Path(data_dir)
    return load_recbole_atomic(
        inter_path=d / "Book-Crossing.inter", item_path=d / "Book-Crossing.item",
        item_col="ISBN", provider_col="publisher",
        rating_col="rating", timestamp_col=None,
        name_col="title", category_col=None,
        min_rating=min_rating, core=core, seed=seed,
    )


def _read_atomic(path: Path) -> pd.DataFrame:
    """Read a RecBole atomic file; strip ':type' suffixes from column names."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Copy the Ada2Fair dataset files into {path.parent} "
            "(source: https://github.com/Sherry-XLL/Ada2Fair, dataset/ zips)."
        )
    df = pd.read_csv(path, sep="\t", dtype=str)
    df.columns = [c.split(":")[0] for c in df.columns]
    return df
