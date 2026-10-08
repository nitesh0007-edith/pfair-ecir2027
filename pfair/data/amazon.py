"""
Load Amazon Reviews 2023 data (Musical Instruments).

Seller proxy: 'store' field from product metadata (documented limitation).
The Amazon marketplace does not expose true seller IDs in public datasets;
'store' is the brand/storefront name, a reasonable proxy for seller identity
in the fairness analysis. This loses true multi-seller competition per product
but preserves brand-level fairness. Documented as a limitation.

Temporal scope: reviews from year_cutoff onward, then 5-core filtered.
Default cutoff = 2022 yields ~55k reviews, ~8k users, ~12k products on CPU.
"""
import gzip
import json
import datetime
import collections
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pandas as pd


def load_amazon_2023(
    review_path: str,
    meta_path: str,
    seed: int = 42,
    year_cutoff: int = 2022,
    core: int = 5,
) -> Dict[str, pd.DataFrame]:
    """
    Load Amazon Reviews 2023 Musical Instruments and return the same schema as
    make_synthetic_ecommerce(): buyers, sellers, products, interactions.

    Args:
        review_path: path to Musical_Instruments.jsonl
        meta_path:   path to directory containing full-*.parquet meta shards
        seed:        RNG seed for synthetic attribute augmentation
        year_cutoff: keep reviews from this year onward (reduces size)
        core:        keep users and products with >= core interactions (5-core)
    """
    review_path = Path(review_path)
    meta_path   = Path(meta_path)
    rng = np.random.default_rng(seed)

    # ── Pass 1: temporal filter + count per user / product ──
    user_counts    = collections.Counter()
    product_counts = collections.Counter()
    with open(review_path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ts   = int(row["timestamp"]) // 1000   # ms → s
            year = datetime.datetime.fromtimestamp(ts).year
            if year < year_cutoff:
                continue
            user_counts[row["user_id"]]      += 1
            product_counts[row["parent_asin"]] += 1

    valid_users    = {u for u, c in user_counts.items()    if c >= core}
    valid_products = {p for p, c in product_counts.items() if c >= core}

    # ── Pass 2: load qualifying rows ──
    rows = []
    with open(review_path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ts   = int(row["timestamp"]) // 1000
            year = datetime.datetime.fromtimestamp(ts).year
            if year < year_cutoff:
                continue
            uid = row["user_id"]
            pid = row["parent_asin"]
            if uid in valid_users and pid in valid_products:
                rows.append({
                    "buyer_id":   uid,
                    "product_id": pid,
                    "rating":     float(row["rating"]),
                    "timestamp":  ts,
                })

    interactions = pd.DataFrame(rows)
    interactions["event_type"] = "purchased"

    # ── Product metadata: merge store/title/price from parquet shards ──
    shard_paths = sorted(meta_path.glob("*.parquet"))
    meta = pd.concat([pd.read_parquet(p) for p in shard_paths], ignore_index=True)
    meta = meta[meta["parent_asin"].isin(valid_products)][
        ["parent_asin", "title", "store", "average_rating", "price"]
    ].drop_duplicates("parent_asin")

    # ── Products ──
    prod_agg = (
        interactions.groupby("product_id")
        .agg(num_reviews=("rating", "count"), rating=("rating", "mean"))
        .reset_index()
    )
    prod_agg = prod_agg.merge(
        meta.rename(columns={"parent_asin": "product_id",
                              "title":       "product_name",
                              "store":       "seller_id"}),
        on="product_id", how="left",
    )
    prod_agg["seller_id"] = (
        prod_agg["seller_id"]
        .fillna("")
        .apply(lambda s: s.strip() or f"brand_{s[:4]}")
        .replace("", "brand_unknown")
    )
    prod_agg["product_name"] = prod_agg["product_name"].fillna(prod_agg["product_id"])
    prod_agg["category_id"]  = "Musical_Instruments"

    # price: use metadata if present, else synthesise
    def parse_price(p):
        if not p or str(p).lower() == "none":
            return np.nan
        s = str(p).replace("$", "").replace(",", "").strip()
        try:
            return float(s)
        except ValueError:
            return np.nan

    prod_agg["price"] = prod_agg["price"].apply(parse_price)
    missing_price = prod_agg["price"].isna()
    prod_agg.loc[missing_price, "price"] = rng.uniform(20.0, 500.0, missing_price.sum()).round(2)
    prod_agg["rating"] = prod_agg["rating"].round(1)

    # ── Sellers ──
    seller_ids = prod_agg["seller_id"].unique()
    sellers = pd.DataFrame({"seller_id": seller_ids, "seller_name": seller_ids})

    # ── Buyers ──
    buyer_ids = interactions["buyer_id"].unique()
    buyers = pd.DataFrame({
        "buyer_id":          buyer_ids,
        "preferred_category": "Musical_Instruments",
        "activity_level":    "medium",
        "account_age_days":  365,
        "average_spending":  100.0,
    })

    return {
        "buyers":       buyers,
        "sellers":      sellers,
        "products":     prod_agg,
        "interactions": interactions,
    }
