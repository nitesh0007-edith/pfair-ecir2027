import pandas as pd
from typing import Tuple


def leave_one_out_split(
    interactions_df: pd.DataFrame,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    For each buyer with ≥2 purchases: hold out most-recent as test,
    second-most-recent as val, rest as train.
    Buyers with <2 purchases go entirely into train.
    Only purchase events are split; view events always stay in train.
    """
    purchases = interactions_df[interactions_df["event_type"] == "purchased"].copy()
    views = interactions_df[interactions_df["event_type"] == "viewed"].copy()

    purchases = purchases.sort_values(["buyer_id", "timestamp"])

    test_rows, val_rows, train_rows = [], [], []

    for buyer_id, group in purchases.groupby("buyer_id"):
        if len(group) >= 2:
            test_rows.append(group.iloc[-1])
            val_rows.append(group.iloc[-2])
            train_rows.append(group.iloc[:-2])
        else:
            train_rows.append(group)

    train = pd.concat(train_rows + [views], ignore_index=True)
    val = pd.DataFrame(val_rows)
    test = pd.DataFrame(test_rows)

    return train, val, test
