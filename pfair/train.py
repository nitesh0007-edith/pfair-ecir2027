"""Training loop for both backbones (Sect. 3, provider-aware training).

For the provider-aware backbone (`products_df` given) the trainer
  * computes provider interaction counts c_s over the whole training set,
  * oversamples tail-provider training pairs with probability proportional to c_s^(-os_tau),
  * keeps the provider term off for `fairness_warmup_epochs`, then ramps it in linearly
    over `fairness_ramp_epochs`.
Model selection: validation NDCG@k every `eval_every` epochs, early stopping with
`patience`, best-epoch weights restored.
"""
import copy
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch

from pfair.metrics import ndcg_at_k


class Trainer:
    def __init__(self, model, train_df: pd.DataFrame, val_df: pd.DataFrame,
                 config: Dict[str, Any], products_df: pd.DataFrame = None):
        self.model = model
        self.train_df = train_df
        self.val_df = val_df
        self.config = config
        self.products_df = products_df

        self.epochs = config.get("epochs", 100)
        self.lr = config.get("lr", 1e-3)
        self.batch_size = config.get("batch_size", 512)
        self.seed = config.get("seed", 42)
        self.top_k = config.get("top_k", 10)
        self.eval_every = config.get("eval_every", 10)
        self.patience = config.get("patience", 3)
        dev = config.get("device", "cpu")
        if dev == "auto":
            dev = ("cuda" if torch.cuda.is_available()
                   else "mps" if torch.backends.mps.is_available() else "cpu")
        self.device = torch.device(dev)

    def fit(self) -> Dict[str, float]:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        purchases = self.train_df[self.train_df["event_type"] == "purchased"].copy()
        buyer_ids = sorted(purchases["buyer_id"].unique())
        product_ids = sorted(purchases["product_id"].unique())
        self.model.buyer_idx = {b: i for i, b in enumerate(buyer_ids)}
        self.model.product_idx = {p: i for i, p in enumerate(product_ids)}

        # Provider information for the provider-aware backbone.
        if self.products_df is not None and hasattr(self.model, "product_seller_idx"):
            seller_ids_unique = sorted(self.products_df["seller_id"].unique())
            seller_id_to_idx = {s: i for i, s in enumerate(seller_ids_unique)}
            self.model.n_sellers = len(seller_ids_unique)
            p2s = dict(zip(self.products_df["product_id"], self.products_df["seller_id"]))
            seller_idx_list = [seller_id_to_idx.get(p2s.get(p, ""), 0) for p in product_ids]
            self.model.product_seller_idx = torch.tensor(seller_idx_list, dtype=torch.long)
            cnt = torch.zeros(self.model.n_sellers)
            for s, c in purchases["product_id"].map(p2s).value_counts().items():
                cnt[seller_id_to_idx.get(s, 0)] += c
            self.model.global_seller_cnt = cnt
            self.model.seller_tau = self.config.get("seller_tau", 0.7)

        src = torch.tensor([self.model.buyer_idx[b] for b in purchases["buyer_id"]], dtype=torch.long)
        dst = torch.tensor([self.model.product_idx[p] for p in purchases["product_id"]], dtype=torch.long)
        edge_index = torch.stack([src, dst]).to(self.device)

        self.model.to(self.device)
        if getattr(self.model, "product_seller_idx", None) is not None:
            self.model.product_seller_idx = self.model.product_seller_idx.to(self.device)
        if getattr(self.model, "global_seller_cnt", None) is not None:
            self.model.global_seller_cnt = self.model.global_seller_cnt.to(self.device)

        histories: Dict[str, set] = purchases.groupby("buyer_id")["product_id"].apply(set).to_dict()

        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=0.0)
        grad_clip = self.config.get("grad_clip", None)
        pairs = list(zip(purchases["buyer_id"], purchases["product_id"]))

        n_products = len(product_ids)
        pair_b = np.fromiter((self.model.buyer_idx[b] for b, _ in pairs), dtype=np.int64, count=len(pairs))
        pair_p = np.fromiter((self.model.product_idx[p] for _, p in pairs), dtype=np.int64, count=len(pairs))
        seen_idx = {self.model.buyer_idx[b]: {self.model.product_idx[p] for p in s}
                    for b, s in histories.items()}
        seen_mat = None
        if len(buyer_ids) * n_products <= 200_000_000:
            seen_mat = np.zeros((len(buyer_ids), n_products), dtype=bool)
            seen_mat[pair_b, pair_p] = True

        def sample_negatives(b_np: np.ndarray) -> np.ndarray:
            neg = np.random.randint(0, n_products, size=len(b_np))
            if seen_mat is not None:
                bad = seen_mat[b_np, neg]
                while bad.any():
                    neg[bad] = np.random.randint(0, n_products, size=int(bad.sum()))
                    bad = seen_mat[b_np, neg]
            else:
                for j in range(len(neg)):
                    s = seen_idx.get(b_np[j])
                    while s and neg[j] in s:
                        neg[j] = np.random.randint(n_products)
            return neg

        # Tail-provider oversampling: positives drawn with p proportional to c_s^(-os_tau).
        oversample_tau = self.config.get("tail_oversample_tau", 0.0)
        pair_probs = None
        if oversample_tau > 0 and self.products_df is not None:
            p2s_os = dict(zip(self.products_df["product_id"], self.products_df["seller_id"]))
            s_cnt = purchases["product_id"].map(p2s_os).value_counts().to_dict()
            w = np.array([s_cnt.get(p2s_os.get(p), 1) ** (-oversample_tau) for _, p in pairs])
            pair_probs = w / w.sum()

        # Provider-term annealing: off during warm-up, then linear ramp to full weight.
        fair_warmup = self.config.get("fairness_warmup_epochs", 0)
        fair_ramp = max(1, self.config.get("fairness_ramp_epochs", 1))

        val_gt = dict(zip(self.val_df["buyer_id"], [{p} for p in self.val_df["product_id"]]))
        val_buyers = [b for b in self.val_df["buyer_id"] if b in self.model.buyer_idx]

        def eval_val_ndcg() -> float:
            if not val_buyers:
                return 0.0
            self.model.cache_final_embeddings(edge_index)
            self.model.eval()
            with torch.no_grad():
                recs = self.model.recommend_batch(val_buyers, self.top_k, histories)
                return float(np.mean([ndcg_at_k(recs.get(b, []), val_gt.get(b, set()), self.top_k)
                                      for b in val_buyers]))

        best_ndcg, best_state, best_epoch = -1.0, None, 0
        evals_since_best = 0
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            if hasattr(self.model, "fairness_scale"):
                if fair_warmup > 0:
                    self.model.fairness_scale = min(1.0, max(0.0, (epoch - fair_warmup) / fair_ramp))
                else:
                    self.model.fairness_scale = 1.0
            if pair_probs is not None:
                order = np.random.choice(len(pairs), size=len(pairs), replace=True, p=pair_probs)
            else:
                order = np.random.permutation(len(pairs))
            for i in range(0, len(order), self.batch_size):
                sel = order[i: i + self.batch_size]
                b_np = pair_b[sel]
                b_ids = torch.from_numpy(b_np).to(self.device)
                p_ids = torch.from_numpy(pair_p[sel]).to(self.device)
                neg_ps = torch.from_numpy(sample_negatives(b_np)).to(self.device)
                opt.zero_grad()
                loss = self.model.bpr_loss(b_ids, p_ids, neg_ps, edge_index)
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                opt.step()

            if epoch % self.eval_every == 0:
                val_ndcg = eval_val_ndcg()
                if val_ndcg > best_ndcg:
                    best_ndcg, best_state, best_epoch = val_ndcg, copy.deepcopy(self.model.state_dict()), epoch
                    evals_since_best = 0
                else:
                    evals_since_best += 1
                    if self.patience is not None and evals_since_best >= self.patience:
                        break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        final_ndcg = eval_val_ndcg()
        return {"val_ndcg10": final_ndcg, "best_epoch": best_epoch}
