"""Exposure-aware re-ranking with candidate expansion (Sect. 3).

Given a trained backbone's scores, users are served in a fixed order with a running
exposure count per provider. Each user's top-N candidates are expanded along a
k-nearest-neighbour cosine item graph (built from the backbone's item embeddings),
admitting only items of currently under-exposed providers. Each candidate's score is
multiplied by phi_s = (1 + lambda*max(d_s,0)) / (1 + lambda*max(-d_s,0)), where d_s is
provider s's exposure deficit against its target, normalised by the exposure still to be
allocated (CP-FairRank-style debt allocation applied to the expanded pool). Targets:
"merit" = provider's share of the catalogue, "uniform" = parity (equal shares).
lambda = 0 returns the backbone's own top-K.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd


class ExposureReranker:
    """Exposure-aware re-ranker with graph-based candidate expansion."""

    def __init__(self, base_model, p2s: Dict[str, str],
                 seller_item_counts: Dict[str, int], slack: float = 1.5,
                 pool_n: int = 200, graph_k: int = 16,
                 target_mode: str = "merit"):
        self.model = base_model
        self.p2s = p2s
        self.slack = slack
        self.pool_n = pool_n
        self.graph_k = graph_k
        self.target_mode = target_mode
        # Per-provider exposure target: "merit" = catalogue share, "uniform" = parity.
        n_sellers = len(seller_item_counts)
        if target_mode == "uniform":
            self.target_frac: Dict[str, float] = {
                s: 1.0 / n_sellers for s in seller_item_counts
            }
        else:
            total = sum(seller_item_counts.values())
            self.target_frac = {s: c / total for s, c in seller_item_counts.items()}
        self._seller_ids_sorted: Optional[List[str]] = None
        self._product_seller_idx: Optional[np.ndarray] = None
        self._item_graph: Optional[torch.Tensor] = None  # (n_products, graph_k) long

    @property
    def buyer_idx(self) -> dict:
        return self.model.buyer_idx

    def setup(self, products_df: pd.DataFrame) -> "ExposureReranker":
        """Precompute product->seller index array and the item-item graph.
        Call after model is trained and cache_final_embeddings() has run."""
        seller_ids = sorted(self.target_frac.keys())
        self._seller_ids_sorted = seller_ids
        s2i = {s: i for i, s in enumerate(seller_ids)}
        n_products = len(self.model.product_idx)
        idx_to_product = {v: k for k, v in self.model.product_idx.items()}
        arr = np.full(n_products, -1, dtype=np.int32)
        for pi in range(n_products):
            pid = idx_to_product.get(pi)
            if pid:
                sid = self.p2s.get(pid)
                if sid and sid in s2i:
                    arr[pi] = s2i[sid]
        self._product_seller_idx = arr
        self._item_graph = self._build_item_graph(self.graph_k)
        return self

    def _build_item_graph(self, k: int) -> torch.Tensor:
        """Chunked top-k cosine-similarity item graph from the backbone's propagated item embeddings."""
        p_emb = self.model._final_p_emb
        norm = F.normalize(p_emb, dim=1)
        n = norm.size(0)
        neighbours = torch.zeros((n, k), dtype=torch.long)
        chunk = 2048
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            sim = norm[start:end] @ norm.T
            rows = torch.arange(end - start)
            sim[rows, torch.arange(start, end)] = -1e9  # exclude self
            neighbours[start:end] = sim.topk(min(k, n - 1), dim=1).indices
        return neighbours

    def _expand_pool(self, pool_idx: torch.Tensor, prod_sel: np.ndarray,
                      under_exposed_mask: np.ndarray) -> torch.Tensor:
        """Add each pooled item's graph neighbours whose provider is currently under-exposed."""
        neigh = self._item_graph[pool_idx].reshape(-1).numpy()
        sellers_of_neigh = prod_sel[neigh]
        keep = np.zeros(neigh.shape[0], dtype=bool)
        valid = sellers_of_neigh >= 0
        keep[valid] = under_exposed_mask[sellers_of_neigh[valid]]
        expansion = neigh[keep]
        if expansion.size:
            expansion = expansion[~np.isin(expansion, pool_idx.numpy())]
        return torch.from_numpy(np.unique(expansion).astype(np.int64))

    def recommend_all(self, test_buyers: List[str], top_k: int,
                      histories: Dict[str, set], score_chunk: int = 512) -> Dict[str, List[str]]:
        """Recommend top_k items to every user in order, updating provider exposure as it goes.
        Relevance scores are computed in batched matmuls; the allocation is sequential."""
        model = self.model
        if getattr(model, "_final_p_emb", None) is None:
            raise RuntimeError(
                "ExposureReranker base model has no cached propagated embeddings; "
                "call model.cache_final_embeddings(edge_index) after training."
            )
        idx_to_product = {v: k for k, v in model.product_idx.items()}
        n_sellers = len(self._seller_ids_sorted) if self._seller_ids_sorted else 0
        n_products = len(model.product_idx)
        n_users = len(test_buyers)

        tf_vec = np.array(
            [self.target_frac.get(s, 0.0) for s in (self._seller_ids_sorted or [])],
            dtype=np.float64,
        )
        target_total = tf_vec * n_users * top_k
        actual_exp = np.zeros(n_sellers, dtype=np.float64)
        prod_sel = self._product_seller_idx

        p_emb, b_emb = model._final_p_emb, model._final_b_emb
        b_idx_arr = np.fromiter((model.buyer_idx.get(b, -1) for b in test_buyers),
                                dtype=np.int64, count=n_users)

        all_recs: Dict[str, List[str]] = {}

        # Process users in chunks: one batched matmul for the chunk's scores, then
        # the sequential per-user allocation using the running exposure counter.
        for start in range(0, n_users, score_chunk):
            end = min(start + score_chunk, n_users)
            chunk_bidx = b_idx_arr[start:end]
            present = chunk_bidx >= 0
            chunk_scores = None
            if present.any():
                with torch.no_grad():
                    bt = torch.as_tensor(chunk_bidx[present], dtype=torch.long,
                                         device=p_emb.device)
                    chunk_scores = (b_emb[bt] @ p_emb.T).cpu().numpy().astype(np.float64)
            pptr = 0

            for li in range(end - start):
                i = start + li
                buyer = test_buyers[i]
                if chunk_bidx[li] < 0:
                    all_recs[buyer] = []
                    continue
                raw_scores = chunk_scores[pptr]
                pptr += 1

                remaining_users = n_users - i
                surplus = None
                factor_per_seller = None
                if prod_sel is not None and n_sellers > 0:
                    surplus = actual_exp - target_total + (remaining_users * top_k) * tf_vec
                    factor_per_seller = 1.0 / (
                        1.0 + self.slack * np.clip(surplus, 0, None) / (remaining_users * top_k + 1e-8)
                    ) * (
                        1.0 + self.slack * np.clip(-surplus, 0, None) / (remaining_users * top_k + 1e-8)
                    )

                # Pool expansion (skip when there's no seller mapping to expand by)
                pool_idx = torch.from_numpy(
                    np.argpartition(-raw_scores, min(self.pool_n, n_products - 1))[: self.pool_n]
                )
                if prod_sel is not None and n_sellers > 0:
                    under_exposed = surplus < 0
                    expansion_idx = self._expand_pool(pool_idx, prod_sel, under_exposed)
                    candidate_idx = torch.unique(torch.cat([pool_idx, expansion_idx]))
                else:
                    candidate_idx = pool_idx

                seen = histories.get(buyer, set())
                cand_np = candidate_idx.numpy()

                selected_idx = self._fairness_select(cand_np, raw_scores, prod_sel,
                                                      factor_per_seller, seen,
                                                      idx_to_product, top_k)

                selected: List[str] = []
                for j in selected_idx:
                    pid = idx_to_product.get(int(j))
                    if pid is None:
                        continue
                    selected.append(pid)
                    if prod_sel is not None:
                        sid_idx = int(prod_sel[j])
                        if sid_idx >= 0:
                            actual_exp[sid_idx] += 1
                all_recs[buyer] = selected

        return all_recs

    def _fairness_select(self, cand_idx: np.ndarray, raw_scores: np.ndarray,
                          prod_sel: Optional[np.ndarray],
                          factor_per_seller: Optional[np.ndarray],
                          seen: set, idx_to_product: Dict[int, str],
                          top_k: int) -> List[int]:
        """Re-score the candidate pool with the per-provider factors and take the top_k unseen items."""
        scores = raw_scores[cand_idx].copy()
        if prod_sel is not None and factor_per_seller is not None:
            sellers = prod_sel[cand_idx]
            valid = sellers >= 0
            scores[valid] *= factor_per_seller[sellers[valid]]
        order = np.argsort(-scores)
        selected: List[int] = []
        for o in order:
            j = int(cand_idx[o])
            pid = idx_to_product.get(j)
            if pid and not (seen and pid in seen):
                selected.append(j)
                if len(selected) == top_k:
                    break
        return selected
