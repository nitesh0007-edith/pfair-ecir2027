"""Scoring models: LightGCN (standard) and provider-aware LightGCN (Sect. 3).

The provider-aware model adds a provider term to the BPR relevance loss:

    L = (1 - beta) * L_BPR + beta * L_provider,

where L_provider re-weights each triplet's BPR loss by w_s = c_s^(-tau), with c_s the
number of training interactions of the positive item's provider (computed over the whole
training set, not per batch). The provider term is annealed in by `fairness_scale`
(set by the trainer); tail-provider oversampling is done by the trainer's sampler.
"""
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class LightGCN(nn.Module):
    """LightGCN over the user-item bipartite graph, trained with BPR."""

    def __init__(self, n_buyers: int, n_products: int, emb_dim: int = 32, n_layers: int = 3,
                 l2_reg: float = 1e-4):
        super().__init__()
        self.n_buyers = n_buyers
        self.n_products = n_products
        self.emb_dim = emb_dim
        self.n_layers = n_layers
        # L2 on the batch's layer-0 embeddings only (as in the LightGCN paper).
        self.l2_reg = l2_reg

        self.buyer_emb = nn.Embedding(n_buyers, emb_dim)
        self.product_emb = nn.Embedding(n_products, emb_dim)
        nn.init.normal_(self.buyer_emb.weight, std=0.01)
        nn.init.normal_(self.product_emb.weight, std=0.01)

        # id -> row maps, set by the trainer
        self.buyer_idx: dict = {}
        self.product_idx: dict = {}

        # propagated embeddings used for inference (set by cache_final_embeddings)
        self._final_b_emb: torch.Tensor | None = None
        self._final_p_emb: torch.Tensor | None = None
        self._idx_to_product: dict | None = None

        self._adj_cache_key = None
        self._adj_cache = None

    def _build_norm_adj(self, edge_index: torch.Tensor, n_buyers: int, n_products: int):
        """Symmetric normalised adjacency of the bipartite graph."""
        n = n_buyers + n_products
        src = edge_index[0]
        dst = edge_index[1] + n_buyers
        row = torch.cat([src, dst])
        col = torch.cat([dst, src])

        deg = torch.zeros(n, device=edge_index.device)
        deg.scatter_add_(0, row, torch.ones(row.size(0), device=row.device))
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0.0

        norm_val = deg_inv_sqrt[row] * deg_inv_sqrt[col]
        if edge_index.device.type == "mps":
            # MPS has no sparse matmul kernel; propagate with index_add_ instead.
            return ("edges", row, col, norm_val, n)
        return torch.sparse_coo_tensor(
            torch.stack([row, col]), norm_val, (n, n)
        ).coalesce()

    def forward(self, edge_index: torch.Tensor):
        """Return propagated user and item embeddings (mean over layers 0..K)."""
        x = torch.cat([self.buyer_emb.weight, self.product_emb.weight], dim=0)
        key = (edge_index.data_ptr(), edge_index.shape)
        if self._adj_cache_key != key:
            self._adj_cache = self._build_norm_adj(edge_index, self.n_buyers, self.n_products)
            self._adj_cache_key = key
        adj = self._adj_cache

        all_embs = [x]
        if isinstance(adj, tuple):
            _, row, col, norm_val, n = adj
            w = norm_val.unsqueeze(1)
            for _ in range(self.n_layers):
                nxt = torch.zeros_like(x)
                nxt.index_add_(0, row, x[col] * w)
                x = nxt
                all_embs.append(x)
        else:
            for _ in range(self.n_layers):
                x = torch.sparse.mm(adj, x)
                all_embs.append(x)

        x = torch.stack(all_embs, dim=1).mean(dim=1)
        return x[:self.n_buyers], x[self.n_buyers:]

    def ego_l2(self, buyer_ids, pos_ids, neg_ids) -> torch.Tensor:
        """L2 penalty on the layer-0 embeddings of the current batch."""
        e_u = self.buyer_emb.weight[buyer_ids]
        e_pos = self.product_emb.weight[pos_ids]
        e_neg = self.product_emb.weight[neg_ids]
        return self.l2_reg * (
            e_u.pow(2).sum() + e_pos.pow(2).sum() + e_neg.pow(2).sum()
        ) / (2 * len(buyer_ids))

    def bpr_loss(self, buyer_ids, pos_ids, neg_ids, edge_index):
        b_emb, p_emb = self.forward(edge_index)
        pos_score = (b_emb[buyer_ids] * p_emb[pos_ids]).sum(dim=1)
        neg_score = (b_emb[buyer_ids] * p_emb[neg_ids]).sum(dim=1)
        return (-F.logsigmoid(pos_score - neg_score).mean()
                + self.ego_l2(buyer_ids, pos_ids, neg_ids))

    def cache_final_embeddings(self, edge_index: torch.Tensor) -> "LightGCN":
        """Compute and store the propagated embeddings used for ranking."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            b_emb, p_emb = self.forward(edge_index)
        self._final_b_emb = b_emb.detach()
        self._final_p_emb = p_emb.detach()
        self._idx_to_product = {v: k for k, v in self.product_idx.items()}
        if was_training:
            self.train()
        return self

    def recommend_batch(self, buyer_ids: List[str], top_k: int,
                        seen_map: dict | None = None, chunk: int = 1024) -> dict:
        """Top-k items per user (seen items excluded); used for validation."""
        if self._final_b_emb is None or self._final_p_emb is None:
            raise RuntimeError("call cache_final_embeddings(edge_index) first")
        seen_map = seen_map or {}
        known = [b for b in buyer_ids if b in self.buyer_idx]
        idx_to_product = self._idx_to_product
        p_emb_t = self._final_p_emb.T
        out = {}
        for i in range(0, len(known), chunk):
            chunk_buyers = known[i:i + chunk]
            rows = torch.tensor([self.buyer_idx[b] for b in chunk_buyers],
                                dtype=torch.long, device=self._final_b_emb.device)
            scores = self._final_b_emb[rows] @ p_emb_t
            for j, b in enumerate(chunk_buyers):
                seen = seen_map.get(b)
                if seen:
                    cols = [self.product_idx[p] for p in seen if p in self.product_idx]
                    if cols:
                        scores[j, cols] = float("-inf")
            k = min(top_k, scores.shape[1])
            top = torch.topk(scores, k, dim=1).indices.cpu().tolist()
            for j, b in enumerate(chunk_buyers):
                out[b] = [idx_to_product[t] for t in top[j]]
        return out


class ProviderAwareLightGCN(LightGCN):
    """LightGCN trained with BPR plus an inverse-provider-frequency weighted BPR term."""

    def __init__(self, n_buyers, n_products, emb_dim=32, n_layers=3, beta=0.1):
        super().__init__(n_buyers, n_products, emb_dim, n_layers)
        self.alpha = round(1.0 - beta, 6)
        self.beta = beta
        # set by the trainer
        self.product_seller_idx: torch.Tensor | None = None  # provider index per item row
        self.n_sellers: int = 0
        self.global_seller_cnt: torch.Tensor | None = None   # c_s over the training set
        self.seller_tau: float = 0.7                          # tau in w_s = c_s^(-tau)
        self.fairness_scale: float = 1.0                      # annealing multiplier

    def provider_loss(self, bpr_per_sample, pos_ids) -> torch.Tensor:
        """BPR re-weighted by w_s = c_s^(-tau), normalised to mean 1 within the batch."""
        seller_ids = self.product_seller_idx[pos_ids]
        w = self.global_seller_cnt[seller_ids].detach().clamp(min=1.0) ** (-self.seller_tau)
        w = w / (w.mean() + 1e-8)
        return (bpr_per_sample * w).mean()

    def bpr_loss(self, buyer_ids, pos_ids, neg_ids, edge_index):
        b_emb, p_emb = self.forward(edge_index)
        pos_scores = (b_emb[buyer_ids] * p_emb[pos_ids]).sum(dim=1)
        neg_scores = (b_emb[buyer_ids] * p_emb[neg_ids]).sum(dim=1)
        bpr_per_sample = -F.logsigmoid(pos_scores - neg_scores)
        l_rel = bpr_per_sample.mean()
        l_prov = self.provider_loss(bpr_per_sample, pos_ids)
        s = self.fairness_scale
        return (self.alpha * l_rel + s * self.beta * l_prov
                + self.ego_l2(buyer_ids, pos_ids, neg_ids))
