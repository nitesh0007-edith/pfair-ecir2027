"""Train a backbone once per (dataset, backbone, seed) and evaluate the re-ranker at every lambda.

backbone standard = LightGCN               (configurations Standard / +re-rank)
backbone fair     = provider-aware LightGCN (configurations +training / Hybrid)
lambda 0          = no re-ranking (the backbone's own top-K); lambda 1.5 = factorial setting

Writes <out-root>/<dataset>/<prefix>_<backbone>_lam<l>_s<seed>.json (+ .exposure.json with the
item-exposure counts). Resumable: a (backbone, seed) is skipped when all its lambda files exist.

    python scripts/run_sweep.py lastfm --device cuda
    python scripts/run_sweep.py bx --target parity --out-root results/parity --device cuda
    python scripts/run_sweep.py beer --backbones fair --beta 0.2 --out-root results/beta0p2
    python scripts/run_sweep.py amazon --backbones fair --os-tau 0 --out-root results/os0
    python scripts/run_sweep.py amazon --pool-n 500 --graph-k 64 --out-root results/pool
    python scripts/run_sweep.py lastfm --save-models models/   # also store trained backbones
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch

from pfair.data.amazon import load_amazon_2023
from pfair.data.kuairec import load_kuairec
from pfair.data.lastfm import load_lastfm
from pfair.data.recbole import load_beeradvocate, load_bookcrossing
from pfair.data.split import leave_one_out_split
from pfair.metrics import (item_exposure_counts, ndcg_at_k, normalized_entropy,
                           provider_gini_all, recall_at_k, seller_exposure_gini)
from pfair.model import LightGCN, ProviderAwareLightGCN
from pfair.rerank import ExposureReranker
from pfair.train import Trainer

SEEDS = [42, 7, 123, 17, 99, 31, 55, 88, 13, 200]
LAMBDAS = [0.0, 0.5, 1.5, 3.0, 6.0, 12.0]
EVAL_K = 10
# Provider-aware training schedule (Sect. 4, Implementation); fixed for every dataset.
FAIR_TRAIN = {"seller_tau": 0.7, "fairness_warmup_epochs": 20, "fairness_ramp_epochs": 20,
              "grad_clip": 1.0}


def load_lastfm_random_holdout():
    """Last.fm with the synthetic least-played-last order replaced by a random per-user order."""
    data = load_lastfm("data/raw/lastfm", min_count=1, core=5, seed=42)
    inter = data["interactions"].copy()
    rng = np.random.default_rng(2027)
    inter["timestamp"] = rng.permutation(len(inter))
    data["interactions"] = inter
    return data


DATASETS = {
    "amazon": {"loader": lambda: load_amazon_2023(
                   "data/raw/amazon2023/raw/review_categories/Musical_Instruments.jsonl",
                   "data/raw/amazon2023/raw_meta_Musical_Instruments",
                   seed=42, year_cutoff=2022, core=5),
               "epochs": 200, "batch": 512, "prefix": "amz"},
    "bx": {"loader": load_bookcrossing, "epochs": 200, "batch": 1024, "prefix": "bx"},
    "lastfm": {"loader": lambda: load_lastfm("data/raw/lastfm", min_count=1, core=5, seed=42),
               "epochs": 200, "batch": 1024, "prefix": "lfm"},
    "lastfm_rand": {"loader": load_lastfm_random_holdout, "epochs": 200, "batch": 1024,
                    "prefix": "lfmr"},
    "beer": {"loader": load_beeradvocate, "epochs": 100, "batch": 4096, "prefix": "beer"},
    "kuairec": {"loader": lambda: load_kuairec("data/raw/kuairec/KuaiRec 2.0/data",
                                               pos_threshold=1.0, core=5, seed=42),
                "epochs": 100, "batch": 1024, "prefix": "kuai", "max_train": 300_000},
}


def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(rr, train_df, test_df, products_df, n_providers):
    pf = train_df[train_df["event_type"] == "purchased"]
    histories = pf.groupby("buyer_id")["product_id"].apply(set).to_dict()
    p2s = dict(zip(products_df["product_id"], products_df["seller_id"]))
    test_gts = test_df.groupby("buyer_id")["product_id"].apply(set).to_dict()
    buyers = [b for b in test_gts if b in rr.buyer_idx]
    recs = rr.recommend_all(buyers, EVAL_K, histories)
    exposure = {str(k): int(v) for k, v in item_exposure_counts(recs).items()}
    p2s_str = {str(k): v for k, v in p2s.items()}
    prov_exp = {}
    for pid, c in exposure.items():
        s = p2s_str.get(pid)
        if s is not None:
            prov_exp[s] = prov_exp.get(s, 0) + c
    metrics = {
        "ndcg10": float(np.mean([ndcg_at_k(recs.get(b, []), test_gts[b], EVAL_K) for b in buyers])),
        "recall10": float(np.mean([recall_at_k(recs.get(b, []), test_gts[b], EVAL_K) for b in buyers])),
        "seller_gini": float(seller_exposure_gini(recs, p2s)),            # over exposed providers
        "provider_gini_all": provider_gini_all(prov_exp, n_providers),      # over ALL providers
        "norm_entropy": float(normalized_entropy(recs, len(products_df))),
        "provider_coverage": len(prov_exp) / n_providers,
    }
    return metrics, exposure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=list(DATASETS))
    ap.add_argument("--seeds", type=str, default=None)
    ap.add_argument("--backbones", type=str, default="standard,fair")
    ap.add_argument("--target", type=str, default="merit", choices=["merit", "parity"])
    ap.add_argument("--beta", type=float, default=0.10, help="provider-term weight")
    ap.add_argument("--os-tau", type=float, default=0.3, help="tail-oversampling exponent (0 = off)")
    ap.add_argument("--pool-n", type=int, default=200)
    ap.add_argument("--graph-k", type=int, default=16)
    ap.add_argument("--out-root", type=str, default="results/lambda_sweep")
    ap.add_argument("--save-models", type=str, default=None, help="directory for trained backbones")
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps", "cuda", "auto"])
    args = ap.parse_args()

    ds = DATASETS[args.dataset]
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else SEEDS
    out_dir = Path(args.out_root) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(42)
    data = ds["loader"]()
    interactions, products_df = data["interactions"], data["products"]
    n_providers = int(data["sellers"].shape[0])
    p2s = dict(zip(products_df["product_id"], products_df["seller_id"]))
    si_counts = products_df.groupby("seller_id").size().to_dict()
    print(f"{args.dataset}: users={interactions['buyer_id'].nunique()} items={len(products_df)} "
          f"providers={n_providers} interactions={len(interactions):,}", flush=True)

    for backbone in args.backbones.split(","):
        for seed in seeds:
            tag = lambda l: f"{ds['prefix']}_{backbone}_lam{f'{l:g}'.replace('.', 'p')}_s{seed}"
            paths = {l: out_dir / f"{tag(l)}.json" for l in LAMBDAS}
            if all(p.exists() for p in paths.values()):
                continue

            set_seed(seed)
            train_df, val_df, test_df = leave_one_out_split(interactions, seed=seed)
            train_purch = train_df[train_df["event_type"] == "purchased"]
            mt = ds.get("max_train")
            if mt and len(train_purch) > mt:  # KuaiRec: cap training interactions per seed
                idx = np.random.default_rng(seed).choice(len(train_purch), mt, replace=False)
                train_purch = train_purch.iloc[idx].reset_index(drop=True)
            n_b, n_p = train_purch["buyer_id"].nunique(), train_purch["product_id"].nunique()

            t0 = time.time()
            if backbone == "fair":
                model = ProviderAwareLightGCN(n_b, n_p, emb_dim=32, n_layers=3, beta=args.beta)
                extra = {**FAIR_TRAIN, "tail_oversample_tau": args.os_tau}
            else:
                model = LightGCN(n_b, n_p, emb_dim=32, n_layers=3)
                extra = {}
            Trainer(model, train_purch, val_df,
                    {"epochs": ds["epochs"], "lr": 1e-3, "batch_size": ds["batch"], "seed": seed,
                     "top_k": EVAL_K, "device": args.device, **extra},
                    products_df=products_df if backbone == "fair" else None).fit()
            train_s = time.time() - t0

            dev = torch.device(args.device if args.device != "auto" else
                               ("cuda" if torch.cuda.is_available() else "cpu"))
            src = torch.tensor([model.buyer_idx[b] for b in train_purch["buyer_id"]], dtype=torch.long)
            dst = torch.tensor([model.product_idx[p] for p in train_purch["product_id"]], dtype=torch.long)
            model.cache_final_embeddings(torch.stack([src, dst]).to(dev))
            model._final_p_emb = model._final_p_emb.cpu()
            model._final_b_emb = model._final_b_emb.cpu()

            if args.save_models:
                mdir = Path(args.save_models) / args.dataset
                mdir.mkdir(parents=True, exist_ok=True)
                torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                            "user_ids": sorted(model.buyer_idx, key=model.buyer_idx.get),
                            "item_ids": sorted(model.product_idx, key=model.product_idx.get),
                            "backbone": backbone, "seed": seed, "beta": args.beta,
                            "os_tau": args.os_tau},
                           mdir / f"{ds['prefix']}_{backbone}_s{seed}.pt")

            target = "uniform" if args.target == "parity" else "merit"
            rr = ExposureReranker(model, p2s, si_counts, slack=1.5, pool_n=args.pool_n,
                                  graph_k=args.graph_k, target_mode=target).setup(products_df)
            for lam in LAMBDAS:
                if paths[lam].exists():
                    continue
                rr.slack = lam
                metrics, exposure = evaluate(rr, train_df, test_df, products_df, n_providers)
                metrics["train_s"] = round(train_s, 1)
                rec = {"run_id": paths[lam].stem, "dataset": args.dataset, "backbone": backbone,
                       "lambda": lam, "seed": seed, "target": args.target, "beta": args.beta,
                       "os_tau": args.os_tau, "metrics": metrics}
                json.dump(rec, open(paths[lam], "w"), indent=2)
                json.dump(exposure, open(paths[lam].with_suffix(".exposure.json"), "w"))
                print(f"{args.dataset} {backbone} s={seed} lam={lam:g} | NDCG={metrics['ndcg10']:.4f} "
                      f"pGini(all)={metrics['provider_gini_all']:.4f} Cov={metrics['provider_coverage']:.3f}",
                      flush=True)


if __name__ == "__main__":
    main()
