# Provider Fairness in Recommender Systems: When Is Training Better Than Re-Ranking?

Code for the ECIR 2027 short paper. It crosses two provider-fairness interventions in a 2x2 design:

| | no re-ranking | exposure-aware re-ranking |
|---|---|---|
| **standard training** (LightGCN) | Standard | +re-rank |
| **provider-aware training** | +training | Hybrid |

* `pfair/model.py`: LightGCN and provider-aware LightGCN (`L = (1-beta) L_BPR + beta L_provider`, weights `w_s = c_s^-tau`)
* `pfair/train.py`: training loop (global provider counts, tail-provider oversampling, warm-up + linear ramp, early stopping on validation NDCG@10)
* `pfair/rerank.py`: exposure-aware re-ranking with graph-based candidate expansion (merit or parity target, strength `lambda`)
* `pfair/metrics.py`: NDCG/recall@10, provider-Gini over all providers, provider coverage, normalised item-exposure entropy
* `pfair/data/`: loaders for the five datasets and the leave-one-out split
* `scripts/run_sweep.py`: trains each backbone once per seed and evaluates every `lambda` in {0, 0.5, 1.5, 3, 6, 12} (`lambda = 0` is no re-ranking)
* `scripts/make_tables.py`: every number in the paper (tables, figure points, robustness checks)

## Setup

```
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.8 (CUDA) and 2.2 (CPU/MPS).

## Data

The datasets are not redistributed. Place them under `data/raw/`:

| Dataset | Source | Expected path |
|---|---|---|
| Amazon Reviews 2023, Musical Instruments (provider = brand/store) | https://amazon-reviews-2023.github.io/ | `data/raw/amazon2023/raw/review_categories/Musical_Instruments.jsonl`, `data/raw/amazon2023/raw_meta_Musical_Instruments` |
| Book-Crossing (provider = publisher) | Ada2Fair release, https://github.com/Sherry-XLL/Ada2Fair | `data/raw/bookcrossing/Book-Crossing.{inter,item}` |
| BeerAdvocate (provider = brewer) | Ada2Fair release (as above) | `data/raw/beeradvocate/BeerAdvocate.{inter,item}` |
| Last.fm HetRec 2011 (provider = artist) | https://grouplens.org/datasets/hetrec-2011/ | `data/raw/lastfm/{user_artists,artists}.dat` |
| KuaiRec 2.0 small matrix (provider = video author) | https://kuairec.com | `data/raw/kuairec/KuaiRec 2.0/data/{small_matrix,item_daily_features}.csv` |

## Reproducing the paper

Each command trains 10 seeds; add `--device cuda` on a GPU. Runs are resumable.

```
# main factorial + lambda sweep (merit target)         -> Tables 1-2, Fig. 2
for ds in amazon bx lastfm beer kuairec; do python scripts/run_sweep.py $ds; done
python scripts/run_sweep.py lastfm_rand                 # Last.fm random hold-out check

# parity target                                         -> Tables 1-2 (P rows)
for ds in amazon bx lastfm beer kuairec; do python scripts/run_sweep.py $ds --target parity --out-root results/parity; done

# robustness: provider-term weight, oversampling exponent, wider candidate pool
for ds in amazon bx lastfm beer kuairec; do
  for b in 0.05 0.2 0.4; do python scripts/run_sweep.py $ds --backbones fair --beta $b --out-root results/beta${b/./p}; done
  for t in 0 0.5;        do python scripts/run_sweep.py $ds --backbones fair --os-tau $t --out-root results/os${t/./p}; done
done
for ds in amazon bx; do python scripts/run_sweep.py $ds --pool-n 500 --graph-k 64 --out-root results/pool; done

python scripts/make_tables.py --root results
```

Fixed settings (all datasets): 32-dimensional embeddings, 3 layers, Adam (lr 1e-3), beta = 0.1,
tau = 0.7, oversampling exponent 0.3, 20-epoch warm-up + 20-epoch ramp, top-10 lists, candidate
pool N = 200, 16-nearest-neighbour item graph, factorial lambda = 1.5. KuaiRec training is capped
at 300,000 interactions per seed.

## Trained models

`--save-models DIR` stores each trained backbone as `DIR/<dataset>/<prefix>_<backbone>_s<seed>.pt`
(embedding tables plus the user/item id order). Load with
`torch.load(path)["state_dict"]` into `pfair.model.LightGCN` / `ProviderAwareLightGCN` of the same size.
