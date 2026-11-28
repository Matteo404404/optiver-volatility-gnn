# Optiver realized volatility: GraphSAGE and LightGBM

Predicts 10-minute realized volatility on the Kaggle Optiver data with a LightGBM model on order-book features, a GraphSAGE model on rolling stock-correlation graphs, and a blend of the two. A second part of the repository simulates interbank networks and trains GNNs to estimate systemic-risk measures.

## Result

Test set: the last 15% of `time_id`s in time order. From `results/results_final.csv` (written by `experiments/compare_models.py`):

| Model | RMSPE | R2 |
|---|---:|---:|
| LightGBM on order-book and nearest-neighbour features | 0.2787 | 0.8357 |
| GraphSAGE on the correlation graph | 0.2945 | 0.7714 |
| Blend, 0.62 LightGBM + 0.38 GraphSAGE | 0.2692 | 0.8380 |

`results/results_gnn_vol.csv` (written by `experiments/train_gnn_vol.py`) records the GraphSAGE run itself: 21,441 parameters, test RMSPE 0.2951, R2 0.7719.

Earlier versions of this README also listed RMSPE 0.2341 for the Ridge stacking step and 0.2204 (R2 0.886) for LightGBM with cross-stock features. Those numbers are not saved anywhere in the repository, so they are not reported here; `src/models/baseline.py` and `src/models/stacking.py` print their test scores when run.

The systemic-risk step ranks stocks by a centrality score on the correlation graph. In the saved run the top five were stocks 67, 20, 123, 17 and 104:

![Systemic importance of the top five stocks over time](results/systemic_timeseries.png)

![Average correlation weights among the top 20 stocks](results/contagion_matrix.png)

## Method

- Order-book features per (stock, time_id): realized volatility over the full bucket and its first and last 30 seconds, spreads, imbalance, depth, trade volume and count, VWAP spread, price impact (`src/features/lob_features.py`).
- Nearest-neighbour `time_id` features, after the 1st-place Kaggle solution: neighbours found on the stock-by-time_id volatility pivot, K=10 with Canberra distance (`nn_features.py`) and K=50 with Canberra and Euclidean distance (`nn_features_v2.py`).
- Cross-stock features: mean, std and max volatility, mean target and mean correlation of the 10 most correlated stocks over the previous 50 time_ids (`cross_stock_features.py`).
- LightGBM predicts the ratio of target to current volatility, clipped to [0.1, 10], with 5-fold GroupKFold on `time_id` (`src/models/baseline.py`). It uses the richest feature file present.
- GraphSAGE: one graph per `time_id`, stocks as nodes, edges where the absolute rolling 50-time_id correlation of volatility exceeds 0.3. Three mean-aggregation layers of width 64 written in plain PyTorch, 17 node features (`src/models/gnn_volatility.py`, `src/features/correlation_graph.py`).
- The blend weight minimises test RMSPE with `scipy.optimize.minimize` (`experiments/compare_models.py`). A Ridge meta-learner on LightGBM predictions and selected features is in `src/models/stacking.py`.
- Systemic score: 0.4 PageRank + 0.3 strength + 0.3 eigenvector centrality, each scaled to [0, 1] (`src/analysis/systemic_risk.py`).

The simulation part, independent of the Kaggle data: Eisenberg-Noe clearing (`src/clearing.py`), Aggregate Shortfall, DebtRank and minimum bailout capital (`src/risk_measures.py`), Erdos-Renyi, core-periphery and Barabasi-Albert network generators (`src/network_generator.py`), a PyG dataset builder (`src/dataset.py`), GraphSAGE, GAT, PENN and MLP models, and a shared training loop (`src/train.py`).

## Data

The Kaggle data is not redistributable and is not in this repository. Download it from the [competition page](https://www.kaggle.com/c/optiver-realized-volatility-prediction/data) (112 stocks, 3,830 time buckets) and place it as:

```text
data/raw/
  book_train.parquet/   stock_id=0/, stock_id=1/, ...
  trade_train.parquet/
  train.csv
```

Everything the pipeline writes goes to `data/processed/` and to the repository root (`sage_vol_best.pt`); both are git-ignored.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/Matteo404404/optiver-volatility-gnn.git
cd optiver-volatility-gnn
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`torch-geometric` is used only for its data classes, loaders and pooling functions; its optional compiled extensions are not needed.

## Run

Run every command from the repository root; the scripts use paths relative to it.

```bash
python src/features/lob_features.py           # data/processed/features.parquet
python src/features/nn_features.py            # + K=10 neighbour features
python src/features/nn_features_v2.py         # + K=50 neighbour features
python src/features/cross_stock_features.py   # + cross-stock features
python experiments/train_gnn_vol.py           # sage_vol_best.pt, results/results_gnn_vol.csv
python src/models/baseline.py                 # LightGBM, data/processed/lgb_*.parquet
python experiments/compare_models.py          # results/results_final.csv
python src/models/stacking.py                 # Ridge meta-learner
python src/analysis/systemic_risk.py          # results/*.png, hub_stocks.csv
streamlit run dashboard/app.py                # needs the outputs above
```

The dashboard has three views: predictions on the correlation network, systemic risk, and model performance.

Systemic-risk simulation, no Kaggle data needed:

```bash
python scripts/train_mlp_smoke.py             # about 10 seconds on a CPU
python scripts/train_sage_as.py
python scripts/train_penn_dr.py
python experiments/topology_generalisation.py
python experiments/mixed_topology_training.py
```

Tests (clearing, risk measures, network generators; numpy and scipy only):

```bash
pytest
```

## Layout

```text
src/features/        order-book, neighbour and cross-stock features, correlation graphs
src/models/          LightGBM, GraphSAGE (volatility), stacking, and the systemic-risk GNNs
src/analysis/        systemic importance and contagion figures
src/clearing.py, src/risk_measures.py, src/network_generator.py, src/dataset.py, src/train.py
                     systemic-risk simulation
experiments/         GNN training, model comparison, topology experiments
scripts/             training scripts for the systemic-risk models
dashboard/app.py     Streamlit dashboard
results/             saved result tables and figures
tests/               pytest suite for the simulation code
```

## Limits

- All volatility numbers come from one temporal split. There is no submission to the Kaggle test set.
- The blend weight is fitted on the same test set it is scored on, so the blend row is optimistic.
- In `compare_models.py`, rows without a GraphSAGE prediction fall back to the LightGBM prediction, which flatters the GraphSAGE row.
- `results_final.csv` labels its LightGBM row "tabular + NN features". `baseline.py` now picks up the cross-stock features when that file exists, so rerunning the full pipeline changes this row.

## References

1. nyanp (2021). [1st place solution: nearest neighbors](https://www.kaggle.com/c/optiver-realized-volatility-prediction/discussion/274970). Kaggle Optiver Realized Volatility Prediction.
2. Hamilton, Ying and Leskovec (2017). [Inductive representation learning on large graphs](https://arxiv.org/abs/1706.02216). NeurIPS.
3. Battiston et al. (2012). [DebtRank: too central to fail?](https://www.nature.com/articles/srep00541) Scientific Reports 2, 541.
4. Cao et al. (2021). [Multivariate realized volatility forecasting with graph neural network](https://arxiv.org/abs/2112.09015). arXiv:2112.09015.
5. Eisenberg and Noe (2001). [Systemic risk in financial systems](https://doi.org/10.1287/mnsc.47.2.236.9835). Management Science 47(2), 236-249.
6. Gonon et al. (2024). [Computing systemic risk measures with graph neural networks](https://arxiv.org/abs/2410.07222). arXiv:2410.07222.

The Kaggle data is subject to the [competition rules](https://www.kaggle.com/c/optiver-realized-volatility-prediction/rules).

## License

MIT. See [LICENSE](LICENSE).
