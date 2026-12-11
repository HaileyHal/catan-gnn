# catan-gnn

This project uses a graph neural network to predict the relative win
probability of an initial settlement spot in the board game *Settlers of
Catan*. The model is trained on simulated counterfactual games generated with
[Catanatron](https://github.com/bcollazo/catanatron).

Each board is represented as a graph: intersections are nodes, adjacent
intersections are connected by edges, and node features include local
production, ports, nearby settlements, the current draft position, and
summaries of the focal and opponent players' existing holdings. A GraphSAGE
architecture scores every legal node, and the sigmoid targets represent
observed win rates from forced-placement rollouts.

> **Scope:** This is a research/reproduction project, not a guarantee of
> optimal Catan strategy. The saved results use depth-2 AlphaBeta continuation
> players, so they reflect that policy and a specific set of simulated boards.

## Repository layout

- [`src/data_preparation.ipynb`](src/data_preparation.ipynb) generates
  counterfactual game outcomes from Catan boards.
- [`src/catan_dataset/alphabeta_games.csv`](src/catan_dataset/alphabeta_games.csv)
  contains the 978 board IDs and board seeds used by the reported experiment.
- [`src/catan_dataset/alphabeta_counterfactual.csv`](src/catan_dataset/alphabeta_counterfactual.csv)
  contains 7,821 board/draft-turn states and 323,206 forced-placement
  rollouts.
- [`src/graph_setup.py`](src/graph_setup.py) validates the counterfactual CSV
  and converts each board/draft-turn state into a PyTorch Geometric graph.
- [`src/model.ipynb`](src/model.ipynb) loads the graphs, performs grouped
  cross-validation and final training, and evaluates recommendations.

## Included data

The data represents the first eight initial-draft decisions (two settlements
per player across four players). For each legal spot in a board/draft state,
the spot is forced for the focal player and the rest of the game is played by
depth-2 pruned AlphaBeta players. One rollout is included for each candidate
spot.

The primary counterfactual columns are:

| Column | Description |
| --- | --- |
| `board_id`, `board_seed` | Board identity and reproducible Catanatron seed |
| `draft_order` | Initial-draft position, from 0 through 7 |
| `focal_seat`, `focal_color` | Player receiving the forced placement |
| `continuation_policy` | Policy used after forcing the candidate spot |
| `prefix_settlements` | Settlements already placed before this draft position |
| `board_nodes`, `board_edges` | Graph structure and per-node features |
| `candidate_results` | Completed rollouts and wins for each legal spot |

## Environment setup

Python 3.11 or newer is required. A virtual environment is recommended.

```bash
git clone https://github.com/HaileyHal/catan-gnn.git
cd catan-gnn

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install \
  "catanatron==3.2.1" \
  pandas numpy torch torch-geometric jupyter
```

The notebooks detect CUDA automatically and otherwise use CPU. CUDA, if
available, can substantially speed up model training and is expected to be
more important for a full rerun of the graph evaluations.

## Reproduce the model experiment

The included CSV is sufficient for a complete model rerun. Start Jupyter from
the repository root:

```bash
cd src
jupyter lab
```

Open [`src/model.ipynb`](src/model.ipynb) and run all cells.

The notebook:

1. Loads and validates `catan_dataset/alphabeta_counterfactual.csv`.
2. Splits the 978 boards into 781 development boards and 197 locked test
   boards using a SHA-256 deterministic hash with random seed `42`.
3. Runs board-grouped five-fold cross-validation. Development boards are
   never mixed across training and validation folds.
4. Tunes a small set of GraphSAGE configurations using inner validation
   splits and early stopping.
5. Builds an ensemble from the five cross-validation fold models.
6. Evaluates log loss on the locked test boards.
7. Plays 1,576 paired held-out games: for each test-board/draft state, one
   game forces the model's top spot and a paired game lets AlphaBeta choose.

The saved notebook output reports:

- 7,821 board/draft states
- 323,206 labeled candidate spots
- 48 input features per node
- A locked-test ensemble log loss of `0.2143`, versus `0.2563` for the
  constant baseline
- A focal-player paired win rate of `26.6%` for the model recommendation versus
  `24.6%` for the AlphaBeta choice

These values are tied to the included data, seed, model configuration, and
evaluation procedure. Re-executing the notebook may differ if package versions
or hardware-dependent floating-point behavior change.

## Regenerate the counterfactual dataset

Open [`src/data_preparation.ipynb`](src/data_preparation.ipynb), run the setup
and function-definition cells, then run the final generation cell. The
generator:

- reads `catan_dataset/alphabeta_games.csv`;
- uses the 978 listed board seeds;
- considers all eight initial draft positions;
- forces every legal settlement spot;
- completes each rollout with depth-2 pruned AlphaBeta players; and
- writes `catan_dataset/alphabeta_counterfactual.csv`.

Generation is resumable. Existing completed board/draft states are skipped
when the generator is rerun, and unfinished states are recomputed. The full
978-board run involves approximately 323,000 full games and can take several
hours, depending on CPU count.

For a faster smoke test, reduce `board_limit` in the final generation call,
for example:

```python
counterfactual_path = generate_alpha_beta_counterfactuals(
    board_limit=10,
    rollouts_per_action=1,
    decision_orders=range(8),
    out_path="catan_dataset/alphabeta_counterfactual_smoke.csv",
)
```

Use a separate output file when testing different rollout counts or
continuation policies. The notebook validates that continuation policy and
rollout settings are not mixed with existing rows.

## Data and graph notes

- Graphs contain all 54 Catan intersection nodes for board features.
- Settlements already placed in the prefix occupy nodes and block adjacent
  candidate nodes.
- Draft position is represented as one-hot context.
- Prior owners are normalized relative to the focal player.
- Candidate labels are fractional win rates (`wins / completed_rollouts`).
- Completed rollouts are used as sample weights during training.
- Board IDs, rather than individual graphs, define cross-validation and test
  partitions to prevent leakage.

## License

See [`LICENSE`](LICENSE).
