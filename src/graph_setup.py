import json

import pandas as pd
import torch
from torch_geometric.data import Data


NUM_PLAYERS = 4
NUM_DRAFT_TURNS = 2 * NUM_PLAYERS
BASE_NODE_FEATURES = (
    "production_wood",
    "production_brick",
    "production_ore",
    "production_sheep",
    "production_wheat",
    "port_wood",
    "port_brick",
    "port_ore",
    "port_sheep",
    "port_wheat",
    "port_three_to_one",
)
COUNTERFACTUAL_COLUMNS = {
    "board_id",
    "board_seed",
    "draft_order",
    "focal_seat",
    "continuation_policy",
    "rollouts_per_action",
    "prefix_settlements",
    "board_nodes",
    "board_edges",
    "candidate_results",
}


def _read_json_list(row, column):
    value = json.loads(row[column])
    if not isinstance(value, list):
        raise ValueError(f"{column} must contain a JSON list")
    return value


def row_to_graph(row):
    """Convert one board/turn counterfactual record into a node-scoring graph."""
    nodes = _read_json_list(row, "board_nodes")
    if not nodes:
        raise ValueError("board_nodes cannot be empty")

    node_ids = [int(node["node_id"]) for node in nodes]
    if len(set(node_ids)) != len(node_ids):
        raise ValueError("board_nodes contains duplicate node IDs")
    node_id_to_idx = {node_id: idx for idx, node_id in enumerate(node_ids)}
    n_nodes = len(nodes)

    missing_features = set(BASE_NODE_FEATURES) - set(nodes[0])
    if missing_features:
        raise ValueError(f"board_nodes is missing features: {sorted(missing_features)}")
    base_x = torch.tensor(
        [[float(node[name]) for name in BASE_NODE_FEATURES] for node in nodes],
        dtype=torch.float32,
    )

    edge_pairs = set()
    neighbors = [[] for _ in range(n_nodes)]
    for edge in _read_json_list(row, "board_edges"):
        if len(edge) != 2:
            raise ValueError(f"Invalid board edge: {edge}")
        source_id, target_id = map(int, edge)
        if source_id not in node_id_to_idx or target_id not in node_id_to_idx:
            raise ValueError(f"board_edges refers to an unknown node: {edge}")
        source, target = node_id_to_idx[source_id], node_id_to_idx[target_id]
        if source == target:
            raise ValueError(f"board_edges contains a self edge: {edge}")
        edge_pairs.add((source, target))
        edge_pairs.add((target, source))
        neighbors[source].append(target)
        neighbors[target].append(source)

    edge_index = torch.tensor(sorted(edge_pairs), dtype=torch.long).t().contiguous()
    if not edge_pairs:
        edge_index = torch.empty((2, 0), dtype=torch.long)

    draft_order = int(row["draft_order"])
    focal_seat = int(row["focal_seat"])
    if not 0 <= draft_order < NUM_DRAFT_TURNS:
        raise ValueError(f"draft_order must be between 0 and {NUM_DRAFT_TURNS - 1}")
    if not 0 <= focal_seat < NUM_PLAYERS:
        raise ValueError(f"focal_seat must be between 0 and {NUM_PLAYERS - 1}")

    prefix = sorted(
        _read_json_list(row, "prefix_settlements"),
        key=lambda placement: int(placement["order"]),
    )
    if len(prefix) != draft_order:
        raise ValueError(
            f"draft_order {draft_order} has {len(prefix)} prefix settlements"
        )

    prior_owners = torch.zeros((n_nodes, NUM_PLAYERS), dtype=torch.float32)
    occupied = torch.zeros(n_nodes, dtype=torch.bool)
    for placement in prefix:
        node_id = int(placement["node_id"])
        seat = int(placement["seat"])
        if node_id not in node_id_to_idx:
            raise ValueError(f"prefix_settlements refers to unknown node {node_id}")
        if not 0 <= seat < NUM_PLAYERS:
            raise ValueError(f"Invalid seat in prefix_settlements: {seat}")
        idx = node_id_to_idx[node_id]
        if occupied[idx]:
            raise ValueError(f"Multiple prefix settlements occupy node {node_id}")
        relative_seat = (seat - focal_seat) % NUM_PLAYERS
        prior_owners[idx, relative_seat] = 1.0
        occupied[idx] = True

    blocked = occupied.clone()
    for idx in occupied.nonzero().flatten().tolist():
        blocked[neighbors[idx]] = True

    # Draft position is context, not a decision: the value of a spot depends on
    # which pick this is, so it is given as a one-hot (the seat follows from it).
    draft_onehot = torch.zeros((n_nodes, NUM_DRAFT_TURNS), dtype=torch.float32)
    draft_onehot[:, draft_order] = 1.0

    # What each side already owns. The focal player is relative seat 0. These are
    # repeated on every node so a spot can be judged against what is still needed,
    # even when the settlements are more than one graph layer away.
    focal_nodes = prior_owners[:, 0] > 0
    opponent_nodes = prior_owners[:, 1:].sum(dim=1) > 0
    my_totals = base_x[focal_nodes].sum(dim=0)
    opponent_totals = base_x[opponent_nodes].sum(dim=0)

    # Simple summaries of the spot itself.
    production_cols = [
        i for i, name in enumerate(BASE_NODE_FEATURES) if name.startswith("production_")
    ]
    total_pips = base_x[:, production_cols].sum(dim=1, keepdim=True)
    n_resources = (base_x[:, production_cols] > 0).sum(dim=1, keepdim=True).to(torch.float32)

    x = torch.cat(
        (
            base_x,                                      # 11: spot production and ports
            prior_owners,                                # 4: owner of a taken spot, relative to focal
            blocked.to(torch.float32).unsqueeze(1),      # 1: occupied or next to a settlement
            draft_onehot,                                # 8: which pick of the draft this is
            total_pips,                                  # 1: total production of the spot
            n_resources,                                 # 1: number of distinct resources
            my_totals.expand(n_nodes, -1),               # 11: production and ports I already have
            opponent_totals.expand(n_nodes, -1),         # 11: production and ports opponents have
        ),
        dim=1,
    )

    candidate_mask = torch.zeros(n_nodes, dtype=torch.bool)
    label_mask = torch.zeros(n_nodes, dtype=torch.bool)
    y = torch.zeros(n_nodes, dtype=torch.float32)
    sample_weight = torch.zeros(n_nodes, dtype=torch.float32)
    seen_candidates = set()
    for candidate in _read_json_list(row, "candidate_results"):
        node_id = int(candidate["node_id"])
        if node_id not in node_id_to_idx:
            raise ValueError(f"candidate_results refers to unknown node {node_id}")
        if node_id in seen_candidates:
            raise ValueError(f"candidate_results duplicates node {node_id}")
        seen_candidates.add(node_id)
        idx = node_id_to_idx[node_id]
        if blocked[idx]:
            raise ValueError(f"Candidate node {node_id} is blocked by the prefix")
        candidate_mask[idx] = True

        completed = int(candidate["completed_rollouts"])
        wins = int(candidate["wins"])
        if completed < 0 or wins < 0 or wins > completed:
            raise ValueError(f"Invalid rollout counts for candidate node {node_id}")
        if completed:
            y[idx] = wins / completed
            sample_weight[idx] = completed
            label_mask[idx] = True

    if not candidate_mask.any():
        raise ValueError("candidate_results contains no legal candidate spots")

    return Data(
        x=x,
        edge_index=edge_index,
        y=y,
        candidate_mask=candidate_mask,
        label_mask=label_mask,
        sample_weight=sample_weight,
        node_ids=torch.tensor(node_ids, dtype=torch.long),
        board_id=int(row["board_id"]),
        board_seed=int(row["board_seed"]),
        draft_order=draft_order,
        continuation_policy=str(row["continuation_policy"]),
    )


def load_graphs(csv_path):
    """Load one graph per board/turn state from the counterfactual CSV."""
    frame = pd.read_csv(csv_path)
    missing_columns = COUNTERFACTUAL_COLUMNS - set(frame.columns)
    if missing_columns:
        raise ValueError(
            f"{csv_path} is missing counterfactual columns: {sorted(missing_columns)}"
        )
    if frame.empty:
        raise ValueError(f"No counterfactual states found in {csv_path}")
    if frame.duplicated(["board_id", "draft_order"]).any():
        raise ValueError(f"{csv_path} contains duplicate board/turn states")
    if frame["continuation_policy"].nunique(dropna=False) != 1:
        raise ValueError("Counterfactual data mixes continuation policies")
    if frame["rollouts_per_action"].nunique(dropna=False) != 1:
        raise ValueError("Counterfactual data mixes rollout counts")
    if frame.groupby("board_id")["board_seed"].nunique().gt(1).any():
        raise ValueError("A board_id maps to multiple board seeds")

    return [row_to_graph(row) for _, row in frame.iterrows()]
