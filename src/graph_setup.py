import pandas as pd
import json
import torch

from torch_geometric.data import Data

def row_to_graph(row):
    """Convert a row of the DataFrame to a PyTorch Geometric Data object."""
    # Convert JSON strings to Python objects
    nodes = json.loads(row["board_nodes"])
    nodes = sorted(nodes, key=lambda n:n["node_id"])
    feature_names = [
        key for key in nodes[0]
        if key != "node_id"
    ]

    x = torch.tensor(
        [[node[name] for name in feature_names]
        for node in nodes],
        dtype=torch.float
    )

    node_id_to_idx = {node["node_id"]: idx for idx, node in enumerate(nodes)}

    edges = json.loads(row["board_edges"])
    edge_pairs = [(node_id_to_idx[a], node_id_to_idx[b]) for a, b in edges]
    edges_pairs = list(set(edge_pairs + [(b, a) for a, b in edge_pairs]))

    edge_index = torch.tensor(edges_pairs, dtype=torch.long).t().contiguous()

    winning_settlements = json.loads(row["winning_player_initial_settlements"])

    # 1 = selected by the player that won the game, 0 = not selected by the winning player
    y = torch.tensor(
        [1 if node["node_id"] in winning_settlements else 0 for node in nodes],
        dtype=torch.long
    )



    # create graph
    graph = Data(x=x, edge_index=edge_index, y=y)
    return graph


def load_graphs(csv_path):
    """Load graphs from a CSV file and return a list of PyTorch Geometric Data objects."""
    df = pd.read_csv(csv_path)
    graphs = []
    for _, row in df.iterrows():
        if pd.isna(row["winner_seat"]):
            continue  # skip rows with NaN winner_seat, shouldn't happen but just in case
        graph = row_to_graph(row)
        graph.board_id = int(row["board_id"])  # keeping ID for grouped data splitting later
        graphs.append(graph)

    return graphs