"""
Generate Maximum Spanning Trees (MSTs) from ingredient-type (category) graphs.

This script:
1) Loads per-cuisine category co-occurrence graphs (type graphs).
2) Normalizes edge weights within each graph so they sum to 1.
3) Computes the Maximum Spanning Tree (MST) for each cuisine graph.
4) Saves a dictionary {cuisine: MST graph} to disk.

Inputs
------
- post_processed_data/nx_category_graph_dict_from_edgelist.pickle
    Dict: cuisine -> NetworkX weighted Graph (edge attribute 'weight').

Outputs
-------
- post_processed_data/max_spanning_tree_dict.pickle
    Dict: cuisine -> NetworkX Graph (MST).

Notes
-----
- Behavior preserved except:
  * Removed Minimum Spanning Tree generation as requested.
  * Removed unused imports.
  * Paths updated to repo-friendly locations.
"""

import os
import pickle
import networkx as nx


# ---------------------------------------------------------------------
# Helper: normalize weights in-place so total edge weight = 1 per graph
# ---------------------------------------------------------------------
def normalize_weights(graph: nx.Graph) -> None:
    total_weight = sum(weight for _, _, weight in graph.edges.data("weight"))
    for u, v, data in graph.edges(data=True):
        data["weight"] /= total_weight


# ---------------------------------------------------------------------
# Load category graphs
# ---------------------------------------------------------------------
input_path = "post_processed_data/nx_category_graph_dict_from_edgelist.pickle"
with open(input_path, "rb") as f:
    category_graph_dict = pickle.load(f)

# ---------------------------------------------------------------------
# Build MSTs per cuisine
# ---------------------------------------------------------------------
max_span_tree_dict = {}

for cuisine, graph in category_graph_dict.items():
    # Normalize weights before computing MST
    normalize_weights(graph)

    # Compute Maximum Spanning Tree using edge attribute 'weight'
    max_spanning_tree = nx.maximum_spanning_tree(graph, algorithm="kruskal", weight="weight")
    max_span_tree_dict[cuisine] = max_spanning_tree

# ---------------------------------------------------------------------
# Save results
# ---------------------------------------------------------------------
os.makedirs("post_processed_data", exist_ok=True)
with open("post_processed_data/max_spanning_tree_dict.pickle", "wb") as f:
    pickle.dump(max_span_tree_dict, f)