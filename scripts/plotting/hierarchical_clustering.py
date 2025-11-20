"""
Hierarchical clustering of cuisines from ingredient-type (category) graphs,
with dendrogram and a cluster-colored world map.

What this script does
---------------------
1) Load per-cuisine ingredient-type graphs (category co-occurrence networks).
2) Normalize each graph’s edge weights to sum to 1 (per cuisine).
3) Convert each graph to its weighted adjacency matrix and flatten the *upper
   triangle* (including diagonal) as a feature vector.
4) Run hierarchical clustering (Jensen–Shannon distance, average linkage)
   with optimal leaf ordering.
5) Plot a dendrogram with cluster-colored links.
6) Color countries on a choropleth map by their cuisine’s dendrogram color.

Inputs
------
- post_processed_data/nx_category_graph_dict_from_edgelist.pickle
    Dict: cuisine -> NetworkX Graph with edge attribute 'weight'
- data/country_and_codes_CulinaryDB.json
    Mapping: country -> [ISO3, PrettyCuisineName] used to color a Plotly map

Outputs
-------
- figures/clustering/adjacency_matrix_<distance_metric>_<linkage_method>.svg
- figures/clustering/adjacency_matrix_<distance_metric>_<linkage_method>_map.svg

Notes
-----
- Excludes cuisines: 'misc_central_american', 'misc_dutch', 'misc_belgian'
"""

import os
import pickle
import json
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage
from scipy.cluster import hierarchy
import plotly.express as px


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def normalize_weights(graph):
    """
    Normalize edge weights so their sum is 1 (in-place) for the given graph.

    Parameters
    ----------
    graph : networkx.Graph
        Graph whose edges have a 'weight' attribute.
    """
    total_weight = sum(weight for _, _, weight in graph.edges.data("weight"))
    for u, v, data in graph.edges(data=True):
        data["weight"] /= total_weight


# ---------------------------------------------------------------------
# Load graphs (repo-friendly path) and filter cuisines
# ---------------------------------------------------------------------
# Original path (for reference): '../../../../postprocessed_data_new/category_graph_dict_from_edgelist.pickle'
categ_graph_dict = pickle.load(
    open("post_processed_data/nx_category_graph_dict_from_edgelist.pickle", "rb")
)

# Cuisines to discard
exclude_list = ["misc_central_american", "misc_dutch", "misc_belgian"]
weighted_graph_dict = {key: val for key, val in categ_graph_dict.items() if key not in exclude_list}

# ---------------------------------------------------------------------
# Build feature matrix: flatten adjacency upper triangles
# ---------------------------------------------------------------------
weight_list_matrix = []
cuisine_names = []

for cuisine, weighted_graph in weighted_graph_dict.items():
    # Normalize weights within each cuisine graph
    normalize_weights(weighted_graph)

    # Weighted adjacency matrix
    adjacency_matrix = nx.adjacency_matrix(weighted_graph, weight="weight").toarray()

    # Upper triangle (including diagonal) as feature vector
    weight_list = np.triu(adjacency_matrix).flatten()

    weight_list_matrix.append(weight_list)
    cuisine_names.append(cuisine.replace("_", " ").title())

# Feature matrix as DataFrame
weight_list_df = pd.DataFrame(weight_list_matrix, index=cuisine_names)

# ---------------------------------------------------------------------
# Hierarchical clustering
# ---------------------------------------------------------------------
linkage_method = "average"
distance_metric = "jensenshannon"

# Optimal ordering for prettier dendrogram
dendro = linkage(weight_list_df, method=linkage_method, metric=distance_metric, optimal_ordering=True)

# ---------------------------------------------------------------------
# Dendrogram (cluster-colored links)
# ---------------------------------------------------------------------
cut_at = 0.21
labels = weight_list_df.index

# Keep palette/remapping for parity with the original code
# (color_remapping_dict kept for reference; not used directly)
color_remapping_dict = {
    "#A6CEE3": "#A6CEE3",
    "#1F78B4": "#1F78B4",
    "#FB9A99": "#ffff99",
    "#33A02C": "#33A02C",
    "#FDBF6F": "#ff7f00",
    "#E31A1C": "#E31A1C",
    "#B2DF8A": "#B2DF8A",
    "grey": "grey",
}
remapped_palette = ["#a6cee3", "#33a02c", "#b2df8a", "#fdbf6f", "#ff7f00"]
hierarchy.set_link_color_palette(remapped_palette)

os.makedirs("figures/clustering", exist_ok=True)

fig = plt.figure(figsize=(3.5, 5.5), facecolor="white", dpi=150)
dn = hierarchy.dendrogram(
    dendro,
    orientation="left",
    labels=labels,
    color_threshold=cut_at,
    above_threshold_color="grey",
)
plt.savefig(
    f"figures/clustering/adjacency_matrix_{distance_metric}_{linkage_method}.svg",
    bbox_inches="tight",
)

# Optional: cluster membership per color (kept as in original code)
cluster_idxs = {}
for c, ivl in zip(dn["leaves_color_list"], dn["ivl"]):
    if c not in cluster_idxs:
        cluster_idxs[c] = [ivl]
    else:
        cluster_idxs[c].append(ivl)

# ---------------------------------------------------------------------
# Choropleth world map colored by dendrogram cluster colors
# ---------------------------------------------------------------------
# Original path (for reference): '../country_and_codes_CulinaryDB.json'
with open("data/country_and_codes_CulinaryDB.json", "r") as file:
    country_and_codes = json.load(file)

label_list = list(dn.values())[-4]  # ordered labels in dendrogram
hex_codes = list(dn.values())[-1]   # corresponding link colors
color_mapping_dict = dict(zip(label_list, hex_codes))

country_list, code_list, cuisine_list = [], [], []
for key, value in country_and_codes.items():
    # value format assumed: [ISO3, PrettyCuisineName]
    if value[1] in labels:
        country_list.append(key)
        code_list.append(value[0])
        cuisine_list.append(value[1])

df = pd.DataFrame({"country": country_list, "iso_code": code_list, "cuisine": cuisine_list})
df["color"] = df["cuisine"].apply(lambda x: color_mapping_dict.get(x))
df["cuisine_categorical"] = pd.Categorical(df["cuisine"], categories=label_list, ordered=True)
df.sort_values("cuisine_categorical", inplace=True)

fig_map = px.choropleth(
    locations=df["iso_code"],
    color=df["cuisine"],
    hover_name=df["country"],
    color_discrete_map=color_mapping_dict,
)
fig_map.update_layout(showlegend=False, autosize=False, margin={"l": 0, "r": 0, "t": 0, "b": 0}, height=350)
fig_map.write_image(
    f"figures/clustering/adjacency_matrix_{distance_metric}_{linkage_method}_map.svg",
    scale=3,
)
fig_map.show()