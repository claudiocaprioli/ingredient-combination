"""
Extract ingredient-type (food category) graphs from recipe–ingredient bipartite graphs.

This script builds *ingredient-category co-occurrence graphs* for each cuisine,
starting from the recipe–ingredient bipartite graphs previously generated and saved
with `build_bipartite_from_edgelist.py`.

For each cuisine:
- Nodes = ingredient categories (e.g., "dairy", "spice", "grain").
- Weighted edges = number of recipes where two categories co-occur.
- Node attribute `counts` = fraction of recipes in which that category appears.


Input
-----
- Pickled bipartite graph dictionary:
  `post_processed_data/graph_dict_from_edgelist.pkl`

  Each entry is a `networkx.MultiGraph` with:
  - bipartite=0 nodes: recipes
  - bipartite=1 nodes: ingredients (with `category` attribute)

Output
------
- Per-cuisine GraphML files:
  `post_processed_data/graphml_food_type_nets_directory/<cuisine>.graphml`
- A pickle with all cuisine category graphs:
  `post_processed_data/nx_category_graph_dict_from_edgelist.pickle`

Graph Schema (per cuisine)
--------------------------
- Graph type: `networkx.Graph` (simple weighted graph)
- Nodes: ingredient categories
    - attributes:
        - `counts` : float, fraction of recipes in the cuisine containing at least
                     one ingredient of that category.
- Edges: weighted by the number of co-occurrences across recipes.

Notes
-----
- Intermediate `MultiGraph` objects are used to count category co-occurrences
  per recipe before aggregation.
- Edge weights in the final graph represent the *total number of recipes*
  where two categories co-occur, summed over all recipes in the cuisine.
- The script assumes that `post_processed_data/graphml_food_type_nets_directory/`
  exists; otherwise, `nx.write_graphml_lxml` will fail.

Example
-------
Run after building the bipartite graphs:

    python scripts/build_category_graphs.py

"""

import pickle
import numpy as np
import networkx as nx
import os


# ---------------------------------------------------------------------
# Load bipartite recipe–ingredient graphs
# ---------------------------------------------------------------------

graph_dict = pickle.load(
    open("post_processed_data/graph_dict_from_edgelist.pkl", "rb")
)

# Extract the unique set of ingredient categories across all cuisines
ing_categories = np.unique(
    np.hstack(
        [
            [
                d["category"]
                for n, d in graph_dict[cuisine].nodes(data=True)
                if d["bipartite"] == 1
            ]
            for cuisine in graph_dict.keys()
        ]
    )
)

# Dictionary: cuisine -> category co-occurrence graph
nx_category_graph_dict = {}

# ---------------------------------------------------------------------
# Build category co-occurrence graphs
# ---------------------------------------------------------------------

for cuisine in graph_dict.keys():
    try:
        cuisine_graph = graph_dict[cuisine]

        # Initialize category graph for this cuisine
        category_graph = nx.MultiGraph()
        category_graph.add_nodes_from(ing_categories)

        # Counter for per-category recipe presence
        counter_dict = {key: 0 for key in ing_categories}

        # Separate recipes and ingredient-category mapping
        recipes = {n for n, d in cuisine_graph.nodes(data=True) if d["bipartite"] == 0}
        ingredients = {
            n: d["category"]
            for n, d in cuisine_graph.nodes(data=True)
            if d["bipartite"] == 1
        }

        # Process each recipe: connect its ingredient categories
        for recipe in recipes:
            category_list = [
                ingredients[key] for key in list(cuisine_graph.neighbors(recipe))
            ]

            # Build a temporary multigraph for this recipe’s categories
            g = nx.MultiGraph()
            g.add_nodes_from(category_list)

            for idx in range(len(category_list)):
                node = category_list[idx]
                for n in category_list[idx + 1 :]:
                    g.add_edge(node, n)

            # Convert to weighted simple graph
            g_weighted = nx.Graph()
            for u, v, d in g.edges(data=True):
                weight = g.number_of_edges(u, v)
                g_weighted.add_edge(u, v, weight=weight)

            # Add edges (weight=1 per co-occurrence) to the cuisine category graph
            category_graph.add_weighted_edges_from(
                (node1, node2, w)
                for (node1, node2), w in zip(
                    g_weighted.edges(), [1 for _ in range(len(g_weighted.edges()))]
                )
            )

            # Update category presence counts (normalized by number of recipes)
            for cat in set(category_list):
                counter_dict[cat] += 1 / len(recipes)

        # Aggregate weighted multigraph into a simple weighted graph
        G = nx.Graph()
        G.add_nodes_from(ing_categories)
        for u, v, data in category_graph.edges(data=True):
            w = data["weight"]
            if G.has_edge(u, v):
                G[u][v]["weight"] += w
            else:
                G.add_edge(u, v, weight=w)

        # Attach per-category recipe frequency counts
        nx.set_node_attributes(G, counter_dict, "counts")

        # Store final graph
        nx_category_graph_dict[cuisine] = G

    except KeyError:
        # Skip cuisines missing expected attributes
        pass

# ---------------------------------------------------------------------
# Persist outputs: GraphML per cuisine + pickle of all graphs
# ---------------------------------------------------------------------

graphml_dir = "post_processed_data/graphml_food_type_nets_directory"
os.makedirs(graphml_dir, exist_ok=True)

for cuisine in nx_category_graph_dict.keys():
    ig_category_graph = nx_category_graph_dict[cuisine]
    nx.write_graphml_lxml(
        ig_category_graph,
        f"{graphml_dir}/{cuisine}.graphml",
    )

os.makedirs("post_processed_data", exist_ok=True)

pickle.dump(
    nx_category_graph_dict,
    open("post_processed_data/nx_category_graph_dict_from_edgelist.pickle", "wb"),
)