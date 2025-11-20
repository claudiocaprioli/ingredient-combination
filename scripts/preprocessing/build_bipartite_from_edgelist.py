"""
Build cuisine-specific recipe–ingredient bipartite graphs from an edgelist.

This script parses a semicolon-separated raw data file (`raw_data/edgelist.csv`)
and constructs, for each cuisine, a NetworkX MultiGraph where:
- One partition contains recipe nodes (identified by integer `recipe_id`).
- The other partition contains ingredient nodes (identified by ingredient string).
- An undirected edge connects a recipe to each of its ingredients.

Each cuisine graph is saved to GraphML, and all cuisine graphs are also saved
together as a single pickled Python dictionary.

Context
-------
This script accompanies the codebase for the paper to appear in *npj Science of Food*.
It is intended to be deterministic and dependency-light. **Do not modify behavior**
unless you also update the documentation.

Input
-----
- `raw_data/edgelist.csv` (semicolon-separated, with a header row)
  Expected column order per row:
    1. recipe `id` (int)
    2. `ingredient` (str)
    3. `cuisine` (str)
    4. `category` (ingredient type, str)

Output
------
- Per-cuisine GraphML files:
  `post_processed_data/graphml_food_nets_directory/<cuisine>.graphml`
- A pickle with all cuisine graphs:
  `post_processed_data/graph_dict_from_edgelist.pkl`

Graph Schema
------------
- Graph type: `networkx.MultiGraph` (allows multiple parallel edges if present in data)
- Partitions (bipartite):
    - Recipes: `bipartite=0`, node id is the integer recipe_id
        - node attributes: `bipartite`, `cuisine`
    - Ingredients: `bipartite=1`, node id is the ingredient string
        - node attributes: `bipartite`, `name` (ingredient string), `category` (ingredient type)

Notes
-----
- This script reads with `csv.reader` and then manually splits each line by `";"`.
  The delimiter choice matches the current raw file format.
- The output directory `post_processed_data/graphml_food_nets_directory/` must exist
  before running, otherwise `nx.write_graphml_lxml` will raise an error.
- Imports `igraph` and `networkx.algorithms.bipartite` are kept to mirror the original
  environment, although they are not directly used below.

Example
-------
Run from the project root after placing `raw_data/edgelist.csv`:

    python scripts/build_bipartite_from_edgelist.py

License
-------
Copyright (c) <year>, <authors>.
This file is distributed under the terms specified in the repository LICENSE.

"""

import pickle
import os
import csv
import networkx as nx
from collections import defaultdict


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

# Location of the raw input data directory.
data_loc = "raw_data"

# Initialize a dictionary keyed by cuisine -> NetworkX MultiGraph.
# Using defaultdict with nx.MultiGraph as the factory ensures a new empty
# MultiGraph is created upon first access for a missing cuisine key.
nx_graph_dict = defaultdict(nx.MultiGraph)

# ---------------------------------------------------------------------
# Ingest raw edgelist and build bipartite graphs per cuisine
# ---------------------------------------------------------------------

# Read recipe–ingredient edges from the semicolon-separated CSV.
with open(os.path.join(data_loc, "edgelist.csv"), "r") as f:
    reader = csv.reader(f)
    next(reader)  # skip header

    for line in reader:
        # The file is semicolon-separated; we split explicitly.
        split_line = line[0].split(";")
        recipe_id = int(split_line[0])
        ingredient = split_line[1]
        cuisine = split_line[2]
        ing_type = split_line[3]

        # If this is the first time we see the cuisine, create its graph and
        # add the current nodes/edge. Otherwise, ensure nodes exist and add edge.
        if cuisine not in nx_graph_dict.keys():
            nx_graph_dict[cuisine] = nx.MultiGraph()

            # Add recipe node with attributes: bipartite partition and cuisine.
            nx_graph_dict[cuisine].add_node(
                recipe_id, bipartite=0, cuisine=cuisine
            )

            # Add ingredient node with attributes: bipartite partition, display name, and category.
            nx_graph_dict[cuisine].add_node(
                ingredient, bipartite=1, name=ingredient, category=ing_type
            )

            # Connect recipe and ingredient with an edge.
            nx_graph_dict[cuisine].add_edge(recipe_id, ingredient)

        else:
            # Ensure the recipe node exists (idempotent).
            if not nx_graph_dict[cuisine].has_node(recipe_id):
                nx_graph_dict[cuisine].add_node(
                    recipe_id, bipartite=0, cuisine=cuisine
                )

            # Ensure the ingredient node exists (idempotent).
            if not nx_graph_dict[cuisine].has_node(ingredient):
                nx_graph_dict[cuisine].add_node(
                    ingredient, bipartite=1, name=ingredient, category=ing_type
                )

            # Connect recipe and ingredient with an edge.
            nx_graph_dict[cuisine].add_edge(recipe_id, ingredient)

# ---------------------------------------------------------------------
# Persist outputs: one GraphML per cuisine, plus a pickle with all graphs
# ---------------------------------------------------------------------

# Ensure output directories exist
graphml_dir = "post_processed_data/graphml_food_nets_directory"
os.makedirs(graphml_dir, exist_ok=True)

pickle_dir = "post_processed_data"
os.makedirs(pickle_dir, exist_ok=True)

for cuisine in nx_graph_dict.keys():
    graph = nx_graph_dict[cuisine]
    # Writes a GraphML file named after the cuisine.
    nx.write_graphml_lxml(
        graph, f"{graphml_dir}/{cuisine}.graphml"
    )

# Save the full dictionary of graphs for convenient re-use.
pickle.dump(nx_graph_dict, open(f"{pickle_dir}/graph_dict_from_edgelist.pkl", "wb"))