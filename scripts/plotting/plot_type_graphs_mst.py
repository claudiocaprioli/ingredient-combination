"""
Plot Maximum Spanning Trees (MSTs) of ingredient-type graphs per cuisine.

This script loads:
1) The recipe–ingredient bipartite graphs (for category frequency sizing).
2) A precomputed dictionary of per-cuisine Maximum Spanning Trees (MSTs)
   of ingredient-type co-occurrence graphs.

For each cuisine, it:
- Computes node sizes from category frequencies across recipes.
- Draws the MST with category-colored nodes and weighted edges.
- Places category SVG icons near nodes along incident edges.
- Saves an SVG figure per cuisine.


Inputs
------
- post_processed_data/graph_dict_from_edgelist.pkl
    A dict: cuisine -> NetworkX MultiGraph (bipartite), with ingredients (bipartite=1)
    carrying node attribute 'category'.
- post_processed_data/max_spanning_tree_dict.pickle
    A dict: cuisine -> NetworkX Graph (MST) with edge attribute 'weight'.
- figures/category_symbols/<Category>.svg
    SVG icon for each ingredient category key listed in `color_dict`.

Outputs
-------
- figures/type_graphs/max_spanning_trees/<cuisine>.svg

Notes
-----
- The MST positions are generated using graphviz 'twopi' layout via pygraphviz.
- Node sizes are proportional to per-category frequency across all recipes
  in the corresponding cuisine bipartite graph.
- Ensure the output directory exists before running this script.
"""

import os
import io
import pickle
import pygraphviz as pgv  # required for 'twopi' layout through networkx-agraph
import cairosvg
import seaborn as sns  # kept for environment parity, not used directly
import networkx as nx
import numpy as np
from matplotlib import pyplot as plt
from adjustText import adjust_text  # kept for environment parity, not used directly
from matplotlib.textpath import TextToPath  # kept for environment parity, not used directly
from matplotlib.text import Text  # kept for environment parity, not used directly
from matplotlib.patheffects import withStroke  # kept for environment parity, not used directly
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from svg.path import parse_path  # kept for environment parity, not used directly
from matplotlib.bezier import BezierSegment  # kept for environment parity, not used directly

# ---------------------------------------------------------------------
# Visualization palette: category -> color
# ---------------------------------------------------------------------
color_dict = {
    "Fish": "#1F78B4",
    "Meat": "#c44240",
    "Legume": "#E6AB02",
    "Seafood": "#A6CEE3",
    "Fruit": "#f97306",
    "Cereal": "#FDBF6F",
    "Vegetable": "#33A02C",
    "Herb": "#B2Df8A",
    "Fungus": "#BA9E88",
    "Plant": "#1B9E77",
    "Bakery": "#FFFF99",
    "Maize": "#F4D054",
    "Flower": "#fe86a4",
    "Nuts & Seed": "#645403",
    "Beverage Alcoholic": "#8c0034",
    "Beverage": "#CAB2D6",
    "Additive": "#d3d3d3",
    "Essential Oil": "#677A04",
    "Spice": "#C49C94",
    "Dairy": "#FFF39A",
}

# ---------------------------------------------------------------------
# Icon directory (repo-friendly path). One SVG per category name key above.
# ---------------------------------------------------------------------
svg_directory = "figures/category_symbols/"

# Preload SVG file paths for categories
category_svg_dict = {}
for category in color_dict.keys():
    svg_file_path = os.path.join(svg_directory, f"{category}.svg")
    if os.path.exists(svg_file_path):
        category_svg_dict[category] = svg_file_path

# ---------------------------------------------------------------------
# Load data (repo-friendly paths)
# ---------------------------------------------------------------------
# Bipartite cuisine graphs (recipes ↔ ingredients with 'category' on ingredients)
graph_dict = pickle.load(open("post_processed_data/graph_dict_from_edgelist.pkl", "rb"))

# Precomputed MSTs of ingredient-type graphs
max_span_tree_dict = pickle.load(open("post_processed_data/max_spanning_tree_dict.pickle", "rb"))

# Collect the set of all ingredient categories across cuisines
ing_categories = np.unique(
    np.hstack(
        [
            [d["category"] for n, d in graph_dict[cuisine].nodes(data=True) if d["bipartite"] == 1]
            for cuisine in graph_dict.keys()
        ]
    )
)
nx_category_graph_dict = {}

# ---------------------------------------------------------------------
# Plot per-cuisine MSTs
# ---------------------------------------------------------------------
for cuisine in graph_dict.keys():
    fig, ax = plt.subplots(figsize=(15, 15))

    max_span_tree = max_span_tree_dict[cuisine]
    cuisine_graph = graph_dict[cuisine]

    # Count category occurrences across recipes (for node sizing)
    counter_dict = {key: 0 for key in ing_categories}

    recipes = {n for n, d in cuisine_graph.nodes(data=True) if d["bipartite"] == 0}
    ingredients = {n: d["category"] for n, d in cuisine_graph.nodes(data=True) if d["bipartite"] == 1}

    for recipe in recipes:
        category_list = list(ingredients[key] for key in list(cuisine_graph.neighbors(recipe)))
        for cat in category_list:
            counter_dict[cat] += 1

    norm_factor = sum(list(counter_dict.values()))
    freq_dict = {key: val / norm_factor for key, val in counter_dict.items()}

    # Node sizes proportional to category frequency
    node_sizes = np.array(list(freq_dict[node] for node in max_span_tree.nodes())) * 5000
    sel_weights = nx.get_edge_attributes(max_span_tree, "weight").values()

    # Use Graphviz 'twopi' (radial) layout via pygraphviz
    graph_dot = nx.drawing.nx_agraph.to_agraph(max_span_tree)
    graph_dot.layout(prog="twopi")
    pos = {
        n: (
            float(graph_dot.get_node(n).attr["pos"].split(",")[0]),
            float(graph_dot.get_node(n).attr["pos"].split(",")[1]),
        )
        for n in graph_dot.nodes()
    }

    # Node colors ordered by node iteration
    ordered_colors = [color_dict[category] for category in max_span_tree.nodes()]

    # Draw nodes and edges
    nx.draw_networkx_nodes(
        max_span_tree,
        pos,
        ax=ax,
        label=True,
        node_size=node_sizes,
        alpha=1,
        node_color=ordered_colors,
        edgecolors="black",
        linewidths=2,
    )
    nx.draw_networkx_edges(
        max_span_tree,
        pos,
        ax=ax,
        width=300 * np.array(list(sel_weights), dtype="float64"),
        edge_color="grey",
        alpha=0.6,
    )

    # Place category icons near nodes along incident edges
    drawn_nodes = []
    edge_set = [[(node1, node2), (node2, node1)] for node1, node2 in max_span_tree.edges()]
    for couple in edge_set:
        for edge in couple:
            node1, node2 = edge
            x1, y1 = pos[node1]
            x2, y2 = pos[node2]

            # Unit vector from node1 to node2
            edge_vector = np.array([x2 - x1, y2 - y1])
            edge_vector /= np.linalg.norm(edge_vector)

            # Offset distance from the node center along the edge direction
            offset_distance = -20  # preserved as in original code
            if node1 not in drawn_nodes:
                category = node1
                svg_file_path = category_svg_dict.get(category)

                # Icon position offset along the edge
                image_position = (x1 + offset_distance * edge_vector[0], y1 + offset_distance * edge_vector[1])
                drawn_nodes.append(node1)

                if svg_file_path:
                    # Convert SVG to PNG in-memory
                    png_data = cairosvg.svg2png(url=svg_file_path, output_width=50, output_height=50)
                    image = OffsetImage(plt.imread(io.BytesIO(png_data)), zoom=0.9)
                    ab = AnnotationBbox(image, image_position, frameon=False, xycoords="data", boxcoords="data")
                    ax.add_artist(ab)

    # Title and axes
    ax.set_title(cuisine.replace("_", " ").title(), y=-0.1, fontsize=50, color="black")
    ax.set_axis_off()

    # Save figure (repo-friendly path)
    plt.savefig(f"figures/type_graphs/max_spanning_trees/{cuisine}.svg", bbox_inches="tight")
    plt.show()