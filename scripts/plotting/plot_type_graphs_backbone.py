"""
Plot disparity-filtered backbones of ingredient-type graphs.

This script loads per-cuisine ingredient-type graphs (category co-occurrence
networks), extracts their backbones using the disparity filter method (Serrano et al.),
and produces high-quality circular-layout visualizations with category-specific icons.

Pipeline
--------
1. Load pickled dictionary of category graphs (cuisine -> NetworkX graph).
2. Normalize edge weights so they sum to 1 per graph.
3. Apply disparity filter and alpha-cut to retain statistically significant edges.
4. Copy node attributes (counts) from the original graph to the backbone.
5. Plot backbone:
   - Nodes sized by relative frequency of categories in recipes.
   - Nodes colored by predefined category color palette.
   - Category icons placed slightly outside nodes for clarity.
   - Edges weighted by normalized co-occurrence strength.
6. Save each cuisine’s backbone visualization as SVG.

Inputs
------
- Category graphs pickle:
  "post_processed_data/category_graph_dict_from_edgelist.pickle""
- SVG icons per food category (one per category):
  "figures/category_symbols/<category>.svg"

Outputs
-------
- SVG backbone plots per cuisine, saved to:
  "figures/backbones/<cuisine>_<alpha>.svg"

Dependencies
------------
- numpy, networkx, matplotlib, seaborn
- cairosvg (for SVG → PNG conversion of category icons)
- adjustText, svg.path, matplotlib.bezier (kept for compatibility)
- backbone.py providing:
    - disparity_filter
    - disparity_filter_alpha_cut

Notes
-----
- Alpha threshold for disparity filter is set via `alpha = 0.2`.
- Script uses a circular layout to place categories evenly around a circle.
- Icons are placed with an outward radial offset from the node centers.
- Ensure output directories exist, otherwise `plt.savefig` will raise an error.
"""

import os
import io
import pickle
import cairosvg
import seaborn as sns
import networkx as nx
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from backbone import disparity_filter, disparity_filter_alpha_cut


# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------
directory_path = "post_processed_data/category_graph_dict_from_edgelist.pickle"
category_graph_dict = pickle.load(open(directory_path, "rb"))


def normalize_weights(graph):
    """
    Normalize edge weights of a graph so that they sum to 1.

    Parameters
    ----------
    graph : networkx.Graph
        Graph with weighted edges (edge attribute 'weight').

    Returns
    -------
    None
        Modifies `graph` in-place.
    """
    total_weight = sum(weight for _, _, weight in graph.edges.data("weight"))
    for u, v, data in graph.edges(data=True):
        data["weight"] /= total_weight


# ---------------------------------------------------------------------
# Visualization setup
# ---------------------------------------------------------------------

# Node colors by food category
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

# Directory containing SVG files for category icons
svg_directory = "figures/category_symbols"

# Preload SVG file paths for categories
category_svg_dict = {}
for category in color_dict.keys():
    svg_file_path = os.path.join(svg_directory, f"{category}.svg")
    if os.path.exists(svg_file_path):
        category_svg_dict[category] = svg_file_path

# Example cuisine subset for display (not strictly used in loop below)
cuisine_list = [
    "african",
    "american",
    "australasian",
    "scandinavian",
    "indian",
    "italian",
    "japanese",
    "spanish",
]

alpha = 0.2  # significance threshold for disparity filter


# ---------------------------------------------------------------------
# Main loop: build and plot backbones
# ---------------------------------------------------------------------
for cuisine in category_graph_dict.keys():
    fig, ax = plt.subplots(figsize=(15, 15))

    # Fix axes ranges for circular layout
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)

    # Apply disparity filter backbone extraction
    original_graph = category_graph_dict[cuisine]
    normalize_weights(original_graph)
    updated_graph = disparity_filter(original_graph)
    filtered_graph = disparity_filter_alpha_cut(updated_graph, alpha_t=alpha)

    # Copy node attributes (counts) from original
    attributes_to_copy = nx.get_node_attributes(original_graph, "counts")
    nx.set_node_attributes(filtered_graph, attributes_to_copy, "counts")

    # Compute node sizes from counts
    total_counts = sum(list(nx.get_node_attributes(filtered_graph, "counts").values()))
    sizes = (
        np.array(list(nx.get_node_attributes(filtered_graph, "counts").values())) / total_counts
    ) * 3500 * total_counts
    sel_weights = nx.get_edge_attributes(filtered_graph, "weight").values()

    # Node positions: circular layout
    sorted_nodes = sorted(filtered_graph.nodes())
    circular_positions = nx.circular_layout(filtered_graph, scale=1)
    pos = {node: coords for node, coords in zip(sorted_nodes, circular_positions.values())}

    # Draw nodes with category colors
    ordered_colors = [color_dict[category] for category in filtered_graph.nodes()]
    nx.draw_networkx_nodes(
        filtered_graph,
        pos,
        ax=ax,
        node_size=sizes,
        alpha=1,
        node_color=ordered_colors,
        edgecolors="black",
        linewidths=2,
    )

    # Draw edges weighted by co-occurrence strength
    nx.draw_networkx_edges(
        filtered_graph,
        pos,
        ax=ax,
        width=300 * np.array(list(sel_weights), dtype="float64"),
        edge_color="grey",
        alpha=0.6,
    )

    # Overlay category icons near each node
    for node, (x, y) in pos.items():
        angle = np.arctan2(y, x)
        offset = 0.2  # radial offset for icons
        new_x = x + offset * np.cos(angle)
        new_y = y + offset * np.sin(angle)

        svg_file_path = category_svg_dict.get(node)
        if svg_file_path:
            # Convert SVG to PNG in-memory
            png_data = cairosvg.svg2png(url=svg_file_path, output_width=50, output_height=50)
            image = OffsetImage(plt.imread(io.BytesIO(png_data)), zoom=0.9)
            ab = AnnotationBbox(image, (new_x, new_y), frameon=False)
            ax.add_artist(ab)

    # Title customization
    ax.set_title(cuisine.replace("_", " ").title(), y=-0.1, fontsize=50, color="black")
    ax.set_axis_off()

    # Save output plot
    plt.savefig(
        f"figures/backbones/{cuisine}_{alpha}.svg",
        bbox_inches="tight",
    )

    plt.show()