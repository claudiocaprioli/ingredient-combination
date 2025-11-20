"""
Utility functions for cuisine graph analysis and visualization.

This module provides helper routines used across the repository:
- Confusion-matrix plotting with seaborn/matplotlib.
- Construction of ingredient-type (category) graphs from bipartite cuisine graphs.
- Feature extraction from recipe data:
    * ingredient_type_distribution
    * type_pairs_distribution
    * maximum_spanning_tree

Notes
-----
- Plot aesthetics (fonts, sizes) are set inside `plot_confusion_matrix`.
- All functions assume inputs are already validated by the calling code.

"""

# 5-95 interval
import seaborn as sns
import numpy as np
import pandas as pd
import networkx as nx
import itertools
from matplotlib import pyplot as plt
from itertools import combinations


def plot_confusion_matrix(cm, labels, title):
    """
    Plot a confusion matrix as a heatmap.

    Parameters
    ----------
    cm : array-like, shape (n_classes, n_classes)
        Confusion matrix values.
    labels : list of str
        Class labels, used for both axes tick labels.
    title : str
        Title to display above the plot.

    Returns
    -------
    matplotlib.figure.Figure
        The created matplotlib Figure (caller is responsible for saving/closing).

    Notes
    -----
    - Uses a 'viridis'-based colormap with 100 discrete colors.
    - Tick labels are rotated for readability.
    - This function does not alter or normalize the input matrix.
    """
    # Create a custom colormap
    cmap_colors = sns.color_palette("viridis", n_colors=100)

    # Create a heatmap using seaborn
    fig, ax = plt.subplots(figsize=(11, 11))
    heatmap = sns.heatmap(
        cm,
        cmap=cmap_colors,
        cbar=True,
        ax=ax,
        square=True,
        cbar_kws={"orientation": "vertical", "pad": 0.02, "shrink": 0.85, "extend": "both"},
    )

    # Set ticks and labels (centered on each cell)
    ax.set_xticks(np.arange(len(labels)) + 0.5)
    ax.set_yticks(np.arange(len(labels)) + 0.5)
    ax.set_xticklabels(labels, fontsize=20)
    ax.set_yticklabels(labels, fontsize=20)

    ax.set_ylabel("True Label", fontsize=20)
    ax.set_xlabel("Predicted Lables", fontsize=20)  # preserved as in original code
    ax.set_title(title, fontsize=22)

    # Rotate the tick labels and set alignment
    plt.setp(ax.get_xticklabels(), rotation=90, ha="center")
    plt.setp(ax.get_yticklabels(), rotation=0, ha="right", rotation_mode="anchor")

    # Set colorbar ticks and labels
    heatmap.collections[0].colorbar.ax.tick_params(labelsize=20)
    heatmap.collections[0].colorbar.set_label("Number of Predictions", fontsize=20, labelpad=10)

    return fig


def create_ing_type_graph(cuisine_graph, ingredients, recipe_set, ing_categories, ingredients_type_dict):
    """
    Build an ingredient-category co-occurrence graph for a given cuisine subset.

    Parameters
    ----------
    cuisine_graph : networkx.Graph (bipartite)
        Full cuisine bipartite graph with recipe nodes (bipartite=0) and ingredient nodes (bipartite=1).
    ingredients : set or iterable
        Set/collection of ingredient node IDs belonging to the cuisine_graph.
    recipe_set : set or iterable
        Set/collection of recipe node IDs to include in the subgraph.
    ing_categories : list-like
        List of all possible ingredient categories (node set for the output graph).
    ingredients_type_dict : dict
        Mapping from ingredient node ID -> category string.

    Returns
    -------
    networkx.Graph
        Simple weighted undirected graph whose nodes are categories and edges
        are weighted by normalized co-occurrence across recipes in `recipe_set`.
        Node attributes:
            - 'freq'   : frequency of category occurrences normalized by total items
            - 'counts' : fraction of recipes containing at least one ingredient of the category

    Notes
    -----
    - Internally constructs a subgraph induced by `recipe_set ∪ ingredients`.
    - Uses an intermediate MultiGraph per recipe to count pair occurrences, then aggregates to a simple Graph.
    - Final edge weights are normalized by the total sum of weights across all edges.
    """
    category_graph = nx.MultiGraph()
    category_graph.add_nodes_from(ing_categories)

    # Per-category counters
    counter_dict = {key: 0 for key in ing_categories}    # fraction of recipes containing the category
    frequency_dict = {key: 0 for key in ing_categories}  # raw occurrence counts (later normalized)

    total_recipe_size = 0

    # Build subgraph restricted to the given recipes and ingredients
    bipartite_test_graph = cuisine_graph.subgraph(recipe_set.union(ingredients))

    # Iterate recipes and accumulate category co-occurrences
    for recipe in recipe_set:
        category_list = list(ingredients_type_dict[key] for key in list(bipartite_test_graph.neighbors(recipe)))
        total_recipe_size += len(category_list)

        # Temporary multigraph for this recipe's categories
        g = nx.MultiGraph()
        g.add_nodes_from(category_list)

        # Add all unordered pairs among categories present in the recipe
        for idx in range(len(category_list)):
            node = category_list[idx]
            for n in category_list[idx + 1 :]:
                g.add_edge(node, n)

        # Convert per-recipe multigraph to a simple weighted graph
        g_weighted = nx.Graph()
        for u, v, d in g.edges(data=True):
            weight = g.number_of_edges(u, v)  # multiedge count
            g_weighted.add_edge(u, v, weight=weight)

        # Aggregate edges into cuisine-level category multigraph
        category_graph.add_weighted_edges_from(
            (node1, node2, w)
            for (node1, node2), w in (zip(g_weighted.edges(), [1 for i in range(len(g_weighted.edges()))]))
        )

        # Update per-category recipe presence and frequency counters
        for cat in set(category_list):
            counter_dict[cat] += 1 / len(recipe_set)
        for cat in category_list:
            frequency_dict[cat] += 1

    # Normalize frequency by total items across all recipes
    frequency_dict = {key: val / total_recipe_size for key, val in frequency_dict.items()}

    # Create a simple weighted graph from the accumulated multigraph
    G = nx.Graph()
    G.add_nodes_from(ing_categories)
    for u, v, data in category_graph.edges(data=True):
        w = data["weight"]
        if G.has_edge(u, v):
            G[u][v]["weight"] += w
        else:
            G.add_edge(u, v, weight=w)

    # Attach node attributes
    nx.set_node_attributes(G, frequency_dict, "freq")
    nx.set_node_attributes(G, counter_dict, "counts")

    # Normalize edge weights by total weight sum
    total_weight = sum(weight for _, _, weight in G.edges.data("weight"))
    for u, v, data in G.edges(data=True):
        data["weight"] /= total_weight

    return G


def ingredient_type_distribution(data_set, input_types=None):
    """
    Compute the normalized distribution of ingredient categories in a dataset.

    Parameters
    ----------
    data_set : pandas.DataFrame
        Must contain a 'category' column with ingredient type/category strings.
    input_types : list of str, optional
        Custom list of categories to enforce order/coverage. If None, uses a
        default list defined in the function.

    Returns
    -------
    numpy.ndarray, shape (n_types,)
        Normalized frequency vector (sums to 1) ordered as in `ingredient_types`.

    Notes
    -----
    - Any missing categories in the data are filled with zeros to preserve order.
    """
    ingredient_types = [
        "Additive",
        "Bakery",
        "Beverage",
        "Beverage Alcoholic",
        "Cereal",
        "Dairy",
        "Essential Oil",
        "Fish",
        "Flower",
        "Fruit",
        "Fungus",
        "Herb",
        "Legume",
        "Maize",
        "Meat",
        "Nuts & Seed",
        "Plant",
        "Seafood",
        "Spice",
        "Vegetable",
    ]

    if input_types:
        ingredient_types = input_types

    # Count occurrences of each category
    type_counts = data_set["category"].value_counts().sort_index()

    # Ensure all categories present in the output (fill missing)
    for type in ingredient_types:
        if type not in type_counts.keys():
            type_counts[type] = 0

    # Convert to normalized numpy array
    distribution_array = type_counts.values / sum(type_counts.values)

    return distribution_array


def type_pairs_distribution(data_set, input_types=None):
    """
    Compute category co-occurrence across recipes (upper-triangular flattened).

    Parameters
    ----------
    data_set : pandas.DataFrame
        Must contain columns 'id' (recipe id) and 'category' (ingredient type).
    input_types : list of str, optional
        Custom list of categories to define ordering. If None, uses a default list.

    Returns
    -------
    adj_matrix : numpy.ndarray, shape (n_types, n_types)
        Symmetric adjacency matrix where entry (i, j) counts normalized co-occurrence
        between category i and j across recipes (based on unordered pairs).
    type_pairs_distribution : numpy.ndarray, shape (n_types*(n_types+1)/2,)
        Upper-triangular (including diagonal) flattening of `adj_matrix`.

    Notes
    -----
    - For each recipe, forms all unordered pairs of categories present and increments counts.
    - Counts are normalized by the total sum of counts over all pairs.
    """
    ingredient_types = [
        "Additive",
        "Bakery",
        "Beverage",
        "Beverage Alcoholic",
        "Cereal",
        "Dairy",
        "Essential Oil",
        "Fish",
        "Flower",
        "Fruit",
        "Fungus",
        "Herb",
        "Legume",
        "Maize",
        "Meat",
        "Nuts & Seed",
        "Plant",
        "Seafood",
        "Spice",
        "Vegetable",
    ]

    if input_types:
        ingredient_types = input_types

    # Dictionary to store count of unordered type pairs
    type_pairs_count = {type_pair: 0 for type_pair in itertools.product(ingredient_types, repeat=2)}

    # Group by recipe ID
    grouped_by_recipe = data_set.groupby("id")

    # Iterate recipes and update pair counts
    for recipe_id, recipe_data in grouped_by_recipe:
        all_types = recipe_data["category"]

        # Unordered pairs (combinations, excludes repetitions)
        pairs = combinations(all_types, 2)

        # Update counts for each pair (sorted to ensure consistent (i, j))
        for pair in pairs:
            pair_key = tuple(sorted(pair))
            type_pairs_count[pair_key] += 1

    # Convert counts to adjacency matrix and normalize
    adj_matrix = np.fromiter(type_pairs_count.values(), dtype=float).reshape(
        len(ingredient_types), len(ingredient_types)
    ) / sum(type_pairs_count.values())

    # Upper-triangular flattening for vector features
    type_pairs_distribution = adj_matrix[np.triu_indices(len(ingredient_types))]

    return adj_matrix, type_pairs_distribution


def maximum_spanning_tree(adj_matrix):
    """
    Compute the maximum spanning tree (MST) of a weighted adjacency matrix
    and return its upper-triangular entries as a feature vector.

    Parameters
    ----------
    adj_matrix : numpy.ndarray, shape (n, n)
        Symmetric adjacency matrix (weights).

    Returns
    -------
    numpy.ndarray, shape (n*(n+1)/2,)
        Upper-triangular (including diagonal) of the MST adjacency matrix.

    Notes
    -----
    - Uses NetworkX `maximum_spanning_tree` on a graph built from `adj_matrix`.
    - The returned vector is suitable for feeding into a classifier/regressor.
    """
    # Create a graph from the adjacency matrix
    G = nx.from_numpy_array(adj_matrix)

    # Compute the maximum spanning tree
    MST = nx.maximum_spanning_tree(G)

    # Get the adjacency matrix of the maximum spanning tree
    mst_adj_matrix = nx.to_numpy_array(MST)

    # Return upper-triangular entries (including diagonal)
    return np.array(mst_adj_matrix)[np.triu_indices(mst_adj_matrix.shape[0])]