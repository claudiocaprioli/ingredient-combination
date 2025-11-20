"""
Z-score strip plot of category-pair co-occurrences across cuisines.

This script:
1) Loads per-cuisine ingredient-type graphs and computes edge-weight z-scores
   for every category pair across cuisines.
2) Re-computes raw category-pair counts per cuisine from the edgelist for annotation.
3) Plots a strip plot of z-scores per cuisine, highlighting selected category pairs
   with labels and arrows, and shaded background regions.


Inputs
------
- post_processed_data/nx_category_graph_dict_from_edgelist.pickle
    A dict: cuisine -> NetworkX Graph with edge attribute 'weight'.
- raw_data/edgelist.csv  (semicolon-separated)
    Must contain columns: id, ingredient, cuisine, category

Outputs
-------
- figures/type_graphs/z_score_stripplot.svg

Notes
-----
- The function `type_pairs_distribution` below is kept inline for full script reproducibility.
  It could be imported from utils in the repo, but we do not change behavior here.
- Excludes cuisines: misc_central_american, misc_dutch, misc_belgian.
"""

import pickle
import pandas as pd
import itertools
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import seaborn as sns


# ---------------------------------------------------------------------
# Helper functions (kept as-is)
# ---------------------------------------------------------------------
def type_pairs_distribution(data_set, input_types=None, norm=True):
    """
    Count category-pair co-occurrences across recipes and optionally normalize.

    Parameters
    ----------
    data_set : pandas.DataFrame
        Must include columns 'id' and 'category'.
    input_types : list of str, optional
        Ordering/coverage for categories. If None, uses internal default list.
    norm : bool, default True
        If True, normalize counts by the total number of pairs.

    Returns
    -------
    dict
        Mapping (type_i, type_j) -> normalized (or raw) count.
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

    # Initialize pair counts for ordered grid (i, j)
    type_pairs_count = {type_pair: 0 for type_pair in itertools.product(ingredient_types, repeat=2)}

    # Group data by recipe ID
    grouped_by_recipe = data_set.groupby("id")

    # Iterate through each recipe
    for recipe_id, recipe_data in grouped_by_recipe:
        # All types in current recipe
        all_types = recipe_data["category"]

        # Unordered combinations within the recipe
        pairs = itertools.combinations(all_types, 2)

        # Update counts, sorted to enforce consistent (i, j)
        for pair in pairs:
            pair_key = tuple(sorted(pair))
            type_pairs_count[pair_key] += 1

    # Normalize if requested
    norm_factor = sum(type_pairs_count.values()) if norm is True else 1
    type_pairs_count = {key: val / norm_factor for key, val in type_pairs_count.items()}

    return type_pairs_count


def strip_zscores(z_scores, ax, color, y_min, y_max):
    """
    Draw vertical lines for a set of z-scores on a given axis (not used in final plot).
    """
    for z_score in z_scores:
        ax.vlines(x=z_score, ymin=y_min, ymax=y_max, alpha=0.8, color=color, linewidth=2)

    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.set_yticks([])


def draw_background_regions(ax, Delta_tau, t_min, t_max, color, alpha):
    """
    Draw alternating shaded vertical spans over the x-axis range [t_min, t_max].
    """
    t_old = t_min
    t_next = t_old + Delta_tau
    while t_old < t_max:
        ax.axvspan(t_old, t_next, ymin=0, ymax=1, color=color, alpha=alpha, zorder=1)
        t_old = t_old + 2 * Delta_tau
        t_next = t_next + 2 * Delta_tau


# ---------------------------------------------------------------------
# Static configuration and mappings
# ---------------------------------------------------------------------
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

# Cuisine -> Continent mapping
cuisine_to_continents = {
    "african": "Africa",
    "american": "America",
    "australasian": "Oceania",
    "british_isles": "Europe",
    "canadian": "America",
    "caribbean": "America",
    "central_european": "Europe",
    "chinese": "Asia",
    "east_european": "Europe",
    "french": "Europe",
    "greek": "Europe",
    "indian": "Asia",
    "italian": "Europe",
    "japanese": "Asia",
    "korean": "Asia",
    "mexican": "America",
    "middle_eastern": "Asia",
    "misc._portuguese": "Europe",
    "scandinavian": "Europe",
    "south_american": "America",
    "south_east_asian": "Asia",
    "spanish": "Europe",
    "thai": "Asia",
}

# Continent -> color mapping
continents_to_colors = {
    "Africa": "#b2df8a",
    "America": "#fb9a99",
    "Asia": "#fdbf6f",
    "Europe": "#a6cee3",
    "Oceania": "#cab2d6",
}

# Load graphs (repo-friendly path)
graphs = pickle.load(open("post_processed_data/nx_category_graph_dict_from_edgelist.pickle", "rb"))

# Exclude specific cuisines
exclude_list = ["misc_central_american", "misc_dutch", "misc_belgian"]
graphs = {key: val for key, val in graphs.items() if key not in exclude_list}

# Cuisine ordering (grouped by continent order)
cuisines = []
for continent in continents_to_colors:
    cuisines_in_continent = sorted(
        [cuisine for cuisine in cuisine_to_continents if cuisine_to_continents[cuisine] == continent]
    )
    cuisines.extend(cuisines_in_continent)

# Short labels for some long cuisine names
remap_dict = {
    "south_american": "s._american",
    "central_european": "c._european",
    "british_isles": "british",
    "east_european": "e._european",
    "middle_eastern": "m._eastern",
    "south_east_asian": "s._e._asian",
    "misc._portuguese": "portuguese",
}

# Cuisine -> color mapping (using continent colors)
cuisine_to_colors = {cuisine: continents_to_colors[cuisine_to_continents[cuisine]] for cuisine in cuisines}

# Highlight pairs (parsed from multi-line text)
highlight_text = """
African: Fruit-Spice ; Cereal-Vegetable 
American: Dairy-Seafood ; Legume-Plant
Australasian: Flower-Fungus ; Bakery-Essential Oil 
British Isles: Cereal-Dairy ; Fruit-Vegetable 
Canadian: Fruit-Meat ; Herb-Legume 
Caribbean: Beverage Alcoholic-Fruit ; Bakery-Nuts & Seed
Central European: Cereal-Nuts & Seed ; Herb-Spice 
Chinese: Maize-Seafood ; Fruit-Spice 
East European: Fruit-Fungus ; Dairy-Seafood 
French: Beverage Alcoholic-Fungus ; Additive-Vegetable 
Greek: Dairy-Plant ; Essential Oil-Meat
Indian: Flower-Legume ; Meat-Spice 
Italian: Bakery-Herb ; Essential Oil-Spice 
Japanese: Fungus-Plant ; Herb-Meat 
Korean: Meat-Nuts & Seed ; Dairy-Fruit
Mexican: Cereal-Vegetable ; Additive-Nuts & Seed
Middle Eastern: Fruit-Nuts & Seed ; Dairy-Seafood
Misc. Portuguese: Beverage Alcoholic-Vegetable ; Fruit-Nuts & Seed
Scandinavian: Dairy-Fish ; Herb-Meat
South American: Beverage-Dairy ; Fruit-Nuts & Seed
South East Asian: Fish-Legume ; Dairy-Vegetable
Spanish: Seafood-Spice ; Additive-Spice
Thai: Beverage-Fish ; Spice-Vegetable
"""

types_remap = {
    "Additive": "Additives",
    "Bakery": "Bakery",
    "Beverage": "Beverages",
    "Beverage Alcoholic": "Alcoholic Beverages",
    "Cereal": "Cereals",
    "Dairy": "Dairy",
    "Essential Oil": "Essential Oils",
    "Fish": "Fish",
    "Flower": "Flowers",
    "Fruit": "Fruit",
    "Fungus": "Fungus",
    "Herb": "Herbs",
    "Legume": "Legumes",
    "Maize": "Maize",
    "Meat": "Meat",
    "Nuts & Seed": "Nuts & Seeds",
    "Plant": "Plants",
    "Seafood": "Seafood",
    "Spice": "Spices",
    "Vegetable": "Vegetables",
}

highlight_pairs = {}
for line in highlight_text.strip().split("\n"):
    cuisine, pairs = line.split(":")
    cuisine = cuisine.strip().replace(" ", "_").lower()
    pairs = [tuple(pair.strip().split("-")) for pair in pairs.split(";")]
    highlight_pairs[cuisine] = pairs


# ---------------------------------------------------------------------
# Compute z-scores across cuisines for each category pair
# ---------------------------------------------------------------------
zscore_dict = {}
for edge in itertools.combinations(ingredient_types, 2):
    weights = []
    for cuisine in cuisines:
        G = graphs[cuisine]
        if G.has_edge(*edge):
            weights.append(G[edge[0]][edge[1]]["weight"])
        else:
            weights.append(0)  # assume 0 if edge does not exist
    mean_weight = np.mean(weights)
    std_weight = np.std(weights)
    # Avoid division by zero (kept behavior—assumes std > 0 in data)
    z_scores = [(weight - mean_weight) / std_weight for weight in weights]
    zscore_dict[edge] = z_scores


# ---------------------------------------------------------------------
# Load edgelist for raw pair counts (repo-friendly path) and minor renames
# ---------------------------------------------------------------------
file_path = "raw_data/edgelist.csv"
df = pd.read_csv(file_path, sep=";")

rename_dict = {
    "middle_east": "middle_eastern",
    "south_east_asia": "south_east_asian",
    "misc_portuguese": "misc._portuguese",
}
df["cuisine"].replace(rename_dict, inplace=True)

ing_types = sorted(list(df["category"].unique()))

df.drop(df[df["cuisine"].isin(exclude_list)].index, inplace=True)

grouped = df.groupby("cuisine")


# ---------------------------------------------------------------------
# Build long-form DataFrame for plotting
# ---------------------------------------------------------------------
data_list = []
for i, cuisine in enumerate(cuisines):
    for edge, z_scores in zscore_dict.items():
        pair_count = type_pairs_distribution(grouped.get_group(cuisine), input_types=None, norm=False)
        data_list.append(
            [
                cuisine,
                cuisine_to_continents[cuisine],
                edge,
                z_scores[i],
                pair_count[edge],
                False,  # highlight flag
                "",  # info text to annotate
            ]
        )

edge_df = pd.DataFrame(
    data_list, columns=["Cuisine", "Continent", "Edge", "Z-Score", "Pair Count", "Highlight", "Info"]
)

# Mark highlighted pairs with annotation text
for cuisine, pairs in highlight_pairs.items():
    for pair in pairs:
        edge_df.loc[(edge_df["Cuisine"] == cuisine) & (edge_df["Edge"] == pair), "Highlight"] = True
        pair_count = edge_df.loc[(edge_df["Cuisine"] == cuisine) & (edge_df["Edge"] == pair), "Pair Count"].iloc[0]
        edge_df.loc[(edge_df["Cuisine"] == cuisine) & (edge_df["Edge"] == pair), "Info"] = (
            f"{types_remap[pair[0].replace('_', ' ').title()]}-"
            f"{types_remap[pair[1].replace('_', ' ').title()]}\n"
            f"Pair Count: {pair_count:.0f}"
        )


# ---------------------------------------------------------------------
# Plot: z-score strip plot with highlights and annotations
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(21, len(cuisines) * 0.75))

# Base strip plot: all points, low alpha
sns.stripplot(
    x="Z-Score",
    y="Cuisine",
    data=edge_df,
    size=8,
    hue="Cuisine",
    palette=cuisine_to_colors,
    jitter=0.175,
    alpha=0.3,
    ax=ax,
    legend=False,
)

# Overlay highlights: higher alpha, black edge
highlighted = edge_df[edge_df["Highlight"]]
highlightplot = sns.stripplot(
    x="Z-Score",
    y="Cuisine",
    data=highlighted,
    size=8,
    hue="Cuisine",
    palette=cuisine_to_colors,
    jitter=0.175,
    alpha=1,
    edgecolor="black",
    linewidth=2,
    ax=ax,
    legend=False,
)

# Extract coordinates of highlighted points from the overlay collections
highlighted_coords = []
for collection in highlightplot.collections:
    offsets = collection.get_offsets()
    if offsets.size == 4:
        highlighted_coords.extend(offsets.data)

# Annotate highlighted points
for (_, row), coords in zip(highlighted.iterrows(), highlighted_coords):
    if row["Z-Score"] >= 0:
        ax.annotate(
            row["Info"],
            xy=(coords[0] + 0.03, coords[1]),
            xytext=(coords[0] + 0.3, coords[1]),
            arrowprops=dict(
                facecolor="black", width=1, headwidth=5, shrink=0.05, alpha=0.7, connectionstyle="arc3,rad=0"
            ),
            fontsize=16,
            linespacing=0.8,
            ha="left",
            va="center",
        )
    else:
        ax.annotate(
            row["Info"],
            xy=(coords[0] - 0.05, coords[1]),
            xytext=(coords[0] - 0.3, coords[1]),
            arrowprops=dict(facecolor="black", width=1, headwidth=5, alpha=0.7, connectionstyle="arc3,rad=0"),
            fontsize=16,
            linespacing=0.8,
            ha="right",
            va="center",
        )

# Background shading regions and axis cosmetics
draw_background_regions(ax, Delta_tau=1, t_min=-4, t_max=-1, color="lightgray", alpha=0.3)
draw_background_regions(ax, Delta_tau=1, t_min=1, t_max=5, color="lightgray", alpha=0.3)

ax.axvline(x=0, ymin=0, ymax=1, alpha=1, color="black", linewidth=1, zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_yticklabels([cuisine.replace("_", " ").title() for cuisine in cuisines])
ax.tick_params(axis="both", which="major", labelsize=22)
ax.xaxis.label.set_size(24)
ax.yaxis.label.set_size(24)

# Save figure (repo-friendly path)
plt.savefig("figures/type_graphs/z_score_stripplot.svg", bbox_inches="tight")
plt.show()