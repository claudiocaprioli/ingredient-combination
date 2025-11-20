"""
Ridge plot of recipe-size distributions across cuisines.

This script loads the per-cuisine recipe–ingredient bipartite graphs and computes,
for each cuisine:
- Recipe size (number of ingredients per recipe)
- Recipe *type* size (number of distinct ingredient categories per recipe)

It then produces a ridge (joy) plot showing the kernel density estimate (KDE)
of recipe sizes for each cuisine, colored by continent.


Inputs
------
- post_processed_data/graph_dict_from_edgelist.pkl
    A dict: cuisine -> NetworkX MultiGraph (bipartite). Nodes:
      - recipes: bipartite=0
      - ingredients: bipartite=1 with node attribute 'category'

Outputs
-------
- figures/basic_statistics/recipe_size_dist_ridgeplot.pdf

Notes
-----
- Excludes cuisines: misc_central_american, misc_dutch, misc_belgian
- Cuisines are ordered by their mean recipe size (ascending).
- Seaborn FacetGrid is used to build the ridgeline chart (one KDE per row).
"""

import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx  # kept for environment parity (graphs are NetworkX)


# ---------------------------------------------------------------------
# Load bipartite graphs (repo-friendly path) and filter cuisines
# ---------------------------------------------------------------------
graph_dict = pickle.load(open("post_processed_data/graph_dict_from_edgelist.pkl", "rb"))

distributions = []
type_distributions = []

exclude_list = ["misc_central_american", "misc_dutch", "misc_belgian"]
updated_dict = {key: value for key, value in graph_dict.items() if key not in exclude_list}

# ---------------------------------------------------------------------
# Compute per-cuisine recipe size and type size lists
# ---------------------------------------------------------------------
for n, cuisine in zip(range(len(updated_dict.keys())), updated_dict.keys()):
    cuisine_graph = graph_dict[cuisine]

    recipes = {n for n, d in cuisine_graph.nodes(data=True) if d["bipartite"] == 0}
    ingredients = {n for n, d in cuisine_graph.nodes(data=True) if d["bipartite"] == 1}
    ingredient_type_dict = {n: d["category"] for n, d in cuisine_graph.nodes(data=True) if d["bipartite"] == 1}

    # Recipe sizes (ingredient counts)
    degree_sequence = sorted((d for n, d in cuisine_graph.degree() if n in recipes), reverse=True)

    # Recipe type sizes (distinct category counts)
    type_degree_sequence = []
    for recipe in recipes:
        type_degree_sequence.append(len(set(ingredient_type_dict[ing] for ing in cuisine_graph.neighbors(recipe))))

    distributions.append(degree_sequence)
    type_distributions.append(type_degree_sequence)

labels = list(updated_dict.keys())

# ---------------------------------------------------------------------
# Build long-form DataFrame with summary columns for ordering
# ---------------------------------------------------------------------
data = []
for i, (dist, type_dist) in enumerate(zip(distributions, type_distributions)):
    for value1, value2 in zip(dist, type_dist):
        data.append(
            [
                value1,                 # recipe_size
                value2,                 # recipe_type_size
                labels[i],              # cuisine
                (max(dist)),            # max_recipe_size
                np.mean(dist),          # mean_recipe_size
                max(type_dist),         # max_type_size
                np.mean(type_dist),     # mean_type_size
            ]
        )

df = pd.DataFrame(
    data,
    columns=[
        "recipe_size",
        "recipe_type_size",
        "cuisine",
        "max_recipe_size",
        "mean_recipe_size",
        "max_type_size",
        "mean_type_size",
    ],
).sort_values(by=["mean_recipe_size"])

# Optional hatch groups (left in-place; final plot uses black edges instead)
hatching_groups = [
    list(updated_dict.keys())[:6],
    list(updated_dict.keys())[6:12],
    list(updated_dict.keys())[12:18],
    list(updated_dict.keys())[18:],
]
hatches = ["|", "-", "/", "\\ "]
df["hatch"] = [""] * len(df)
for group, hatch in zip(hatching_groups, hatches):
    index = df.index[df["cuisine"].isin(group)]
    for idx in index:
        df.loc[idx, "hatch"] = hatch

# ---------------------------------------------------------------------
# Colors by continent
# ---------------------------------------------------------------------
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
continents_to_colors = {"Africa": "#b2df8a", "America": "#fb9a99", "Asia": "#fdbf6f", "Europe": "#a6cee3", "Oceania": "#cab2d6"}
colordict = {cuisine: continents_to_colors[cuisine_to_continents[cuisine]] for cuisine in df["cuisine"]}

# ---------------------------------------------------------------------
# Plot: ridgeline KDE of recipe sizes by cuisine
# ---------------------------------------------------------------------
sns.set_theme(style="ticks", rc={"axes.facecolor": (0, 0, 0, 0), "axes.linewidth": 2, "font.family": "DejaVu Sans"})
sns.set_context(context="paper")

g = sns.FacetGrid(df, row="cuisine", hue="cuisine", aspect=9, height=1.2, palette=colordict)

# Filled KDE per row
g.map_dataframe(sns.kdeplot, x="recipe_size", fill=True, alpha=1, cut=0)

# Per-row label at right
def label(color, label):
    label = label.replace("_", " ").title()
    ax = plt.gca()
    ax.text(1, 0.2, label, color=color, fontsize=28, ha="right", va="top", transform=ax.transAxes)

g.map(label, label="cuisine", color="black")

# Layout and axes cosmetics
g.fig.subplots_adjust(hspace=-0.5)
g.set_titles("")
g.set(yticks=[], xticks=np.arange(0, 30, 5), xlabel="recipe_size")
g.set_xticklabels(np.arange(0, 30, 5), size=28)
g.set(xlim=(0, 25))
g.despine(left=True)
g.set(ylabel="")

# Add black edges to filled KDE patches for clarity
for ax in g.axes.flat:
    for patch in ax.collections:
        patch.set_edgecolor("black")

plt.xlabel("Recipe Size", fontsize=28, labelpad=25)

# ---------------------------------------------------------------------
# Save figure (repo-friendly path)
# ---------------------------------------------------------------------
plt.savefig("figures/basic_statistics/recipe_size_dist_ridgeplot.pdf", bbox_inches="tight")
plt.show()