"""
Ingredient-type composition Z-score profiles across cuisines (heatmap + mini bar charts).

This script reads the semicolon-separated edgelist and computes, for a fixed
ordering of cuisines, the *row-normalized* (per-cuisine) fractions of ingredient
categories and then converts these per-category columns to Z-scores.
It produces:
1) A heatmap of column-wise Z-scores of category fractions across cuisines.
2) Five small per-cuisine bar charts illustrating the Z-score profile.

Inputs
------
- raw_data/edgelist.csv
    Columns: id ; ingredient ; cuisine ; category

Outputs
-------
- figures/basic_statistics/heatmap_ing_pop_z_score_profile.pdf
- figures/basic_statistics/barchart_ing_pop_z_score_profile.pdf

Notes
-----
- The manual cuisine ordering includes legacy names ('spainish', 'south_east_asia',
  'middle_east', 'misc_portuguese').
- Z-scores are computed along columns (per category) after row-normalization,
  using `scipy.stats.zscore` with `axis=0`.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import json
from collections import defaultdict
import pandas as pd
import numpy as np
import os

from palettable.colorbrewer.diverging import RdBu_5_r, RdBu_5  # kept for parity; not used directly
from scipy.stats import zscore  # required for Z-score computation


# ---------------------------------------------------------------------
# Load data (repo-friendly path)
# ---------------------------------------------------------------------
main_df = pd.read_csv("raw_data/edgelist.csv", sep=";")

# Initial cuisine list and labels from data (kept but overridden below)
cuisines = sorted(pd.unique(main_df["cuisine"]), key=list(main_df["cuisine"].value_counts().index).index)
labels = [" ".join(cuisine.split("_")).capitalize() for cuisine in cuisines]

# ---------------------------------------------------------------------
# Manual cuisine order (preserved exactly as provided)
# ---------------------------------------------------------------------
# Trial 2: For optimal_ordering = True
cuisines = [
    "scandinavian",
    "french",
    "japanese",
    "mexican",
    "south_american",
    "british_isles",
    "indian",
    "italian",
    "east_european",
    "canadian",
    "central_european",
    "australasian",
    "american",
    "korean",
    "misc_portuguese",
    "greek",
    "spainish",
    "middle_east",
    "caribbean",
    "chinese",
    "south_east_asia",
    "african",
    "thai",
]

# Labels corresponding to the manual ordering above
labels = [
    "Scandinavian",
    "French",
    "Japanese",
    "Mexican",
    "South American",
    "British Isles",
    "Indian",
    "Italian",
    "East European",
    "Canadian",
    "Central European",
    "Australasian",
    "American",
    "Korean",
    "Misc. Portuguese",
    "Greek",
    "Spanish",
    "Middle Eastern",
    "Caribbean",
    "Chinese",
    "South East Asian",
    "African",
    "Thai",
]

# Cuisine → Continent mapping (preserved as provided)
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
    "middle_east": "Asia",
    "misc_portuguese": "Europe",
    "scandinavian": "Europe",
    "south_american": "America",
    "south_east_asia": "Asia",
    "spainish": "Europe",
    "thai": "Asia",
}
continents_to_colors = {"Africa": "#b2df8a", "America": "#fb9a99", "Asia": "#fdbf6f", "Europe": "#a6cee3", "Oceania": "#cab2d6"}
colordict = {cuisine: continents_to_colors[cuisine_to_continents[cuisine]] for cuisine in cuisines}

# ---------------------------------------------------------------------
# Build category-by-cuisine matrix (row-normalized to fractions)
# ---------------------------------------------------------------------
categories = main_df["category"].value_counts().index
data = np.zeros((len(cuisines), len(categories)))

for i, cuisine in enumerate(cuisines):
    for j, category in enumerate(categories):
        data[i, j] = len(main_df[(main_df["cuisine"] == cuisine) & (main_df["category"] == category)])

# Row-wise normalization to fractions
sum_of_rows = data.sum(axis=1)
norm_data = data / sum_of_rows[:, np.newaxis]

# ---------------------------------------------------------------------
# Heatmap of Z-scores (per category column)
# ---------------------------------------------------------------------
os.makedirs("figures/basic_statistics", exist_ok=True)

fig, ax = plt.subplots(figsize=(17, 17))

# Column-wise Z-scores across cuisines (axis=0)
z_matrix = zscore(norm_data, axis=0)

heatmap = sns.heatmap(
    z_matrix,
    cmap=RdBu_5_r.mpl_colormap,
    cbar=True,
    ax=ax,
    square=False,
    vmax=3,
    vmin=-3,
    cbar_kws={"orientation": "horizontal", "pad": 0.02, "location": "top", "shrink": 0.9, "extend": "both", "aspect": 30},
)

# Ticks and labels
ax.set_xticks(np.arange(len(categories)) + 0.5)
ax.set_yticks(np.arange(len(labels)) + 0.5)
ax.set_xticklabels(categories, fontsize=28)
ax.set_yticklabels(labels, fontsize=28)
ax.tick_params(size=7.5, axis="both")

# Rotate x tick labels for readability
plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
plt.setp(ax.get_yticklabels(), rotation=0, ha="right", rotation_mode="anchor")

# Colorbar label and ticks
heatmap.collections[0].colorbar.set_label("$Z$-score", fontsize=26, labelpad=10)
heatmap.collections[0].colorbar.ax.tick_params(labelsize=20)

plt.xlabel("Ingredient Types", fontsize=28, labelpad=30)
plt.ylabel("Cuisines", fontsize=28, labelpad=20)
plt.tight_layout()

plt.savefig("figures/basic_statistics/heatmap_ing_pop_z_score_profile_4.pdf", bbox_inches="tight")
plt.show()

# ---------------------------------------------------------------------
# Mini bar charts for five selected cuisines (Z-score profiles)
# ---------------------------------------------------------------------
z_matrix = zscore(norm_data, axis=0)

fig, axes = plt.subplots(5, 1, figsize=(8, 8.15), facecolor="white", dpi=150, sharex=True)
for ax, cuisine, yticks in zip(
    axes.flatten(),
    ["african", "american", "australasian", "indian", "italian"],
    [[-2, 0, 2], [-0.9, 0, 0.9], [-1.5, 0, 1.5], [-5, 0, 5], [-2.5, 0, 2.5]],
):
    # Z-scores for the selected cuisine across categories
    count_cuisine = pd.Series(dict(zip(categories, z_matrix[cuisines.index(cuisine)])))

    # Cap large bars for visualization (as in original code)
    if cuisine == "african":
        count_cuisine[count_cuisine >= 2] = 2
    elif cuisine == "italian":
        count_cuisine[count_cuisine >= 2.5] = 2.45

    g = sns.barplot(ax=ax, y=count_cuisine.values, x=count_cuisine.index, color=colordict[cuisine])
    ax.text(1, 0.2, labels[cuisines.index(cuisine)], ha="right", va="top", transform=ax.transAxes, fontsize=12)
    g.set_ylabel("$Z$-score", size=12)
    g.set_ylim(yticks[0], yticks[-1])
    g.set_yticks(yticks)

g.set_xlabel("Ingredient Types", fontsize=13, labelpad=20)
g.set_xticklabels(count_cuisine.index, fontsize=12, rotation=45, ha="right", rotation_mode="anchor")
sns.despine()
fig.align_ylabels(axes)

fig.savefig("figures/basic_statistics/barchart_ing_pop_z_score_profile.pdf", bbox_inches="tight")
plt.show()