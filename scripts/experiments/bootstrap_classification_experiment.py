"""
Classification on bootstrapped cuisine graphs using an SVM.

This script runs a repeated bootstrapped classification experiment to assess how
well different graph-derived representations discriminate cuisines.

Representations (features) per cuisine
--------------------------------------
- Type Frequency (TF):           ingredient-type frequency vector.
- Maximum Spanning Tree (MST):   flattened MST adjacency derived from type co-occurrence.
- Type Graphs (TG):              flattened type–type co-occurrence distribution.

For each run:
1. Read recipes from a semicolon-separated CSV (edgelist format).
2. Exclude very small cuisines (misc_dutch, misc_belgian, misc_central_american).
3. For each cuisine, split recipe IDs into train/test (by recipe).
4. Create multiple bootstrapped training samples per cuisine using the train IDs.
5. Build TF / MST / TG features for train and test sets.
6. Fit an SVM (rbf kernel) and evaluate accuracy + confusion matrices.
7. Aggregate results and export:
   - experiment_info.json
   - confusion matrices (pickle)
   - confusion matrix plots (PDF, per representation)


Inputs
------
- `raw_data/edgelist.csv` (semicolon-separated)
  Expected columns: id, ingredient, cuisine, category

Dependencies (imports)
----------------------
- numpy, pandas, matplotlib
- scikit-learn (SVC, train_test_split, accuracy_score, confusion_matrix)
- networkx (kept for parity)
- utils.py providing:
    - ingredient_type_distribution
    - type_pairs_distribution
    - maximum_spanning_tree
    - plot_confusion_matrix

Outputs
-------
- Directory: post_processed_data/type_nets_classification_experiment_2/output/<exp_id>/
    - experiment_info.json
    - artifacts/
        - confusion_matrices.pickle
        - confusion_map_tf.pdf
        - confusion_map_mst.pdf
        - confusion_map_tg.pdf

Notes
-----
- The script assumes output directories exist or can be created.
- Random seeds used per run are stored in `experiment_params['random_seeds']`.
- Labels used for confusion matrices are hard-coded below (`labels` list).
- This file is intended to be executed as a standalone script.

Example
-------
    python scripts/experiments/bootstrap_svm_type_graphs.py

"""

import os
import sys
import json
import pickle
import time

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

# Ensure project root is on sys.path so `utils` can be imported reliably
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.utils import (
    ingredient_type_distribution,
    type_pairs_distribution,
    maximum_spanning_tree,
    plot_confusion_matrix,
)


# ---------------------------------------------------------------------
# Experiment configuration (metadata only; behavior unchanged)
# ---------------------------------------------------------------------

# Unique experiment identifier
_id = "SVM_0"

# High-level experiment settings
experiment_params = dict(
    exp_id=_id,
    storing_path=os.path.join(
        os.path.abspath("post_processed_data/type_nets_classification_experiment_2/output"),
        _id,
    ),
    n_runs=250,
    random_seeds=[],
)

# Data preparation parameters
data_params = dict(
    n_per_sample_size=100,           # bootstraps per sample size (per cuisine)
    sample_sizes=[75],               # number of recipe IDs sampled per bootstrap
    train_ratio=0.85,                # kept for reference; split uses test_ratio below
    test_ratio=0.15,                 # fraction of recipe IDs held out for test (per cuisine)
    data_source="raw_data/edgelist.csv",
)

# Model parameters for SVM
model_params = dict(
    learning_model="Support Vector Machine",
    kernel="rbf",
    gamma="scale",
)


def classification_task(data_params, model_params, run, random_seed):
    """
    Execute one bootstrap run of the classification experiment.

    Parameters
    ----------
    data_params : dict
        Dictionary with dataset configuration:
        - 'data_source': path to semicolon-separated edgelist CSV
        - 'n_per_sample_size': number of bootstraps per sample size per cuisine
        - 'sample_sizes': list of bootstrap sample sizes (recipe IDs)
        - 'test_ratio': fraction of recipe IDs used for testing
    model_params : dict
        Dictionary with model configuration for the SVM:
        - 'kernel': SVC kernel
        - 'gamma': SVC gamma
    run : int
        Index of the current run (for logging).
    random_seed : int
        Seed used for reproducible splits and bootstraps.

    Returns
    -------
    tuple
        (tf_train_acc, tf_test_acc,
         mst_train_acc, mst_test_acc,
         tg_train_acc, tg_test_acc,
         tf_confusion_matrix, mst_confusion_matrix, tg_confusion_matrix)

    Notes
    -----
    - Feature builders are delegated to utils.* functions.
    - Train/test split is performed at the recipe-ID level per cuisine.
    """
    print(f"Run {run} started")

    # -----------------------------
    # DATASET PREPARATION
    # -----------------------------

    file_path = data_params["data_source"]
    df = pd.read_csv(file_path, sep=";")
    ing_types = list(df["category"].unique())

    # Drop specific small/heterogeneous cuisines
    exclude_list = ["misc_central_american", "misc_dutch", "misc_belgian"]
    df.drop(df[df["cuisine"].isin(exclude_list)].index, inplace=True)

    n_per_sample_size = data_params["n_per_sample_size"]
    sample_sizes = data_params["sample_sizes"]

    grouped = df.groupby("cuisine")

    # Feature stores (train/test)
    tg_x_train_list = []
    tg_x_test_list = []
    mst_x_train_list = []
    mst_x_test_list = []
    tf_x_train_list = []
    tf_x_test_list = []
    y_train_list = []
    y_test_list = []

    # Build features per cuisine
    for cls_, (cuisine, group) in enumerate(grouped):
        unique_ids = group["id"].unique()

        # Split recipe IDs into train/test (per cuisine, seeded)
        train_ids, test_ids = train_test_split(
            unique_ids,
            test_size=data_params["test_ratio"],
            random_state=random_seed + cls_ * n_per_sample_size * len(sample_sizes),
        )

        # Test set = all rows whose recipe id is in the test_ids
        test_set = group[group["id"].isin(test_ids)]

        # Build test features for this cuisine
        adj_mat, type_dist = type_pairs_distribution(test_set, input_types=ing_types)
        y_test_list.append(cls_)
        tf_x_test_list.append(ingredient_type_distribution(test_set, input_types=ing_types))
        tg_x_test_list.append(type_dist)
        mst_x_test_list.append(maximum_spanning_tree(adj_mat))

        # Bootstrapped training samples for each sample size
        for size in sample_sizes:
            for n in range(n_per_sample_size):
                rng = np.random.RandomState(random_seed + cls_ * n)
                train_ids_sample = rng.choice(train_ids, size)

                train_set = group[group["id"].isin(train_ids_sample)]

                adj_mat, type_dist = type_pairs_distribution(train_set, input_types=ing_types)
                y_train_list.append(cls_)
                tf_x_train_list.append(ingredient_type_distribution(train_set, input_types=ing_types))
                tg_x_train_list.append(type_dist)
                mst_x_train_list.append(maximum_spanning_tree(adj_mat))

    # Stack features and labels
    tf_X_train, mst_X_train, tg_X_train = (
        np.array(tf_x_train_list),
        np.array(mst_x_train_list),
        np.array(tg_x_train_list),
    )
    tf_X_test, mst_X_test, tg_X_test = (
        np.array(tf_x_test_list),
        np.array(mst_x_test_list),
        np.array(tg_x_test_list),
    )
    y_train, y_test = (np.array(y_train_list), np.array(y_test_list))

    # Store dataset size (for experiment metadata)
    data_params["data_set_size"] = y_train.shape[0] + y_test.shape[0]

    # -----------------------------
    # LOAD LEARNING MODELS
    # -----------------------------

    print("Loading learning model...")

    ker = model_params["kernel"]
    gamma_val = model_params["gamma"]
    svm = SVC(kernel=ker, gamma=gamma_val, random_state=random_seed, verbose=False)

    # -----------------------------
    # FIT AND TEST
    # -----------------------------

    print("Training learning model")

    # Type Frequency features
    svm.fit(tf_X_train, y_train)
    y_pred_train = svm.predict(tf_X_train)
    y_pred_test = svm.predict(tf_X_test)
    tf_svm_train_accuracy = accuracy_score(y_train, y_pred_train)
    tf_svm_test_accuracy = accuracy_score(y_test, y_pred_test)
    tf_confusion_matrix = confusion_matrix(y_test, y_pred_test)

    # Maximum Spanning Tree features
    svm.fit(mst_X_train, y_train)
    y_pred_train = svm.predict(mst_X_train)
    y_pred_test = svm.predict(mst_X_test)
    mst_svm_train_accuracy = accuracy_score(y_train, y_pred_train)
    mst_svm_test_accuracy = accuracy_score(y_test, y_pred_test)
    mst_confusion_matrix = confusion_matrix(y_test, y_pred_test)

    # Type Graph features
    svm.fit(tg_X_train, y_train)
    y_pred_train = svm.predict(tg_X_train)
    y_pred_test = svm.predict(tg_X_test)
    tg_svm_train_accuracy = accuracy_score(y_train, y_pred_train)
    tg_svm_test_accuracy = accuracy_score(y_test, y_pred_test)
    tg_confusion_matrix = confusion_matrix(y_test, y_pred_test)

    print(f"Run {run} terminated.")

    return (
        tf_svm_train_accuracy,
        tf_svm_test_accuracy,
        mst_svm_train_accuracy,
        mst_svm_test_accuracy,
        tg_svm_train_accuracy,
        tg_svm_test_accuracy,
        tf_confusion_matrix,
        mst_confusion_matrix,
        tg_confusion_matrix,
    )


# ---------------------------------------------------------------------
# Ensure output directory exists
# ---------------------------------------------------------------------
try:
    os.makedirs(experiment_params["storing_path"])
except FileExistsError:
    # directory already exists
    pass


# ---------------------------------------------------------------------
# Main experiment loop across runs
# ---------------------------------------------------------------------
results = {
    "tf_train_accs": [],
    "tf_test_accs": [],
    "mst_train_accs": [],
    "mst_test_accs": [],
    "tg_train_accs": [],
    "tg_test_accs": [],
}
artifacts = {
    "tf_confusion_matrices": [],
    "mst_confusion_matrices": [],
    "tg_confusion_matrices": [],
}

for n in range(experiment_params["n_runs"]):
    t1 = time.time()

    # Seed per run (stored for reproducibility)
    seed = np.random.randint(low=0, high=2**30 - 1)
    experiment_params["random_seeds"].append(seed)

    (
        tf_train_acc,
        tf_test_acc,
        mst_train_acc,
        mst_test_acc,
        tg_train_acc,
        tg_test_acc,
        tf_confusion_matrix,
        mst_confusion_matrix,
        tg_confusion_matrix,
    ) = classification_task(data_params, model_params, n, seed)

    # Collect metrics
    results["tf_train_accs"].append(tf_train_acc)
    results["tf_test_accs"].append(tf_test_acc)
    results["mst_train_accs"].append(mst_train_acc)
    results["mst_test_accs"].append(mst_test_acc)
    results["tg_train_accs"].append(tg_train_acc)
    results["tg_test_accs"].append(tg_test_acc)

    # Collect artifacts
    artifacts["tf_confusion_matrices"].append(tf_confusion_matrix)
    artifacts["mst_confusion_matrices"].append(mst_confusion_matrix)
    artifacts["tg_confusion_matrices"].append(tg_confusion_matrix)

    t2 = time.time()
    print(f"Time of run {n}: {t2 - t1}")

# ---------------------------------------------------------------------
# Save experiment metadata and performance
# ---------------------------------------------------------------------
print("Saving experiment info...")

exp_info = dict(
    experiment=experiment_params,
    data=data_params,
    model=model_params,
    results=results,
)

try:
    os.makedirs(experiment_params["storing_path"])
except FileExistsError:
    # directory already exists
    pass

with open(os.path.join(experiment_params["storing_path"], "experiment_info.json"), "w") as file:
    json.dump(exp_info, file)

# ---------------------------------------------------------------------
# Produce experiment artifacts (aggregate confusion matrices + plots)
# ---------------------------------------------------------------------
print("Producing experiment artifacts...")

# Aggregate per-representation confusion matrices across runs
agg_conf_mat_tf = sum([m for m in artifacts["tf_confusion_matrices"]],)
agg_conf_mat_mst = sum([m for m in artifacts["mst_confusion_matrices"]])
agg_conf_mat_tg = sum([m for m in artifacts["tg_confusion_matrices"]])

# Class label order for confusion-matrix visualization
labels = [
    "African",
    "American",
    "Australasian",
    "British Isles",
    "Canadian",
    "Caribbean",
    "Central European",
    "Chinese",
    "East European",
    "French",
    "Greek",
    "Indian",
    "Italian",
    "Japanese",
    "Korean",
    "Mexican",
    "Middle Eastern",
    "Misc. Portuguese",
    "Scandinavian",
    "South American",
    "South East Asian",
    "Spanish",
    "Thai",
]

# Create confusion-matrix plots (matplotlib Figures)
cm_plot_tf = plot_confusion_matrix(agg_conf_mat_tf, labels, title="Type Frequency")
cm_plot_mst = plot_confusion_matrix(agg_conf_mat_mst, labels, title="Maximum Spanning Tree")
cm_plot_tg = plot_confusion_matrix(agg_conf_mat_tg, labels, title="Type Graphs")

artifact_storing_path = os.path.join(experiment_params["storing_path"], "artifacts")

try:
    os.makedirs(artifact_storing_path)
except FileExistsError:
    # directory already exists
    pass

# Persist artifacts
pickle.dump(
    artifacts, open(os.path.join(artifact_storing_path, "confusion_matrices.pickle"), "wb")
)

cm_plot_tf.savefig(os.path.join(artifact_storing_path, "confusion_map_tf.pdf"), bbox_inches="tight")
cm_plot_mst.savefig(os.path.join(artifact_storing_path, "confusion_map_mst.pdf"), bbox_inches="tight")
cm_plot_tg.savefig(os.path.join(artifact_storing_path, "confusion_map_tg.pdf"), bbox_inches="tight")

# Close figures to free resources (especially in batch runs/CI)
plt.close(cm_plot_tf)
plt.close(cm_plot_mst)
plt.close(cm_plot_tg)