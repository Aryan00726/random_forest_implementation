import os
import numpy as np
import matplotlib.pyplot as plt
from utils import accuracy_score, r2_score

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'grid.alpha': 0.4,
    'grid.linestyle': '--'
})

PRIMARY_COLOR = '#1A365D'
SECONDARY_COLOR = '#319795'
ACCENT_COLOR = '#DD6B20'
LIGHT_BG = '#F7FAFC'
DARK_GRAY = '#2D3748'

def compute_oob_scores_vs_trees(forest, X, y):

    n_samples = X.shape[0]
    oob_preds_by_tree = []

    for t, tree in enumerate(forest.estimators_):
        oob_indices = forest.oob_indices_list_[t]
        preds = tree.predict(X[oob_indices])
        tree_oob = {}
        for local_idx, global_idx in enumerate(oob_indices):
            tree_oob[global_idx] = preds[local_idx]
        oob_preds_by_tree.append(tree_oob)

    n_estimators = len(forest.estimators_)

    step = max(1, n_estimators // 50)
    tree_counts = list(range(5, n_estimators + 1, step))
    if n_estimators not in tree_counts:
        tree_counts.append(n_estimators)

    oob_scores = []
    for m in tree_counts:
        sample_preds = [[] for _ in range(n_samples)]
        for t in range(m):
            tree_oob = oob_preds_by_tree[t]
            for idx, val in tree_oob.items():
                sample_preds[idx].append(val)

        valid_indices = []
        aggregated_preds = []
        for i in range(n_samples):
            if len(sample_preds[i]) > 0:
                valid_indices.append(i)
                aggregated_preds.append(forest._aggregate_oob(sample_preds[i]))

        if len(valid_indices) > 0:
            score = forest._evaluate_oob(y[valid_indices], np.array(aggregated_preds))
            oob_scores.append(score)
        else:
            oob_scores.append(0.0)

    return tree_counts, oob_scores

def compute_train_test_scores_vs_trees(forest, X_train, y_train, X_test, y_test):

    train_preds = np.array([tree.predict(X_train) for tree in forest.estimators_])
    test_preds = np.array([tree.predict(X_test) for tree in forest.estimators_])

    n_estimators = len(forest.estimators_)
    step = max(1, n_estimators // 50)
    tree_counts = list(range(1, n_estimators + 1, step))
    if n_estimators not in tree_counts:
        tree_counts.append(n_estimators)

    train_scores = []
    test_scores = []

    for m in tree_counts:
        m_train_preds = train_preds[:m]
        m_test_preds = test_preds[:m]

        agg_train = forest._aggregate_predictions(m_train_preds)
        agg_test = forest._aggregate_predictions(m_test_preds)

        if forest.criterion in ('gini', 'entropy'):
            train_scores.append(accuracy_score(y_train, agg_train))
            test_scores.append(accuracy_score(y_test, agg_test))
        else:
            train_scores.append(r2_score(y_train, agg_train))
            test_scores.append(r2_score(y_test, agg_test))

    return tree_counts, train_scores, test_scores

def plot_oob_convergence(forest, X_train, y_train, metric_name, save_dir):

    tree_counts, oob_scores = compute_oob_scores_vs_trees(forest, X_train, y_train)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tree_counts, oob_scores, color=SECONDARY_COLOR, linewidth=2.5, label='OOB Score')
    ax.axhline(y=oob_scores[-1], color=ACCENT_COLOR, linestyle='--', alpha=0.8,
               label=f'Final: {oob_scores[-1]:.4f}')

    ax.set_title('Out-of-Bag (OOB) Score Convergence', pad=15, color=DARK_GRAY, fontweight='semibold')
    ax.set_xlabel('Number of Trees (n_estimators)', color=DARK_GRAY)
    ax.set_ylabel(f'OOB Score ({metric_name})', color=DARK_GRAY)
    ax.set_facecolor(LIGHT_BG)
    ax.legend(frameon=True, facecolor='white')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(DARK_GRAY)
    ax.spines['bottom'].set_color(DARK_GRAY)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, 'a_oob_convergence.png'), bbox_inches='tight')
    plt.close()

def plot_variance_comparison(single_tree_scores, forest_scores, metric_name, save_dir):

    fig, ax = plt.subplots(figsize=(8, 5))

    data = [single_tree_scores, forest_scores]
    labels = ['Single Decision Tree', 'Random Forest']

    box = ax.boxplot(data, labels=labels, patch_artist=True, widths=0.4,
                     medianprops=dict(color=ACCENT_COLOR, linewidth=2),
                     flierprops=dict(marker='o', markerfacecolor=ACCENT_COLOR, markersize=6, linestyle='none'))

    colors = [PRIMARY_COLOR, SECONDARY_COLOR]
    for patch, color in zip(box['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor(DARK_GRAY)

    for idx, scores in enumerate(data, start=1):
        x = np.random.normal(idx, 0.04, size=len(scores))
        ax.scatter(x, scores, color=DARK_GRAY, alpha=0.5, edgecolor='black', s=25, zorder=3)

    ax.set_title('Variance Comparison: Single Tree vs. Random Forest', pad=15, color=DARK_GRAY, fontweight='semibold')
    ax.set_ylabel(f'Test Performance ({metric_name})', color=DARK_GRAY)
    ax.set_facecolor(LIGHT_BG)

    for idx, scores in enumerate(data):
        mean_val = np.mean(scores)
        std_val = np.std(scores)
        ax.text(idx + 0.23, mean_val, f'Mean: {mean_val:.4f}\nStd: {std_val:.4f}', 
                verticalalignment='center', color=DARK_GRAY, fontsize=9, fontweight='semibold')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(DARK_GRAY)
    ax.spines['bottom'].set_color(DARK_GRAY)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, 'b_variance_comparison.png'), bbox_inches='tight')
    plt.close()

def plot_feature_importances(importances, feature_names, save_dir):

    indices = np.argsort(importances)
    sorted_importances = importances[indices]
    sorted_names = [feature_names[i] for i in indices]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(range(len(importances)), sorted_importances, color=SECONDARY_COLOR, edgecolor=DARK_GRAY, height=0.6)

    ax.set_yticks(range(len(importances)))
    ax.set_yticklabels(sorted_names, fontweight='semibold', color=DARK_GRAY)

    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, f'{width:.3f}', 
                va='center', ha='left', fontsize=9, color=DARK_GRAY, fontweight='bold')

    ax.set_title('Feature Importance (Mean Decrease in Impurity)', pad=15, color=DARK_GRAY, fontweight='semibold')
    ax.set_xlabel('Relative Importance', color=DARK_GRAY)
    ax.set_facecolor(LIGHT_BG)
    ax.set_xlim(0, max(importances) * 1.2)

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(DARK_GRAY)
    ax.spines['bottom'].set_color(DARK_GRAY)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, 'c_feature_importance.png'), bbox_inches='tight')
    plt.close()

def plot_train_test_overfitting(forest, X_train, y_train, X_test, y_test, metric_name, save_dir):

    tree_counts, train_scores, test_scores = compute_train_test_scores_vs_trees(
        forest, X_train, y_train, X_test, y_test
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tree_counts, train_scores, color=PRIMARY_COLOR, linewidth=2.5, label='Train Score')
    ax.plot(tree_counts, test_scores, color=ACCENT_COLOR, linewidth=2.5, label='Test Score')

    ax.set_title('Train vs. Test Performance vs. Forest Size', pad=15, color=DARK_GRAY, fontweight='semibold')
    ax.set_xlabel('Number of Trees (n_estimators)', color=DARK_GRAY)
    ax.set_ylabel(f'Performance ({metric_name})', color=DARK_GRAY)
    ax.set_facecolor(LIGHT_BG)
    ax.legend(frameon=True, facecolor='white')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color(DARK_GRAY)
    ax.spines['bottom'].set_color(DARK_GRAY)

    plt.tight_layout()
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, 'd_train_test_overfitting.png'), bbox_inches='tight')
    plt.close()
