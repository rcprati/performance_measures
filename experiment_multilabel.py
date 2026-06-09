"""
Real multilabel experiment for the indicator-matrix framework paper.

Demonstrates that:
  1. Exemplar-F1 (theoretically consistent with per-instance loss, §4.1)
     selects a different "best classifier" than macro-F1 (standard but
     inconsistent for per-instance evaluation).
  2. Macro-MCC (novel measure from Table 1) gives more stable rankings
     under label imbalance than macro-F1, consistent with its skew-
     invariance (Theorem 4).

Requirements:
    pip install scikit-learn scipy matplotlib pandas

Datasets (ARFF format, download from http://mulan.sourceforge.net/datasets-mlc.html):
    Recommended: emotions.arff  (593 examples, 72 features, 6 labels)
                 scene.arff     (2407 examples, 294 features, 6 labels)
                 yeast.arff     (2417 examples, 103 features, 14 labels)

Usage:
    python3 experiment_multilabel.py --dataset emotions.arff
    python3 experiment_multilabel.py --dataset emotions.arff --folds 10 --outdir ./figs
"""

import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.io import arff
from scipy.stats import kendalltau, rankdata

from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline

warnings.filterwarnings('ignore')

# ── SciencePlots-style settings (inline, no dependency) ────────────────────────
STYLE = {
    'figure.figsize': (7, 5),
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'font.family': 'serif',
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'lines.linewidth': 1.5,
    'grid.alpha': 0.3,
}
COLORS = ['#0C5DA5', '#FF2C00', '#FF9500', '#00B945', '#845B97', '#474747']


# ═══════════════════════════════════════════════════════════════════════════════
# Framework: indicator-matrix measures
# ═══════════════════════════════════════════════════════════════════════════════

def safe(num, den, fallback=0.0):
    return num / den if den > 1e-12 else fallback


# Binary measure functions  (operate on scalar tp/fp/fn/tn)
def _precision(tp, fp, fn, tn): return safe(tp, tp + fp)
def _recall(tp, fp, fn, tn):    return safe(tp, tp + fn)
def _specificity(tp, fp, fn, tn): return safe(tn, tn + fp)
def _f1(tp, fp, fn, tn):
    p, r = _precision(tp,fp,fn,tn), _recall(tp,fp,fn,tn)
    return safe(2*p*r, p+r)
def _ba(tp, fp, fn, tn):        return (_recall(tp,fp,fn,tn) + _specificity(tp,fp,fn,tn)) / 2
def _jaccard(tp, fp, fn, tn):   return safe(tp, tp + fp + fn)
def _mcc(tp, fp, fn, tn):
    d = np.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
    return safe(tp*tn - fp*fn, d)
def _hamming(tp, fp, fn, tn):   return safe(fp + fn, tp + fp + fn + tn)

MEASURES = {
    'Precision':  _precision,
    'Recall':     _recall,
    'F1':         _f1,
    'Jaccard':    _jaccard,
    'BA':         _ba,
    'MCC':        _mcc,
}


def compute_all(Y, Yh):
    """
    Y, Yh : (n, m) binary indicator matrices.
    Returns dict of {agg_measure: value} for all combinations.
    """
    TP = Y * Yh
    FP = (1 - Y) * Yh
    FN = Y * (1 - Yh)
    TN = (1 - Y) * (1 - Yh)

    results = {}

    for name, fn in MEASURES.items():
        # ── micro (Σ_1) ──────────────────────────────────────────────────────
        tp, fp, fn_, tn = TP.sum(), FP.sum(), FN.sum(), TN.sum()
        results[f'micro-{name}'] = fn(tp, fp, fn_, tn)

        # ── macro (Σ_m, column-wise) ─────────────────────────────────────────
        per_class = [fn(TP[:,j].sum(), FP[:,j].sum(), FN[:,j].sum(), TN[:,j].sum())
                     for j in range(Y.shape[1])]
        results[f'macro-{name}'] = np.mean(per_class)

        # ── exemplar (Σ_n, row-wise) ─────────────────────────────────────────
        per_ex = [fn(TP[i].sum(), FP[i].sum(), FN[i].sum(), TN[i].sum())
                  for i in range(Y.shape[0])]
        results[f'exemplar-{name}'] = np.mean(per_ex)

    # Additional standard measures
    results['Hamming-loss']     = _hamming(TP.sum(), FP.sum(), FN.sum(), TN.sum())
    results['Subset-accuracy']  = np.mean(np.all(Y == Yh, axis=1).astype(float))

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_arff_multilabel(path, n_labels):
    """Load a MULAN-format ARFF file. Last n_labels columns are labels."""
    data, meta = arff.loadarff(path)
    df = pd.DataFrame(data)
    # decode byte strings if needed
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.decode('utf-8').astype(float)
        else:
            df[col] = df[col].astype(float)
    X = df.iloc[:, :-n_labels].values
    Y = df.iloc[:, -n_labels:].values.astype(int)
    label_names = list(df.columns[-n_labels:])
    return X, Y, label_names


# ═══════════════════════════════════════════════════════════════════════════════
# Classifiers
# ═══════════════════════════════════════════════════════════════════════════════

def make_classifiers():
    return {
        'BR-LR':  MultiOutputClassifier(
                    Pipeline([('scaler', MinMaxScaler()),
                              ('clf', LogisticRegression(max_iter=1000, C=1.0))])),
        'BR-SVM': MultiOutputClassifier(
                    Pipeline([('scaler', MinMaxScaler()),
                              ('clf', SVC(kernel='rbf', C=1.0, probability=False))])),
        'BR-RF':  MultiOutputClassifier(
                    RandomForestClassifier(n_estimators=100, random_state=42)),
        'BR-kNN': MultiOutputClassifier(
                    Pipeline([('scaler', MinMaxScaler()),
                              ('clf', KNeighborsClassifier(n_neighbors=10))])),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Cross-validation
# ═══════════════════════════════════════════════════════════════════════════════

def run_cv(X, Y, classifiers, n_folds=10, seed=42):
    """
    Returns: dict {clf_name: dict {measure: mean_value}}
    """
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    results = {name: {} for name in classifiers}

    for clf_name, clf in classifiers.items():
        fold_results = []
        print(f'  Running {clf_name}...', end=' ', flush=True)
        for fold, (tr, te) in enumerate(kf.split(X)):
            clf.fit(X[tr], Y[tr])
            Yh = clf.predict(X[te])
            fold_results.append(compute_all(Y[te], Yh))
            print(f'{fold+1}', end=' ', flush=True)
        print()
        # Average across folds
        all_keys = fold_results[0].keys()
        results[clf_name] = {k: np.mean([fr[k] for fr in fold_results])
                             for k in all_keys}
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Figures
# ═══════════════════════════════════════════════════════════════════════════════

def ranking_table(results, measures_to_show, outpath):
    """
    Fig A: heatmap of classifier rankings under selected measures.
    Darker = higher rank (rank 1 = best).
    """
    clf_names  = list(results.keys())
    n_clf      = len(clf_names)
    n_measures = len(measures_to_show)

    # For measures where lower is better (Hamming), flip
    lower_is_better = {'Hamming-loss'}

    rank_matrix = np.zeros((n_measures, n_clf))
    value_matrix = np.zeros((n_measures, n_clf))
    for i, meas in enumerate(measures_to_show):
        vals = np.array([results[clf][meas] for clf in clf_names])
        value_matrix[i] = vals
        if meas in lower_is_better:
            rank_matrix[i] = rankdata(vals)           # lower val = rank 1
        else:
            rank_matrix[i] = rankdata(-vals)          # higher val = rank 1

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        cmap = plt.cm.RdYlGn_r   # rank 1 = green, rank n = red

        im = ax.imshow(rank_matrix, cmap=cmap, vmin=1, vmax=n_clf, aspect='auto')

        # Annotate with value and rank
        for i in range(n_measures):
            for j in range(n_clf):
                rank = int(rank_matrix[i, j])
                val  = value_matrix[i, j]
                ax.text(j, i, f'{val:.3f}\n(#{rank})',
                        ha='center', va='center', fontsize=7,
                        color='black' if rank_matrix[i,j] < n_clf * 0.7 else 'white')

        ax.set_xticks(range(n_clf))
        ax.set_xticklabels(clf_names, fontsize=8)
        ax.set_yticks(range(n_measures))

        # Colour-code measure labels by aggregation type
        yticklabels = []
        colours = []
        for m in measures_to_show:
            if m.startswith('micro'):
                yticklabels.append(m); colours.append(COLORS[0])
            elif m.startswith('macro'):
                yticklabels.append(m); colours.append(COLORS[1])
            elif m.startswith('exemplar'):
                yticklabels.append(m + '  ★'); colours.append(COLORS[2])
            else:
                yticklabels.append(m); colours.append('black')

        ax.set_yticklabels(yticklabels, fontsize=8)
        for ytick, col in zip(ax.get_yticklabels(), colours):
            ytick.set_color(col)

        # Horizontal lines separating aggregation groups
        for sep in [2, 5, 8]:   # after micro group, macro group, exemplar group
            if sep < n_measures:
                ax.axhline(sep - 0.5, color='white', lw=2)

        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        cb.set_label('Rank (1 = best)', fontsize=8)

        ax.set_title('Classifier rankings under different aggregation schemes\n'
                     '(★ = theoretically consistent with per-instance loss)',
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(outpath.replace('.pdf','_ranking.pdf'), bbox_inches='tight')
        fig.savefig(outpath.replace('.pdf','_ranking.png'), dpi=200, bbox_inches='tight')
    print(f'  Saved: {outpath.replace(".pdf","_ranking.png")}')
    return rank_matrix, clf_names, measures_to_show


def rank_correlation_heatmap(results, measures_to_show, outpath):
    """
    Fig B: Kendall's tau between all pairs of measures (rankings of classifiers).
    Shows which measures agree / disagree on classifier ordering.
    """
    clf_names = list(results.keys())
    lower_is_better = {'Hamming-loss'}
    n = len(measures_to_show)
    tau_matrix = np.zeros((n, n))

    for i, m1 in enumerate(measures_to_show):
        v1 = np.array([results[c][m1] for c in clf_names])
        if m1 in lower_is_better: v1 = -v1
        for j, m2 in enumerate(measures_to_show):
            v2 = np.array([results[c][m2] for c in clf_names])
            if m2 in lower_is_better: v2 = -v2
            tau, _ = kendalltau(v1, v2)
            tau_matrix[i, j] = tau

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(tau_matrix, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')

        for i in range(n):
            for j in range(n):
                ax.text(j, i, f'{tau_matrix[i,j]:.2f}',
                        ha='center', va='center', fontsize=7,
                        color='black' if abs(tau_matrix[i,j]) < 0.7 else 'white')

        ticks = range(n)
        short = [m.replace('exemplar-', 'ex-').replace('micro-','µ-').replace('macro-','M-')
                 for m in measures_to_show]
        ax.set_xticks(ticks); ax.set_xticklabels(short, rotation=45, ha='right', fontsize=7)
        ax.set_yticks(ticks); ax.set_yticklabels(short, fontsize=7)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Kendall's τ")
        ax.set_title("Rank correlation between measures (Kendall's τ)\n"
                     "τ = 1: always agree  |  τ = −1: always disagree", fontsize=9)
        fig.tight_layout()
        fig.savefig(outpath.replace('.pdf','_tau.pdf'), bbox_inches='tight')
        fig.savefig(outpath.replace('.pdf','_tau.png'), dpi=200, bbox_inches='tight')
    print(f'  Saved: {outpath.replace(".pdf","_tau.png")}')


def skew_stability_plot(X, Y, clf, n_bootstrap=30, outpath='fig_stability'):
    """
    Fig C: Macro-MCC vs macro-F1 rank stability as label imbalance increases.
    Progressively drops minority-label examples and recomputes rankings
    for several classifiers.

    Since this needs full re-runs, we approximate by subsampling the test
    predictions: use full CV predictions, then subsample test examples
    with different minority-label ratios.
    """
    from sklearn.model_selection import cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler

    # Build a dict of classifiers for this sub-experiment (faster)
    clfs = make_classifiers()
    n_labels = Y.shape[1]

    # Get full CV predictions for all classifiers
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    all_Yh = {}
    all_Y  = {}
    print('\n  Computing predictions for stability analysis...')
    for name, c in clfs.items():
        Yh_full = np.zeros_like(Y)
        Y_full  = np.zeros_like(Y)
        for tr, te in kf.split(X):
            c.fit(X[tr], Y[tr])
            Yh_full[te] = c.predict(X[te])
            Y_full[te]  = Y[te]
        all_Yh[name] = Yh_full
        all_Y[name]  = Y_full
        print(f'    {name} done')

    # For each label, compute label prevalence
    prev = Y.mean(axis=0)
    label_order = np.argsort(prev)  # from rarest to most common

    # Progressively remove examples where the rarest label = 1
    # (simulating increasing imbalance) and measure rank agreement
    ratios = np.linspace(0.1, 1.0, 15)  # fraction of minority-label examples to KEEP
    tau_mcc  = []  # Kendall's tau between macro-MCC and macro-F1 ranking
    tau_ba   = []  # Kendall's tau between macro-BA and macro-F1 ranking

    rarest_label = label_order[0]
    minority_idx = np.where(Y[:, rarest_label] == 1)[0]
    majority_idx = np.where(Y[:, rarest_label] == 0)[0]

    rng = np.random.default_rng(42)

    for ratio in ratios:
        n_keep = max(2, int(ratio * len(minority_idx)))
        kept   = rng.choice(minority_idx, size=n_keep, replace=False)
        idx    = np.concatenate([majority_idx, kept])

        clf_names = list(clfs.keys())
        mcc_vals  = []
        f1_vals   = []
        ba_vals   = []

        for name in clf_names:
            Y_sub  = all_Y[name][idx]
            Yh_sub = all_Yh[name][idx]
            r = compute_all(Y_sub, Yh_sub)
            mcc_vals.append(r['macro-MCC'])
            f1_vals.append(r['macro-F1'])
            ba_vals.append(r['macro-BA'])

        t1, _ = kendalltau(mcc_vals, f1_vals)
        t2, _ = kendalltau(ba_vals,  f1_vals)
        tau_mcc.append(t1)
        tau_ba.append(t2)

    minority_pct = [100 * ratio * len(minority_idx) / len(Y) for ratio in ratios]

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(minority_pct, tau_mcc, color=COLORS[1], lw=2, marker='o', ms=4,
                label='macro-MCC vs macro-$F_1$')
        ax.plot(minority_pct, tau_ba,  color=COLORS[2], lw=2, marker='s', ms=4,
                ls='--', label='macro-BA vs macro-$F_1$')
        ax.axhline(1.0, color='grey', ls=':', lw=1, label='Perfect agreement')
        ax.set_xlabel('Minority-label examples (% of dataset)')
        ax.set_ylabel("Kendall's τ with macro-$F_1$ ranking")
        ax.set_title('Ranking agreement with macro-$F_1$ as\n'
                     'minority-label proportion varies', fontsize=9)
        ax.set_ylim(-1.1, 1.15)
        ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(outpath + '_stability.pdf', bbox_inches='tight')
        fig.savefig(outpath + '_stability.png', dpi=200, bbox_inches='tight')
    print(f'  Saved: {outpath}_stability.png')


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

# Known label counts for common MULAN datasets
LABEL_COUNTS = {
    'emotions': 6,
    'scene':    6,
    'yeast':    14,
    'medical':  45,
    'bibtex':   159,
    'genbase':  27,
    'enron':    53,
}

def detect_n_labels(path):
    name = path.lower()
    for key, n in LABEL_COUNTS.items():
        if key in name:
            return n
    raise ValueError(f"Cannot detect label count for '{path}'. "
                     f"Pass --n_labels explicitly.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, help='Path to ARFF file')
    parser.add_argument('--n_labels', type=int, default=None,
                        help='Number of label columns (auto-detected for MULAN datasets)')
    parser.add_argument('--folds', type=int, default=10)
    parser.add_argument('--outdir', default='.')
    args = parser.parse_args()

    import os
    os.makedirs(args.outdir, exist_ok=True)
    outbase = os.path.join(args.outdir, 'fig_multilabel')

    n_labels = args.n_labels or detect_n_labels(args.dataset)
    print(f'\nLoading {args.dataset}  (n_labels={n_labels})...')
    X, Y, label_names = load_arff_multilabel(args.dataset, n_labels)
    print(f'  {X.shape[0]} examples, {X.shape[1]} features, {Y.shape[1]} labels')
    print(f'  Label prevalences: {Y.mean(axis=0).round(3)}')
    print(f'  Average labels per example: {Y.sum(axis=1).mean():.2f}')

    # ── Cross-validation ─────────────────────────────────────────────────────
    print(f'\nRunning {args.folds}-fold CV...')
    classifiers = make_classifiers()
    results = run_cv(X, Y, classifiers, n_folds=args.folds)

    # ── Print summary table ──────────────────────────────────────────────────
    key_measures = [
        'Hamming-loss', 'Subset-accuracy',
        'micro-F1',  'macro-F1',  'exemplar-F1',
        'micro-MCC', 'macro-MCC', 'exemplar-MCC',
        'macro-BA',  'exemplar-BA',
    ]
    print('\n── Results ──────────────────────────────────────────')
    header = f"{'Measure':<22}" + ''.join(f"  {c:>10}" for c in classifiers)
    print(header)
    print('-' * len(header))
    for m in key_measures:
        row = f"{m:<22}" + ''.join(f"  {results[c][m]:>10.4f}" for c in classifiers)
        print(row)

    # ── Figure A: ranking heatmap ────────────────────────────────────────────
    print('\nGenerating figures...')
    measures_for_ranking = [
        'micro-F1',  'micro-MCC',
        'macro-F1',  'macro-MCC',  'macro-BA',
        'exemplar-F1', 'exemplar-MCC', 'exemplar-BA',
        'Hamming-loss', 'Subset-accuracy',
    ]
    ranking_table(results, measures_for_ranking, outbase + '.pdf')

    # ── Figure B: rank correlation heatmap ───────────────────────────────────
    rank_correlation_heatmap(results, measures_for_ranking, outbase + '.pdf')

    # ── Figure C: stability under label imbalance ────────────────────────────
    skew_stability_plot(X, Y, classifiers, outpath=outbase)

    print('\nDone. Figures saved to', args.outdir)
    print('\nKey finding to highlight in the paper:')
    clf_names = list(classifiers.keys())
    # Find classifiers ranked best by macro-F1 vs exemplar-F1
    f1_macro_ranks   = rankdata([-results[c]['macro-F1']    for c in clf_names])
    f1_exemplar_ranks= rankdata([-results[c]['exemplar-F1'] for c in clf_names])
    mcc_macro_ranks  = rankdata([-results[c]['macro-MCC']   for c in clf_names])
    best_macro_f1    = clf_names[np.argmin(f1_macro_ranks)]
    best_exemplar_f1 = clf_names[np.argmin(f1_exemplar_ranks)]
    best_macro_mcc   = clf_names[np.argmin(mcc_macro_ranks)]
    print(f'  Best classifier by macro-F1:    {best_macro_f1}')
    print(f'  Best classifier by exemplar-F1: {best_exemplar_f1}')
    print(f'  Best classifier by macro-MCC:   {best_macro_mcc}')
    tau_f1, _  = kendalltau(f1_macro_ranks, f1_exemplar_ranks)
    tau_mcc, _ = kendalltau(f1_macro_ranks, mcc_macro_ranks)
    print(f"  Kendall's τ (macro-F1 vs exemplar-F1): {tau_f1:.3f}")
    print(f"  Kendall's τ (macro-F1 vs macro-MCC):   {tau_mcc:.3f}")


if __name__ == '__main__':
    main()
