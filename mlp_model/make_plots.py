"""Plot the MLP run and compare its metrics with the saved CNN notebook output."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                            precision_recall_curve, roc_auc_score, roc_curve)


def main():
    results, figures = ROOT / 'results', ROOT / 'figures'
    figures.mkdir(exist_ok=True)
    mlp = json.loads((results / 'metrics.json').read_text())
    cnn_source = json.loads((results / 'cnn_reported_results.json').read_text())
    cnn = cnn_source['metrics']
    info = json.loads((results / 'run_info.json').read_text())
    history = pd.read_csv(results / 'history.csv')
    reference = pd.read_csv(results / 'mlp_validation_reference.tsv', sep='\t')
    predictions = pd.read_csv(results / 'mlp_validation_predictions.tsv', sep='\t')
    assert reference[['gene', 'noncodingRNA']].equals(predictions[['gene', 'noncodingRNA']])
    y, scores = reference.label, predictions.score
    assert np.isclose(roc_auc_score(y, scores), mlp['roc_auc'])
    assert len(reference) == cnn_source['n_validation']
    plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans',
                         'axes.spines.top': False, 'axes.spines.right': False})
    orange, blue = '#C45A35', '#2878A3'

    fig, ax = plt.subplots(figsize=(7, 4), layout='constrained')
    ax.plot(history.epoch, history.training_bce, color=blue, label='Training (eval mode)')
    ax.plot(history.epoch, history.validation_bce, color=orange, label='Validation')
    ax.axvline(info['selected_epoch'], color='gray', ls='--', label=f"Selected epoch: {info['selected_epoch']}")
    ax.set(title='Simple MLP: training and validation loss', xlabel='Epoch', ylabel='Binary cross-entropy')
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(figures / 'learning_curve.png', dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    fpr, tpr, _ = roc_curve(y, scores)
    precision, recall, _ = precision_recall_curve(y, scores)
    axes[0].plot(fpr, tpr, color=orange, label=f'MLP AUROC: {roc_auc_score(y, scores):.3f}')
    axes[0].plot([0, 1], [0, 1], '--', color='gray', label='Chance ranking')
    axes[1].plot(recall, precision, color=orange, label=f'MLP AP: {average_precision_score(y, scores):.3f}')
    axes[1].axhline(y.mean(), color='gray', ls='--', label=f'Positive fraction: {y.mean():.3f}')
    axes[0].set(title='MLP ROC', xlabel='False positive rate', ylabel='True positive rate')
    axes[1].set(title='MLP precision–recall', xlabel='Recall', ylabel='Precision')
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(frameon=False, loc='lower right' if ax is axes[0] else 'lower left')
        ax.grid(alpha=0.2)
    fig.suptitle('MLP validation predictions | n = 1,628')
    fig.savefig(figures / 'roc_precision_recall.png', dpi=200)
    plt.close(fig)

    keys = ['roc_auc', 'average_precision', 'accuracy', 'f1', 'mcc']
    labels = ['AUROC', 'Average precision', 'Accuracy', 'F1', 'MCC']
    fig = plt.figure(figsize=(11, 8), layout='constrained')
    grid = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(grid[0, :])
    positions = np.arange(len(keys))
    bars = ax.bar(positions - 0.19, [mlp[k] for k in keys], width=0.38, color=orange, label='MLP: recomputed')
    ax.bar_label(bars, fmt='%.3f', padding=3)
    bars = ax.bar(positions + 0.19, [cnn[k] for k in keys], width=0.38, color=blue, hatch='//', label='CNN: notebook-reported')
    ax.bar_label(bars, fmt='%.3f', padding=3)
    ax.set(xticks=positions, xticklabels=labels, ylim=(0, 1), ylabel='Metric value')
    ax.legend(frameon=False, loc='upper right', ncols=2)
    ax.grid(axis='y', alpha=0.2)
    for column, (name, metrics) in enumerate([('MLP: recomputed', mlp), ('CNN: notebook-reported', cnn)]):
        ax = fig.add_subplot(grid[1, column])
        ConfusionMatrixDisplay(np.array(metrics['confusion_matrix']),
                               display_labels=['Synthetic negative', 'Observed pair']).plot(
            ax=ax, cmap='Blues', colorbar=False, values_format='d', im_kw={'vmin': 0, 'vmax': 817})
        ax.set_title(name + ' | threshold 0.5')
        ax.tick_params(labelsize=8)
    fig.suptitle('Validation comparison: simple MLP and existing CNN', fontsize=14)
    fig.savefig(figures / 'mlp_vs_cnn.png', dpi=200)
    plt.close(fig)
    pd.DataFrame([dict(model='MLP', source='recomputed probabilities', **{k: mlp[k] for k in keys}),
                  dict(model='CNN', source='notebook output, 3 decimals', **{k: cnn[k] for k in keys})]
                 ).to_csv(results / 'comparison.csv', index=False)
    print(figures)


if __name__ == '__main__':
    main()
