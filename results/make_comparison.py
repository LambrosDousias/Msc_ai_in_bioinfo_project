"""Compare saved MLP metrics with the reported CNN notebook results."""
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
from sklearn.metrics import ConfusionMatrixDisplay


def main():
    mlp_results = ROOT.parent / 'mlp_model' / 'results'
    mlp = json.loads((mlp_results / 'metrics.json').read_text())
    cnn_source = json.loads((ROOT / 'cnn_reported_results.json').read_text())
    cnn = cnn_source['metrics']
    reference = pd.read_csv(mlp_results / 'mlp_validation_reference.tsv', sep='\t')
    assert len(reference) == cnn_source['n_validation']
    plt.rcParams.update({'font.size': 10, 'font.family': 'DejaVu Sans',
                         'axes.spines.top': False, 'axes.spines.right': False})
    orange, blue = '#C45A35', '#2878A3'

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
    fig.savefig(ROOT / 'mlp_vs_cnn.png', dpi=200)
    plt.close(fig)
    pd.DataFrame([dict(model='MLP', source='recomputed probabilities', **{k: mlp[k] for k in keys}),
                  dict(model='CNN', source='notebook output, 3 decimals', **{k: cnn[k] for k in keys})]
                 ).to_csv(ROOT / 'comparison.csv', index=False)
    print(ROOT)


if __name__ == '__main__':
    main()
