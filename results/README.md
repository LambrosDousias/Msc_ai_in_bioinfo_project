# MLP–CNN comparison results

This shared directory contains the validation comparison, separately from both model implementations.

| Model | AUROC | Average precision | Accuracy | F1 | MCC |
|---|---:|---:|---:|---:|---:|
| MLP, recomputed from predictions | 0.614 | 0.611 | 0.575 | 0.598 | 0.150 |
| CNN, saved notebook output | 0.845 | 0.865 | 0.775 | 0.760 | 0.554 |

**Source of the CNN results:** the values were taken from the saved validation evaluation output in the [collaborator's notebook at commit `c5180f6`](https://github.com/LambrosDousias/Msc_ai_in_bioinfo_project/blob/c5180f60404520bf50d2355c0da0e64d3fc42eaa/cnn_model/mirna_cnn.ipynb), cell index 15 using zero-based numbering. CNN metrics are reported there to three decimal places. The CNN README contains slightly different values; this report consistently uses the notebook output.

**Comparison limitation:** the original CNN predictions and checkpoint for that run are not included in the repository. CNN results are therefore presented as **reported**, rather than independently recomputed. The code defines the same split procedure, but the exact CNN validation IDs from the saved run cannot be cross-checked without `val_split.tsv`. The CNN was neither retrained nor modified for this comparison.

![MLP versus CNN validation comparison](mlp_vs_cnn.png)

The CNN has higher reported performance on all five metrics. The AUROC difference is approximately 0.231. One possible architectural explanation is that the CNN's convolutions and pooling capture local pairing patterns at different positions, whereas the MLP uses fully connected weights on the flattened input. This does not establish architecture as the sole cause of the performance difference.

For the MLP, the confusion matrix at threshold 0.5 is `[[421, 390], [302, 515]]`, with reference labels as rows and predictions as columns. Full-precision results are stored in [`MLP metrics`](../mlp_model/results/metrics.json).

The metric called `AUPRC` in the CNN evaluator is calculated with `average_precision_score`. For consistency, this report calls it **average precision (AP)**. No CNN ROC or PR curve was reconstructed from the rounded aggregate metrics.

## Files and reproduction

- [`comparison.csv`](comparison.csv): validation metrics for both models, including their source.
- [`mlp_vs_cnn.png`](mlp_vs_cnn.png): metric comparison and confusion matrices.
- [`cnn_reported_results.json`](cnn_reported_results.json): CNN notebook values and provenance.
- [`make_comparison.py`](make_comparison.py): regenerates the comparison from the saved model results.

From the repository root:

```bash
python3 -m pip install -r mlp_model/requirements.txt
python3 results/make_comparison.py
```

The MLP-specific weights, predictions and training history remain in [`mlp_model/results`](../mlp_model/results). The CNN implementation remains in [`cnn_model`](../cnn_model). This comparison does not train either model or evaluate the official test set.
