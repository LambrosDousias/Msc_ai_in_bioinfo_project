# Simple MLP and comparison with the CNN

The MLP uses **the same sequence representation and split definition as the CNN** in [`cnn_model`](../cnn_model). It has one hidden layer with 32 neurons and is trained with PyTorch.

## Data and input representation

The input file is `AGO2_CLASH_Hejret2023_train.tsv.gz` from [miRBench v7 on Zenodo](https://zenodo.org/records/20540907). The only model inputs are the `gene` and `noncodingRNA` sequences. The `label` column is the target: an observed pair (`1`) or a synthetic negative (`0`). The remaining columns are not used.

Each pair is represented as a **50 × 26 matrix**, with target positions as rows and miRNA positions as columns:

- `1`: a Watson–Crick pair, A–T or C–G, in either order.
- `0.5`: a G–T wobble pair, in either order, corresponding to GU in RNA notation.
- `0`: any other combination or padding.

Shorter miRNAs are padded with zeros at the 3′ end to reach 26 positions. Both sequences remain in the 5′→3′ direction. The MLP **flattens** the matrix into 1,300 values, preserving the values and their fixed positional order. On the validation sequences, the encoding was checked to produce exactly the same matrix as the CNN encoder.

## Model and training

```python
model = nn.Sequential(
    nn.Linear(1300, 32),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(32, 1),
)
```

| Setting | Value |
|---|---|
| MLP parameters | 41,665 |
| Split | `train_test_split(test_size=0.2, stratify=label, random_state=42)` |
| Training / validation | 6,512 / 1,628 pairs |
| Loss | `BCEWithLogitsLoss` |
| Optimizer | Adam, learning rate `0.001` |
| Batch size | 64 |
| Maximum epochs / patience | 50 / 5 |
| Checkpoint selection | Lowest validation loss |
| Selected epoch / stopping epoch | 3 / 8, using one-based numbering |
| Evaluation threshold | 0.5 |

The model outputs a logit, which is converted to a score using sigmoid for evaluation. Training loss was recorded in `eval` mode, with dropout disabled. Adding loss logging was verified to preserve exactly the same weights and validation predictions as the original run of this simple MLP.

![MLP learning curve](figures/learning_curve.png)

Validation loss reaches its minimum at epoch 3 and then increases while training loss continues to decrease. The weights from epoch 3 are therefore used for evaluation.

## MLP–CNN validation comparison

| Model | AUROC | Average precision | Accuracy | F1 | MCC |
|---|---:|---:|---:|---:|---:|
| MLP, recomputed from predictions | 0.614 | 0.611 | 0.575 | 0.598 | 0.150 |
| CNN, saved notebook output | 0.845 | 0.865 | 0.775 | 0.760 | 0.554 |

**Source of the CNN results:** the values were taken from the saved validation evaluation output in the [collaborator's notebook at commit `c5180f6`](https://github.com/LambrosDousias/Msc_ai_in_bioinfo_project/blob/c5180f60404520bf50d2355c0da0e64d3fc42eaa/cnn_model/mirna_cnn.ipynb), cell index 15 using zero-based numbering. CNN metrics are reported there to three decimal places. The CNN README contains slightly different values; this report consistently uses the notebook output.

**Comparison limitation:** the original CNN predictions and checkpoint for that run are not included in the repository. CNN results are therefore presented as **reported**, rather than independently recomputed. The code defines the same split procedure, but the exact CNN validation IDs from the saved run cannot be cross-checked without `val_split.tsv`. The CNN was neither retrained nor modified for this comparison.

![MLP versus CNN validation comparison](figures/mlp_vs_cnn.png)

The CNN has higher reported performance on all five metrics. The AUROC difference is approximately 0.231. One possible architectural explanation is that the CNN's convolutions and pooling capture local pairing patterns at different positions, whereas the MLP uses fully connected weights on the flattened input. This does not establish architecture as the sole cause of the performance difference.

For the MLP, the confusion matrix at threshold 0.5 is `[[421, 390], [302, 515]]`, with reference labels as rows and predictions as columns. Full-precision results are stored in [`results/metrics.json`](results/metrics.json).

The metric called `AUPRC` in the CNN evaluator is calculated with `average_precision_score`. For consistency, this report calls it **average precision (AP)**. No CNN ROC or PR curve was reconstructed from the rounded aggregate metrics.

![MLP ROC and precision–recall](figures/roc_precision_recall.png)

## Limitations

- One run with seed 42 and one validation split. Statistical significance and uncertainty in the MLP–CNN difference have not been estimated.
- The random split allows the same miRNA or target sequence to appear in both training and validation. Generalization to unseen miRNA families has not been established.
- Negatives are synthetic. The score concerns the benchmark label and does not establish a physiological binding probability or functional gene repression.
- The official test set was not used for this MLP. This comparison covers validation only. The CNN notebook already contains saved test results, even though its current flag is `RUN_TEST=False`.

## Reproduction

From the repository root:

```bash
python3 -m pip install -r mlp_model/requirements.txt
python3 mlp_model/mlp.py /path/to/AGO2_CLASH_Hejret2023_train.tsv.gz
python3 mlp_model/make_plots.py
```

The training file is available on [Zenodo](https://zenodo.org/records/20540907). Verified MD5: `55f1fbc97234cb3747ca7480b2ef70c6`. The input SHA256 and the software versions used for the run are recorded in [`results/run_info.json`](results/run_info.json).

Predictions use the format accepted by the collaborator's independent evaluator. To evaluate them with the same code:

```bash
python3 cnn_model/evaluate.py \
  mlp_model/results/mlp_validation_reference.tsv \
  mlp_model/results/mlp_validation_predictions.tsv
```

The `results/` directory contains weights, validation reference labels and predictions, loss history, metrics, and the provenance record for the CNN results. [`comparison.csv`](results/comparison.csv) contains the comparison table. Plots are generated from these files. Runs on a different runtime may show small numerical differences.
