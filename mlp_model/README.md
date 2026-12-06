# Simple MLP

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

## Comparison with the CNN

The shared [MLP–CNN comparison report, table and plot](../results) are stored in the repository-level `results/` directory, separately from both models.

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

The `results/` directory contains the MLP weights, validation reference labels and predictions, loss history, and metrics. The shared comparison table, CNN result provenance and comparison plot are in [`../results`](../results). MLP plots are generated from the model-specific files. Runs on a different runtime may show small numerical differences.
