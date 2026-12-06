# miRNA–Target Binding Prediction

This group project compares a convolutional neural network (CNN) and a simple multilayer perceptron (MLP) for miRNA–target binding prediction. Both models use only the miRNA and target-site sequences as inputs. The project includes model implementations, validation evaluation, plots, and a shared comparison report.

The project follows [Exercise 10 of ML Course 2026](https://github.com/palexiou/ML_Course_2026/blob/main/exercise_10.md).

## Team and contributions

| Team member | Contribution |
|---|---|
| **Lambros Dousias** | **MLP model** |
| **Stergios Manakas** | **CNN model** |

## What we do

1. Load the processed miRNA–target pairs from the Hejret 2023 dataset.
2. Encode each pair as a matrix of nucleotide pairing scores.
3. Train the CNN and MLP using a stratified training/validation split.
4. Evaluate predictions using AUROC, average precision, accuracy, F1, MCC, and confusion matrices.
5. Compare model performance and document the results and limitations.

## Repository structure

| Directory | Contents |
|---|---|
| [`cnn_model/`](cnn_model) | CNN notebook, model documentation, and independent evaluator. |
| [`mlp_model/`](mlp_model) | Simple PyTorch MLP, trained weights, validation predictions, and model-specific plots. |
| [`results/`](results) | Shared MLP–CNN comparison report, metric table, comparison plot, and result provenance. |

**[Open the model comparison and results](results/README.md).**

## Dataset

We use the processed `AGO2_CLASH_Hejret2023` data from [miRBench v7 on Zenodo](https://zenodo.org/records/20540907).

| Column | Meaning |
|---|---|
| `noncodingRNA` | miRNA sequence. |
| `gene` | Target-site sequence of 50 nucleotides, rather than a whole gene. |
| `label` | `1` for an observed binding pair; `0` for a synthetic negative pair. |

Only the two sequence columns are used as model inputs. Other columns, including `Nunique`, are excluded to avoid label leakage.

The official training file contains **8,140 pairs**. A stratified 80/20 split with seed 42 gives **6,512 training pairs** and **1,628 validation pairs**. The implementations use the same split procedure. The shared comparison covers validation performance; the official test set was not used for this MLP.

## Input representation and models

Each pair becomes a **50 × 26 pairing matrix**: target positions are rows and miRNA positions are columns. Matrix values are `1` for Watson–Crick pairs, `0.5` for G–T wobble pairs, and `0` for other combinations or padding. Shorter miRNAs are padded at the 3′ end.

- **CNN:** processes the matrix using convolutional layers and pooling to capture local pairing patterns.
- **MLP:** flattens the same matrix into 1,300 values and uses a **1300 → 32 → 1** network with ReLU and dropout.

Both models are implemented in **PyTorch** and use binary cross-entropy loss. Their detailed training settings and reproduction instructions are documented in the corresponding model directories.

## Running the project

Install the shared Python dependencies from the repository root:

```bash
python3 -m pip install -r mlp_model/requirements.txt
```

Download `AGO2_CLASH_Hejret2023_train.tsv.gz` from the linked Zenodo record. Train the MLP and generate its plots:

```bash
python3 mlp_model/mlp.py /path/to/AGO2_CLASH_Hejret2023_train.tsv.gz
python3 mlp_model/make_plots.py
```

To run the CNN notebook, follow the instructions in [`cnn_model/README.md`](cnn_model/README.md). To regenerate the shared comparison from the saved results:

```bash
python3 results/make_comparison.py
```

The MLP predictions can also be evaluated using the CNN project's independent evaluator:

```bash
python3 cnn_model/evaluate.py \
  mlp_model/results/mlp_validation_reference.tsv \
  mlp_model/results/mlp_validation_predictions.tsv
```

## Interpreting the comparison

MLP metrics are recomputed from its saved predictions. CNN metrics are taken from the saved validation output in the collaborator's notebook, because the predictions and checkpoint for that CNN run are not included in the repository. This distinction and the exact source of the reported values are documented in [`results/`](results).

Synthetic negatives are not experimental proof of absent binding. The random split can share miRNA or target sequences between training and validation, so the results do not establish generalization to unseen miRNA families or functional gene repression.
