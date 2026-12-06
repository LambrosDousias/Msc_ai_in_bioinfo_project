"""Run: python mlp.py AGO2_CLASH_Hejret2023_train.tsv.gz

One small MLP, using the same pairing matrix and split as the colleague's CNN.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split
import sklearn
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                            f1_score, matthews_corrcoef, roc_auc_score)


def encode(data):
    # Same input as the CNN: 50 target positions × 26 miRNA positions.
    # 1 = Watson–Crick pair, 0.5 = GU wobble, 0 = mismatch or padding.
    idx = {base: i for i, base in enumerate('ACGT')}
    pair = np.zeros((5, 5), dtype=np.float32)
    for a, b, value in [('A', 'T', 1), ('T', 'A', 1), ('C', 'G', 1),
                         ('G', 'C', 1), ('G', 'T', 0.5), ('T', 'G', 0.5)]:
        pair[idx[a], idx[b]] = value
    if not data.gene.str.fullmatch('[ACGT]{50}').fillna(False).all():
        raise ValueError('Expected target sequences of exactly 50 ACGT bases.')
    if not data.noncodingRNA.str.fullmatch('[ACGT]{1,26}').fillna(False).all():
        raise ValueError('Expected miRNA sequences of 1–26 ACGT bases; no truncation.')
    target = np.array([[idx[c] for c in seq] for seq in data.gene])
    mirna = np.array([[idx.get(c, 4) for c in seq.ljust(26, 'N')] for seq in data.noncodingRNA])
    matrix = pair[target[:, :, None], mirna[:, None, :]]
    return torch.from_numpy(matrix).flatten(start_dim=1)  # 1,300 inputs


def main(path):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    data = pd.read_csv(path, sep='\t', usecols=['noncodingRNA', 'gene', 'label'])
    if set(data.label) != {0, 1} or data.duplicated(['noncodingRNA', 'gene']).any():
        raise ValueError('Expected binary labels and unique sequence pairs.')
    train, val = train_test_split(data, test_size=0.2, stratify=data.label, random_state=42)
    x_train, x_val = encode(train), encode(val)
    y_train = torch.tensor(train.label.to_numpy(), dtype=torch.float32)
    y_val = torch.tensor(val.label.to_numpy(), dtype=torch.float32)

    model = nn.Sequential(
        nn.Linear(1300, 32), nn.ReLU(), nn.Dropout(0.3), nn.Linear(32, 1)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()
    best_loss, best_epoch, best_weights = float('inf'), 0, None
    history = []

    for epoch in range(1, 51):
        model.train()
        for batch in torch.randperm(len(train)).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_train[batch]).squeeze(1), y_train[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss = loss_fn(model(x_train).squeeze(1), y_train).item()
            val_loss = loss_fn(model(x_val).squeeze(1), y_val).item()
        history.append(dict(epoch=epoch, training_bce=train_loss, validation_bce=val_loss))
        print(f'Epoch {epoch}: validation loss {val_loss:.4f}', flush=True)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_weights = deepcopy(model.state_dict())
        if epoch - best_epoch >= 5:
            break

    model.load_state_dict(best_weights)
    model.eval()
    with torch.no_grad():
        scores = model(x_val).squeeze(1).sigmoid().numpy()
    print(f'Best epoch: {best_epoch}')
    print(f'Validation ROC-AUC: {roc_auc_score(y_val, scores):.4f}')
    print(f'Validation AP: {average_precision_score(y_val, scores):.4f}')
    print(f'Validation accuracy: {accuracy_score(y_val, scores >= 0.5):.4f}')
    print(f'Validation F1: {f1_score(y_val, scores >= 0.5):.4f}')
    output = Path(__file__).parent / 'results'
    output.mkdir(exist_ok=True)
    torch.save(model.state_dict(), output / 'mlp.pt')
    val.to_csv(output / 'mlp_validation_reference.tsv', sep='\t', index=False)
    val[['gene', 'noncodingRNA']].assign(score=scores).to_csv(
        output / 'mlp_validation_predictions.tsv', sep='\t', index=False)
    pd.DataFrame(history).to_csv(output / 'history.csv', index=False)
    metrics = dict(roc_auc=float(roc_auc_score(y_val, scores)),
                   average_precision=float(average_precision_score(y_val, scores)),
                   accuracy=float(accuracy_score(y_val, scores >= 0.5)),
                   f1=float(f1_score(y_val, scores >= 0.5)),
                   mcc=float(matthews_corrcoef(y_val, scores >= 0.5)),
                   confusion_matrix=confusion_matrix(y_val, scores >= 0.5, labels=[0, 1]).tolist())
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    info = dict(seed=42, n_training=len(train), n_validation=len(val), threshold=0.5,
                architecture='1300 -> 32 -> 1; ReLU; dropout 0.3',
                parameters=sum(p.numel() for p in model.parameters()),
                optimizer='Adam', learning_rate=0.001, batch_size=64,
                max_epochs=50, patience=5, selected_epoch=best_epoch,
                best_validation_bce=best_loss, executed_epochs=len(history),
                checkpoint_selection='minimum validation BCE', device='CPU', threads=2,
                training_file_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                official_test_used_for_this_mlp=False)
    (output / 'run_info.json').write_text(json.dumps(info, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', help='Official training .tsv.gz file')
    main(parser.parse_args().data)
