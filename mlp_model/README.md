# Απλό MLP και σύγκριση με το CNN

Το MLP χρησιμοποιεί **την ίδια αναπαράσταση αλληλουχιών και τον ίδιο ορισμό split με το CNN** του φακέλου [`cnn_model`](../cnn_model). Έχει ένα κρυφό layer 32 νευρώνων και εκπαιδεύεται με PyTorch.

## Δεδομένα και είσοδος

Χρησιμοποιείται το `AGO2_CLASH_Hejret2023_train.tsv.gz` από το [miRBench v7 στο Zenodo](https://zenodo.org/records/20540907). Οι μόνες είσοδοι είναι οι αλληλουχίες `gene` και `noncodingRNA`. Το `label` είναι ο στόχος: παρατηρημένο ζεύγος (`1`) ή συνθετικό αρνητικό (`0`). Δεν χρησιμοποιούνται οι υπόλοιπες στήλες.

Για κάθε ζεύγος δημιουργείται πίνακας **50 × 26**, με θέσεις του target στις γραμμές και θέσεις του miRNA στις στήλες:

- `1`: Watson–Crick pair, A–T ή C–G, και αντίστροφα.
- `0.5`: G–T wobble, και αντίστροφα, που αντιστοιχεί σε GU στη γραφή RNA.
- `0`: άλλος συνδυασμός ή padding.

Το miRNA συμπληρώνεται με μηδενικά στο 3′ άκρο έως 26 θέσεις. Και οι δύο αλληλουχίες παραμένουν σε κατεύθυνση 5′→3′. Το MLP κάνει **flatten** του πίνακα σε 1.300 αριθμούς. Οι τιμές και η σταθερή σειρά των θέσεων διατηρούνται. Για τα πραγματικά δεδομένα του training, η κωδικοποίηση ελέγχθηκε ότι δίνει ακριβώς τον ίδιο πίνακα με τον encoder του CNN.

## Μοντέλο και training

```python
model = nn.Sequential(
    nn.Linear(1300, 32),
    nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(32, 1),
)
```

| Ρύθμιση | Τιμή |
|---|---|
| Παράμετροι MLP | 41.665 |
| Split | `train_test_split(test_size=0.2, stratify=label, random_state=42)` |
| Training / validation | 6.512 / 1.628 ζεύγη |
| Loss | `BCEWithLogitsLoss` |
| Optimizer | Adam, learning rate `0.001` |
| Batch size | 64 |
| Μέγιστο epochs / patience | 50 / 5 |
| Επιλογή checkpoint | Ελάχιστο validation loss |
| Επιλεγμένο epoch / διακοπή | 3 / 8, με αρίθμηση από το 1 |
| Threshold αξιολόγησης | 0,5 |

Η έξοδος του μοντέλου είναι logit και μετατρέπεται σε score μέσω sigmoid για την αξιολόγηση. Η καταγραφή του training loss έγινε σε `eval` mode, χωρίς ενεργό dropout. Η προσθήκη της καταγραφής επιβεβαιώθηκε ότι διατήρησε ακριβώς τα ίδια βάρη και validation predictions με την αρχική εκτέλεση αυτού του απλού MLP.

![MLP learning curve](figures/learning_curve.png)

Το validation loss έχει το μικρότερο σημείο στο epoch 3 και στη συνέχεια αυξάνεται, ενώ το training loss μειώνεται. Γι’ αυτό χρησιμοποιούνται τα βάρη του epoch 3.

## Σύγκριση MLP–CNN στο validation

| Μοντέλο | AUROC | Average precision | Accuracy | F1 | MCC |
|---|---:|---:|---:|---:|---:|
| MLP, επανυπολογισμένο από predictions | 0.614 | 0.611 | 0.575 | 0.598 | 0.150 |
| CNN, αποθηκευμένο output notebook | 0.845 | 0.865 | 0.775 | 0.760 | 0.554 |

**Προέλευση των CNN αποτελεσμάτων:** χρησιμοποιήθηκε το αποθηκευμένο output του validation evaluation στο [notebook του συνεργάτη, commit `c5180f6`](https://github.com/LambrosDousias/Msc_ai_in_bioinfo_project/blob/c5180f60404520bf50d2355c0da0e64d3fc42eaa/cnn_model/mirna_cnn.ipynb), cell index 15 με αρίθμηση από το μηδέν. Τα CNN scores δημοσιεύονται εκεί με τρία δεκαδικά. Το README του CNN έχει ελαφρώς διαφορετικά νούμερα· η παρούσα αναφορά χρησιμοποιεί αποκλειστικά το output του notebook.

**Όριο της σύγκρισης:** οι αρχικές CNN predictions και το checkpoint του συγκεκριμένου run δεν περιλαμβάνονται στο repository. Τα CNN αποτελέσματα επομένως παρατίθενται ως **αναφερόμενα**, όχι ως ανεξάρτητα επανυπολογισμένα. Ο ορισμός του split είναι κοινός βάσει κώδικα, αλλά τα ακριβή CNN validation IDs δεν μπορούν να διασταυρωθούν με το αποθηκευμένο run χωρίς το `val_split.tsv`. Δεν εκπαιδεύτηκε ξανά ούτε τροποποιήθηκε το CNN.

![MLP versus CNN validation comparison](figures/mlp_vs_cnn.png)

Το CNN έχει υψηλότερη αναφερόμενη επίδοση και στις πέντε μετρικές. Η διαφορά AUROC είναι περίπου 0,231. Μια πιθανή ερμηνεία από την αρχιτεκτονική είναι ότι τα convolutions και το pooling του CNN αξιοποιούν τοπικά pairing patterns σε διαφορετικές θέσεις, ενώ το MLP χρησιμοποιεί πλήρως συνδεδεμένα βάρη για το flattened input. Αυτό δεν αποδεικνύει ότι η αρχιτεκτονική είναι η μοναδική αιτία της διαφοράς.

Για το MLP, η confusion matrix στο threshold 0,5 είναι `[[421, 390], [302, 515]]`, με γραμμές τα πραγματικά labels και στήλες τις προβλέψεις. Τα ακριβή αποτελέσματα αποθηκεύονται στο [`results/metrics.json`](results/metrics.json).

Η μετρική που ονομάζεται `AUPRC` στον evaluator του CNN υπολογίζεται με `average_precision_score`. Για συνέπεια εδώ ονομάζεται **average precision (AP)**. Δεν έχει κατασκευαστεί ROC/PR καμπύλη για το CNN από τα στρογγυλοποιημένα συνολικά scores.

![MLP ROC and precision–recall](figures/roc_precision_recall.png)

## Περιορισμοί

- Μία εκτέλεση με seed 42 και ένα validation split. Δεν έχει εκτιμηθεί στατιστική σημαντικότητα ή αβεβαιότητα της διαφοράς MLP–CNN.
- Το random split επιτρέπει το ίδιο miRNA ή target sequence σε training και validation. Δεν τεκμηριώνεται γενίκευση σε άγνωστες οικογένειες miRNA.
- Τα αρνητικά είναι συνθετικά. Το score αφορά το benchmark label και δεν αποδεικνύει φυσιολογική πιθανότητα δέσμευσης ή λειτουργική καταστολή γονιδίου.
- Το official test δεν χρησιμοποιήθηκε για αυτό το MLP. Η παρούσα σύγκριση αφορά μόνο validation. Το CNN notebook περιέχει ήδη αποθηκευμένα test αποτελέσματα, ακόμη και αν η τρέχουσα τιμή του flag είναι `RUN_TEST=False`.

## Αναπαραγωγή

Από τη ρίζα του repository:

```bash
python3 -m pip install -r mlp_model/requirements.txt
python3 mlp_model/mlp.py /path/to/AGO2_CLASH_Hejret2023_train.tsv.gz
python3 mlp_model/make_plots.py
```

Το training αρχείο διατίθεται στο [Zenodo](https://zenodo.org/records/20540907). Επαληθευμένο MD5: `55f1fbc97234cb3747ca7480b2ef70c6`. Το SHA256 του input και οι πραγματικές εκδόσεις λογισμικού καταγράφονται στο [`results/run_info.json`](results/run_info.json).

Οι predictions χρησιμοποιούν το format του ανεξάρτητου evaluator του συνεργάτη. Για αξιολόγηση με τον ίδιο κώδικα:

```bash
python3 cnn_model/evaluate.py \
  mlp_model/results/mlp_validation_reference.tsv \
  mlp_model/results/mlp_validation_predictions.tsv
```

Στο `results/` υπάρχουν βάρη, validation reference/predictions, ιστορικό loss, μετρικές και η καταγραφή προέλευσης των CNN αποτελεσμάτων. Το [`comparison.csv`](results/comparison.csv) περιέχει τον συγκριτικό πίνακα. Τα plots παράγονται από αυτά τα αρχεία. Η εκτέλεση σε διαφορετικό runtime μπορεί να εμφανίσει μικρές αριθμητικές διαφορές.
