# CS59300 NLP Formality Project

This repository studies whether neural NLP models can predict the continuous
formality score of a sentence. The Pavlick Formality Scores dataset uses scores
from -3 (very informal) to 3 (very formal).

## Dataset

The local copy is stored in `data/pavlick_formality/` and contains 9,274
training examples and 2,000 test examples. To download it again from the public
Hugging Face repository, run:

```bash
python3 download_dataset.py
```

## Project code

- `project_utils.py` contains shared cleaning, vocabulary, batching, and metric code.
- `models/cnn.py` contains the convolutional regression baseline.
- `models/bilstm.py` contains the bidirectional LSTM regression baseline.
- `models/bert.py` contains the pretrained DistilBERT regression model.
- `train_baseline.py` trains a leakage-safe TF-IDF plus Ridge regression
  baseline.
- `train_bert.py` fine-tunes and evaluates the DistilBERT regressor.
- `analyze_results.py` summarizes errors by target-formality range and sentence
  length.
- `train_models.py` trains and evaluates the word-level baselines.
- `plot_results.py` creates comparison figures from saved predictions and training history.

The evaluation uses the continuous regression metrics MAE, RMSE, and $R^2$.
Metrics are written to `results/`.

The word-level models train with MAE loss, Adam, a learning rate of 0.001,
and random seed 27. The default batch size is 64 and the default training
length is 5 epochs. Ten percent of the provided training split is reserved
for validation. The final epoch's weights are used for test evaluation; model
checkpointing and early stopping are not enabled.

## Baseline runs

Run the CNN baseline:

```bash
python3 train_models.py --model cnn --epochs 5
```

Run the BiLSTM baseline:

```bash
python3 train_models.py --model bilstm --epochs 5
```

Run the cached/pretrained DistilBERT comparison:

```bash
python3 train_bert.py --epochs 1 --batch-size 16
```

The BERT command uses the same split and continuous metrics as the word-level
models. It fine-tunes `distilbert-base-uncased` with AdamW and a learning rate
of `2e-5`; its exact configuration is saved in
`results/bert_experiment_config.json`. The first run downloads tokenizer and
model files if they are not already cached.

The project uses the dataset's provided train/test split and reserves 10% of
the training data as validation data. The BERT model is included as the contextual comparison. Its first run
requires downloading pretrained weights unless they are already cached.

## Classical baseline

The Update 2 comparison includes a non-neural baseline using word TF-IDF
unigrams/bigrams and character TF-IDF 3--5 grams followed by Ridge regression.
Both vectorizers are fit only on the non-test text. Five regularization values
are compared on the fixed validation split, selected by validation MAE, and
the selected model is refit on the training plus validation examples before
test evaluation:

```bash
python3 train_baseline.py
```

The command writes `results/linear_test_metrics.json`,
`results/linear_test_predictions.json`, and
`results/linear_experiment_config.json`. The configuration file records the
split sizes, candidate and selected regularization values, validation results,
feature count, and refitting protocol.

## Error analysis

After model prediction files have been generated, summarize the planned
target-range and sentence-length analyses with:

```bash
python3 analyze_results.py --results-dir results
```

This writes `results/error_analysis.json` with overall MAE/RMSE/bias, metrics
for informal/neutral/formal target ranges, metrics for three sentence-length
groups, and each model's observed prediction range.

## Reproducibility protocol

All current comparisons use the provided Pavlick train/test split, a 10%
validation sample from the training split, and random seed 27 unless a command
explicitly overrides it. The test split is not used for model selection.
Continuous regression metrics are MAE, RMSE, and $R^2$; lower MAE/RMSE and
higher $R^2$ are better. Results should not be described as three-bin
classification results unless a separate binning rule and classification
metrics have been implemented.

## Comparison figures

After running both baseline models, create the metric, prediction, residual,
model-disagreement, and training-history figures with:

```bash
python3 plot_results.py --results-dir results --output-dir figures
```

The training commands save the per-example predictions and epoch history used
by these figures alongside the test metrics:

- `results/<model>_test_metrics.json` contains MAE, RMSE, and $R^2$.
- `results/<model>_test_predictions.json` contains sentence-level targets,
  predictions, and errors.
- `results/<model>_training_history.json` contains validation MAE, RMSE, and
  $R^2$ for each epoch.
- `figures/` contains the generated PNG comparison figures.

## Current Update 2 results

The current saved comparison uses seed 27 and the fixed 10% validation split.
CNN and BiLSTM use five epochs; the initial DistilBERT run uses one epoch on
CPU. These are single-run results and should be replaced or supplemented with
multi-seed summaries before the final paper:

| Model | Epochs | MAE | RMSE | $R^2$ |
|---|---:|---:|---:|---:|
| TF-IDF + Ridge | n/a | 0.731 | 0.907 | 0.531 |
| CNN | 5 | 0.770 | 0.966 | 0.468 |
| BiLSTM | 5 | 0.774 | 0.981 | 0.452 |
| DistilBERT | 1 | 0.627 | 0.775 | 0.657 |

The BERT result is promising but is not yet a controlled training-budget
comparison. The next experiment is to repeat the core models across additional
seeds and use the same reported training protocol when drawing conclusions.
