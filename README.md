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
- `models/bert.py` contains the pretrained BERT regression model definition.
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

The project uses the dataset's provided train/test split and reserves 10% of
the training data as validation data. The BERT model is included as the next
planned comparison because it requires downloading pretrained weights on its
first use.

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
