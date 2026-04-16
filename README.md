# Promoter Strength Prediction with CNN-Transformer

This repository contains code for promoter strength prediction using a CNN-Transformer model, fine-tuning on new datasets, batch prediction with a fine-tuned model, and sequence optimization with a genetic algorithm.

## Files

- `CNN+Transformer.py`: train the base CNN-Transformer model and save the best checkpoint based on validation loss.
- `Fine-tuning.py`: fine-tune the trained model on a new dataset and evaluate it on train, validation, and test splits.
- `predict_finetuned.py`: run batch prediction from a CSV file using the fine-tuned model.
- `GA.py`: generate candidate promoter sequences with a genetic algorithm guided by the trained model.

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Input Data Format

Training and fine-tuning CSV files should include at least these columns:

- `sequence`: DNA sequence
- `strength`: experimental promoter strength value

Batch prediction CSV files should include:

- `sequence` by default, or another column name passed with `-c/--sequence_column`

## Quick Start

### 1. Train the base model

```bash
python "CNN+Transformer.py"
```

Expected outputs include:

- `best_model.h5`
- `normalization_params.pkl`
- `training_history.png`
- `train_results.csv`
- `val_results.csv`
- `test_results.csv`

### 2. Fine-tune the model

```bash
python "Fine-tuning.py"
```

Expected outputs include:

- `cnn_transformer_finetuned.keras`
- `normalization_params_finetuned.pkl`
- `finetune_train_results.csv`
- `finetune_val_results.csv`
- `finetune_test_results.csv`

### 3. Predict from a CSV file

```bash
python predict_finetuned.py input.csv -o predictions.csv -c sequence
```

The output CSV will contain the original columns plus:

- `used_sequence`
- `normalized_prediction`
- `predicted_strength`

### 4. Run the genetic algorithm

Import and call `run_ga_minmax()` from `GA.py` in your own script or notebook.

## Reproducibility Notes

- Sequence length is fixed to `74`.
- DNA sequences are truncated to length `74` if longer.
- Shorter sequences are zero-padded during one-hot encoding.
- The base model and fine-tuned model both use Min-Max normalization parameters saved to `.pkl` files.

## Repository Preparation for Publication

Before public release, review:

- author names in `CITATION.cff`
- repository URL in `CITATION.cff`
- paper title in `CITATION.cff`
- license choice in `LICENSE`
- whether datasets and trained model files can be shared publicly

## Citation

If you use this code, please cite the associated paper and this repository. A starter citation file is provided in `CITATION.cff`.
