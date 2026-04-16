# Reproduce the Paper Results

This document provides a basic workflow for reproducing the computational results associated with this repository.

## 1. Environment setup

Install the required packages:

```bash
pip install -r requirements.txt
```

## 2. Prepare data

Place the training and fine-tuning data files in the repository directory.

Expected files:

- `Youdata.csv`: dataset for base model training
- `newdata.csv`: dataset for fine-tuning

Required columns:

- `sequence`
- `strength`

## 3. Train the base model

```bash
python "CNN+Transformer.py"
```

Main outputs:

- `best_model.h5`
- `normalization_params.pkl`
- `training_history.png`
- `train_results.csv`
- `val_results.csv`
- `test_results.csv`

## 4. Fine-tune the model

```bash
python "Fine-tuning.py"
```

Main outputs:

- `cnn_transformer_finetuned.keras`
- `normalization_params_finetuned.pkl`
- `finetune_train_results.csv`
- `finetune_val_results.csv`
- `finetune_test_results.csv`
- `finetune_results.png`

## 5. Predict new sequences from CSV

```bash
python predict_finetuned.py input.csv -o predictions.csv -c sequence
```

## 6. Run GA-based sequence generation

Use `GA.py` from a Python session or notebook and call:

```python
from GA import run_ga_minmax

df = run_ga_minmax(
    model_path="cnn_transformer_finetuned.keras",
    scaler_path="normalization_params_finetuned.pkl"
)
```

## 7. Record reproducibility information

For publication, also record:

- Python version
- TensorFlow version
- Operating system
- hardware used for training
- random seed settings, if applied in later experiments

## 8. Paper-specific metadata to fill in

Before release, replace placeholders in:

- `README.md`
- `CITATION.cff`
- repository URL
- author names
- final paper title
