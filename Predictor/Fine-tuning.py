# fine_tune_with_minmax.py
# Fine-tune script using Min-Max normalization

import os
import numpy as np
import pandas as pd
import pickle
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import seaborn as sns

# --- Configuration ---
MODEL_PATH = 'best_model.h5'  # Previously saved model
NORM_PARAMS_PATH = 'normalization_params.pkl'  # Previously saved normalization parameters
NEW_DATA_CSV = 'newdata.csv'  # New training/fine-tuning data, must include 'sequence' and 'strength'
OUTPUT_NEW_MODEL = 'cnn_transformer_finetuned.keras'
OUTPUT_NEW_NORM_PARAMS = 'normalization_params_finetuned.pkl'

SEQ_LEN = 74  # Must stay consistent with the original training setup

VOCAB = {'A': 0, 'C': 1, 'G': 2, 'T': 3}

BATCH_SIZE = 16
EPOCHS = 100  # Number of fine-tuning epochs; adjust based on dataset size
VALIDATION_SPLIT = 0.1
TEST_SPLIT = 0.1
LEARNING_RATE = 1e-4  # Use a smaller learning rate for fine-tuning

print("=" * 70)
print("CNN-Attention Model Fine-tuning with Min-Max Normalization")
print("=" * 70)

# --- Check required files ---
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Cannot find model file: {MODEL_PATH}")
if not os.path.exists(NORM_PARAMS_PATH):
    raise FileNotFoundError(f"Cannot find normalization params file: {NORM_PARAMS_PATH}")
if not os.path.exists(NEW_DATA_CSV):
    raise FileNotFoundError(f"Cannot find new data file: {NEW_DATA_CSV}")

# --- Load the base model and previous normalization parameters ---
model = tf.keras.models.load_model(MODEL_PATH)
print(f"\n✓ Loaded base model from: {MODEL_PATH}")

with open(NORM_PARAMS_PATH, 'rb') as f:
    old_norm_params = pickle.load(f)
print(f"✓ Loaded old normalization params from: {NORM_PARAMS_PATH}")
print(f"  Old method: {old_norm_params['method']}")
if old_norm_params['method'] == 'minmax':
    print(f"  Old min: {old_norm_params['min']:.2f}, max: {old_norm_params['max']:.2f}")

# --- Load the new dataset ---
print(f"\n{'=' * 70}")
print("Loading New Data")
print("=" * 70)
df = pd.read_csv(NEW_DATA_CSV)
df = df.dropna(subset=['sequence', 'strength'])
df['sequence'] = df['sequence'].astype(str).str.strip()

print(f"Total samples in new data: {len(df)}")
print(f"Strength range: {df['strength'].min():.2f} - {df['strength'].max():.2f}")


# --- Normalize sequences by truncation or padding ---
def normalize_seq_endpad(seq, seq_len=SEQ_LEN):
    s = seq.strip().upper()
    if len(s) >= seq_len:
        return s[:seq_len]
    else:
        return s  # shorter sequences will be zero-padded in one-hot function


df['sequence_norm'] = df['sequence'].apply(lambda s: normalize_seq_endpad(s, SEQ_LEN))

# Count sequence lengths
short_count = (df['sequence_norm'].str.len() < SEQ_LEN).sum()
exact_count = (df['sequence_norm'].str.len() == SEQ_LEN).sum()
print(f"  Sequences < {SEQ_LEN}bp: {short_count}")
print(f"  Sequences = {SEQ_LEN}bp: {exact_count}")


# --- One-hot encoding ---
def seq_to_onehot_endpad(seq, seq_len=SEQ_LEN):
    """
    Return a one-hot matrix with shape (seq_len, 1, 4).
    Non-ACGT characters and padding are represented as all zeros.
    """
    mat = np.zeros((seq_len, 1, 4), dtype=np.float32)
    s = seq.upper()
    for i, ch in enumerate(s):
        if i >= seq_len:
            break
        idx = VOCAB.get(ch, None)
        if idx is not None:
            mat[i, 0, idx] = 1.0
    return mat


# Build X and y
X = np.array([seq_to_onehot_endpad(s) for s in df['sequence_norm']], dtype=np.float32)
y = np.array(df['strength'], dtype=np.float32)

print(f"\nNew data shapes: X={X.shape}, y={y.shape}")

# --- Reuse the original Min-Max normalization parameters ---
print(f"\n{'=' * 70}")
print("Reusing Original Min-Max Normalization Parameters")
print("=" * 70)

# Split into train/validation/test so the final evaluation has an independent test set
indices = np.arange(len(X))
train_val_idx, test_idx = train_test_split(indices, test_size=TEST_SPLIT, random_state=42)
val_relative_size = VALIDATION_SPLIT / (1.0 - TEST_SPLIT)
train_idx, val_idx = train_test_split(train_val_idx, test_size=val_relative_size, random_state=42)

X_train = X[train_idx]
y_train = y[train_idx]
X_val = X[val_idx]
y_val = y[val_idx]
X_test = X[test_idx]
y_test = y[test_idx]

print(f"Split: Train={len(y_train)}, Validation={len(y_val)}, Test={len(y_test)}")

# Keep the target scaling consistent with the pretrained model.
if old_norm_params.get('method') != 'minmax':
    raise ValueError(f"Unsupported normalization method: {old_norm_params.get('method')}")

min_strength = float(old_norm_params['min'])
max_strength = float(old_norm_params['max'])

print(f"\n✓ Reusing original Min-Max parameters:")
print(f"  Min: {min_strength:.2f}")
print(f"  Max: {max_strength:.2f}")

# Min-Max normalization
y_train_norm = ((y_train - min_strength) / (max_strength - min_strength)).astype(np.float32)
y_val_norm = ((y_val - min_strength) / (max_strength - min_strength)).astype(np.float32)

# Save normalization parameters for the fine-tuned model
new_norm_params = {
    'method': 'minmax',
    'min': min_strength,
    'max': max_strength
}

# --- Configuration before fine-tuning ---
print(f"\n{'=' * 70}")
print("Configuring Model for Fine-tuning")
print("=" * 70)

# Use a smaller learning rate
opt = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)
model.compile(optimizer=opt, loss='mean_squared_error')
print(f"✓ Optimizer: Adam with learning_rate={LEARNING_RATE}")

# Optional: freeze the first few layers if only the top layers should be fine-tuned
# freeze_layers = 10  # Freeze the first 10 layers
# for i, layer in enumerate(model.layers):
#     if i < freeze_layers:
#         layer.trainable = False
# print(f"✓ Frozen first {freeze_layers} layers")

print(f"✓ Trainable parameters: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")

# --- Callbacks ---
checkpoint = ModelCheckpoint(
    OUTPUT_NEW_MODEL,
    monitor='val_loss',
    save_best_only=True,
    save_weights_only=False,
    verbose=1
)

# --- Start fine-tuning ---
print(f"\n{'=' * 70}")
print("Starting Fine-tuning")
print("=" * 70)

history = model.fit(
    X_train, y_train_norm,
    validation_data=(X_val, y_val_norm),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[checkpoint],
    shuffle=True,
    verbose=1
)

# --- Save normalization parameters for the fine-tuned model ---
print(f"\n{'=' * 70}")
print("Saving Fine-tuning Metadata")
print("=" * 70)

with open(OUTPUT_NEW_NORM_PARAMS, 'wb') as f:
    pickle.dump(new_norm_params, f)
print(f"✓ Normalization params saved to: {OUTPUT_NEW_NORM_PARAMS}")
print(f"  Method: {new_norm_params['method']}")
print(f"  Min: {new_norm_params['min']:.2f}, Max: {new_norm_params['max']:.2f}")

# Reload the best checkpoint saved during training for all downstream evaluation/export.
best_model = tf.keras.models.load_model(OUTPUT_NEW_MODEL)
print(f"✓ Best fine-tuned model loaded from checkpoint: {OUTPUT_NEW_MODEL}")

# --- Evaluate performance on the independent test set ---
print(f"\n{'=' * 70}")
print("Evaluating Fine-tuned Model")
print("=" * 70)

# Predict in normalized space
y_test_pred_norm = best_model.predict(X_test).flatten()

# Convert predictions back to the original scale
y_test_pred = y_test_pred_norm * (max_strength - min_strength) + min_strength

# Compute evaluation metrics
r2_test = r2_score(y_test, y_test_pred)
mae_test = mean_absolute_error(y_test, y_test_pred)
rmse_test = np.sqrt(np.mean((y_test - y_test_pred) ** 2))
pcc_test, _ = pearsonr(y_test, y_test_pred)

print("\nPerformance on the independent test set (Original Scale):")
print(f"  R²:   {r2_test:.4f}")
print(f"  MAE:  {mae_test:.4f}")
print(f"  RMSE: {rmse_test:.4f}")
print(f"  PCC:  {pcc_test:.4f}")

# Evaluate the training and validation sets separately
y_train_pred_norm = best_model.predict(X_train).flatten()
y_train_pred = y_train_pred_norm * (max_strength - min_strength) + min_strength
r2_train = r2_score(y_train, y_train_pred)

y_val_pred_norm = best_model.predict(X_val).flatten()
y_val_pred = y_val_pred_norm * (max_strength - min_strength) + min_strength
r2_val = r2_score(y_val, y_val_pred)

print(f"\nTrain R²: {r2_train:.4f}")
print(f"Val R²:   {r2_val:.4f}")
print(f"Test R²:  {r2_test:.4f}")

# Generate predictions for the full dataset only for CSV export and inspection.
y_pred_norm = best_model.predict(X).flatten()
y_pred = y_pred_norm * (max_strength - min_strength) + min_strength

# --- Generate CSV result files ---
print(f"\n{'=' * 70}")
print("Generating Result CSV Files")
print("=" * 70)

# Training set results
train_df_subset = df.iloc[train_idx].reset_index(drop=True)
train_results = pd.DataFrame({
    'sequence': train_df_subset['sequence'].values,
    'true_value': y_train,
    'predicted_value': y_train_pred,
    'residual': y_train - y_train_pred
})
train_results.to_csv('finetune_train_results.csv', index=False)
print(f"✓ Train results: finetune_train_results.csv ({len(train_results)} samples)")

# Validation set results
val_df_subset = df.iloc[val_idx].reset_index(drop=True)
val_results = pd.DataFrame({
    'sequence': val_df_subset['sequence'].values,
    'true_value': y_val,
    'predicted_value': y_val_pred,
    'residual': y_val - y_val_pred
})
val_results.to_csv('finetune_val_results.csv', index=False)
print(f"✓ Val results:   finetune_val_results.csv ({len(val_results)} samples)")

# Test set results
test_df_subset = df.iloc[test_idx].reset_index(drop=True)
test_results = pd.DataFrame({
    'sequence': test_df_subset['sequence'].values,
    'true_value': y_test,
    'predicted_value': y_test_pred,
    'residual': y_test - y_test_pred
})
test_results.to_csv('finetune_test_results.csv', index=False)
print(f"✓ Test results:  finetune_test_results.csv ({len(test_results)} samples)")

# Full dataset results in the original row order
print("\nGenerating combined CSV with original order...")

# Create a results DataFrame that matches the original dataframe order
all_results_ordered = pd.DataFrame({
    'sequence': df['sequence'].values,
    'true_value': np.zeros(len(df)),
    'predicted_value': np.zeros(len(df)),
    'split': [''] * len(df)
})

# Fill in training-set predictions at their original positions
for i, orig_idx in enumerate(train_idx):
    all_results_ordered.loc[orig_idx, 'true_value'] = y_train[i]
    all_results_ordered.loc[orig_idx, 'predicted_value'] = y_train_pred[i]
    all_results_ordered.loc[orig_idx, 'split'] = 'train'

# Fill in validation-set predictions
for i, orig_idx in enumerate(val_idx):
    all_results_ordered.loc[orig_idx, 'true_value'] = y_val[i]
    all_results_ordered.loc[orig_idx, 'predicted_value'] = y_val_pred[i]
    all_results_ordered.loc[orig_idx, 'split'] = 'validation'

# Fill in test-set predictions
for i, orig_idx in enumerate(test_idx):
    all_results_ordered.loc[orig_idx, 'true_value'] = y_test[i]
    all_results_ordered.loc[orig_idx, 'predicted_value'] = y_test_pred[i]
    all_results_ordered.loc[orig_idx, 'split'] = 'test'

# Compute residuals
all_results_ordered['residual'] = all_results_ordered['true_value'] - all_results_ordered['predicted_value']

# Save the combined CSV
all_results_ordered.to_csv('finetune_all_results_original_order.csv', index=False)
print(f"✓ All results (original order): finetune_all_results_original_order.csv ({len(all_results_ordered)} samples)")
print(f"  - Includes 'split' column to identify train/validation sets")

# --- Visualization: train/validation loss curves ---
print(f"\n{'=' * 70}")
print("Generating Visualizations")
print("=" * 70)

fig = plt.figure(figsize=(18, 6))

# 1. Loss curves
plt.subplot(1, 3, 1)
if 'loss' in history.history:
    plt.plot(history.history['loss'], label='Train Loss', linewidth=2)
    if 'val_loss' in history.history:
        plt.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('MSE Loss', fontsize=12)
    plt.legend(fontsize=10)
    plt.title('Fine-tune Loss History', fontsize=14)
    plt.grid(alpha=0.3)

# 2. Predicted vs true on the independent test set
plt.subplot(1, 3, 2)
plt.scatter(y_test, y_test_pred, alpha=0.5, s=20, c='blue')
min_val = min(y_test.min(), y_test_pred.min())
max_val = max(y_test.max(), y_test_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
plt.xlabel('True Fluorescence Strength', fontsize=12)
plt.ylabel('Predicted Fluorescence Strength', fontsize=12)
plt.title(f'Test Set: Predicted vs True (R²={r2_test:.4f})', fontsize=14)
plt.grid(alpha=0.3)

# 3. Test-set residual plot
plt.subplot(1, 3, 3)
residuals = y_test - y_test_pred
plt.scatter(y_test_pred, residuals, alpha=0.5, s=20, c='blue')
plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
plt.xlabel('Predicted Fluorescence Strength', fontsize=12)
plt.ylabel('Residuals', fontsize=12)
plt.title('Test Set Residual Plot', fontsize=14)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('finetune_results.png', dpi=300, bbox_inches='tight')
print("✓ Visualization saved to: finetune_results.png")
plt.close()

# --- Plot training and validation sets separately ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Training set
axes[0].scatter(y_train, y_train_pred, alpha=0.6, s=20, c='blue')
min_val = min(y_train.min(), y_train_pred.min())
max_val = max(y_train.max(), y_train_pred.max())
axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
axes[0].set_xlabel('True Strength', fontsize=12)
axes[0].set_ylabel('Predicted Strength', fontsize=12)
axes[0].set_title(f'Train Set (R²={r2_train:.4f})', fontsize=14)
axes[0].grid(alpha=0.3)

# Validation set
axes[1].scatter(y_val, y_val_pred, alpha=0.6, s=20, c='green')
min_val = min(y_val.min(), y_val_pred.min())
max_val = max(y_val.max(), y_val_pred.max())
axes[1].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
axes[1].set_xlabel('True Strength', fontsize=12)
axes[1].set_ylabel('Predicted Strength', fontsize=12)
axes[1].set_title(f'Validation Set (R²={r2_val:.4f})', fontsize=14)
axes[1].grid(alpha=0.3)

# Test set
axes[2].scatter(y_test, y_test_pred, alpha=0.6, s=20, c='orange')
min_val = min(y_test.min(), y_test_pred.min())
max_val = max(y_test.max(), y_test_pred.max())
axes[2].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
axes[2].set_xlabel('True Strength', fontsize=12)
axes[2].set_ylabel('Predicted Strength', fontsize=12)
axes[2].set_title(f'Test Set (R²={r2_test:.4f})', fontsize=14)
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('finetune_train_val_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Train/Val comparison saved to: finetune_train_val_comparison.png")
plt.close()

# --- Output summary ---
print(f"\n{'=' * 70}")
print("Fine-tuning Complete!")
print("=" * 70)
print("\nOutput Files:")
print(f"  1. Model:                    {OUTPUT_NEW_MODEL}")
print(f"  2. Norm params:              {OUTPUT_NEW_NORM_PARAMS}")
print(f"  3. Train results CSV:        finetune_train_results.csv")
print(f"  4. Val results CSV:          finetune_val_results.csv")
print(f"  5. Test results CSV:         finetune_test_results.csv")
print(f"  6. All results (orig order): finetune_all_results_original_order.csv")
print(f"  7. Main visualization:       finetune_results.png")
print(f"  8. Train/Val/Test plot:      finetune_train_val_comparison.png")
print("\nTotal: 8 files generated")

print(f"\n{'=' * 70}")
print("Summary Statistics")
print("=" * 70)
print(f"Original model norm params: {old_norm_params['method']}")
if old_norm_params['method'] == 'minmax':
    print(f"  Old: min={old_norm_params['min']:.2f}, max={old_norm_params['max']:.2f}")
print(f"\nNew model norm params: {new_norm_params['method']}")
print(f"  New: min={new_norm_params['min']:.2f}, max={new_norm_params['max']:.2f}")
print(f"\nPerformance (Original Scale):")
print(f"  Train R²: {r2_train:.4f}")
print(f"  Val R²:   {r2_val:.4f}")
print(f"  Test R²:  {r2_test:.4f}")
print(f"  Test MAE: {mae_test:.4f}")
print(f"  Test PCC: {pcc_test:.4f}")

print(f"\n{'=' * 70}")
print("All Done!")
print("=" * 70)


# --- Example function for inference with the fine-tuned model ---
def predict_with_finetuned_model():
    """
    Predict a new sequence with the fine-tuned model.
    """
    import tensorflow as tf
    import pickle

    # Load the model and normalization parameters
    model = tf.keras.models.load_model(OUTPUT_NEW_MODEL)
    with open(OUTPUT_NEW_NORM_PARAMS, 'rb') as f:
        norm_params = pickle.load(f)

    print("\n" + "=" * 70)
    print("Prediction Example with Fine-tuned Model")
    print("=" * 70)
    print(f"Model: {OUTPUT_NEW_MODEL}")
    print(f"Norm method: {norm_params['method']}")
    print(f"Min: {norm_params['min']:.2f}, Max: {norm_params['max']:.2f}")

    # Example sequence
    test_seq = "TTGACAATTAATCATCCGGCTCTTATAATGTGTGGAATTGCGAGCGGTTAACAATTTCACACAGGAAACAGACC"

    # One-hot encode the sequence
    X_new = seq_to_onehot_endpad(test_seq)
    X_new = np.expand_dims(X_new, axis=0)

    # Predict in normalized space
    pred_norm = model.predict(X_new, verbose=0).flatten()[0]

    # Convert back to the original scale
    pred_original = pred_norm * (norm_params['max'] - norm_params['min']) + norm_params['min']

    print(f"\nTest sequence: {test_seq[:40]}...")
    print(f"Normalized prediction: {pred_norm:.4f} (in [0,1] space)")
    print(f"Original scale prediction: {pred_original:.2f}")

    return pred_original

# Uncomment to test prediction
# predict_with_finetuned_model()