# ga_train_with_val_loss.py
# CNN-Attention model with validation-loss selection and Min-Max normalization
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, BatchNormalization, LeakyReLU,
    Reshape, MultiHeadAttention, Add, LayerNormalization,
    Dense, Dropout, Flatten
)
from tensorflow.keras.callbacks import Callback, EarlyStopping, ModelCheckpoint
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import pearsonr
import tensorflow as tf
import pickle
from tensorflow.keras.utils import model_to_dot

# ---------------- Parameters (adjust as needed) ----------------
SEQ_LEN = 74
VOCAB = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
BATCH_SIZE = 32
EPOCHS = 600
VALIDATION_SPLIT = 0.1
MHA_HEADS = 4
MHA_KEYDIM = 32
FF_DIM = 128
DROPOUT_RATE = 0.5
RANDOM_STATE = 42
# --------------------------------------------------

print("=" * 60)
print("CNN-Attention Model")
print("=" * 60)

# ---------------- Data loading and preprocessing ----------------
df = pd.read_csv('Youdata.csv')  # Make sure the filename is correct
df = df.dropna(subset=['sequence', 'strength'])
df['sequence'] = df['sequence'].astype(str).str.strip()


def normalize_seq_endpad(seq, seq_len=SEQ_LEN):
    s = seq.strip().upper()
    if len(s) >= seq_len:
        return s[:seq_len]
    else:
        return s  # shorter sequences will be zero-padded in one-hot function


df['sequence_norm'] = df['sequence'].apply(lambda s: normalize_seq_endpad(s, SEQ_LEN))

total = len(df)
short_count = (df['sequence_norm'].str.len() < SEQ_LEN).sum()
long_count = (df['sequence_norm'].str.len() > SEQ_LEN).sum()
print(f"\nTotal samples: {total}")
print(f"Samples with length < {SEQ_LEN}: {short_count}")
print(f"Samples with length = {SEQ_LEN}: {total - short_count - long_count}")


def seq_to_onehot_endpad(seq, seq_len=SEQ_LEN):
    mat = np.zeros((seq_len, 1, 4), dtype=np.float32)
    s = seq.upper()
    for i, ch in enumerate(s):
        if i >= seq_len:
            break
        idx = VOCAB.get(ch, None)
        if idx is not None:
            mat[i, 0, idx] = 1.0
    return mat


# Build X and y (original-scale targets)
X = np.array([seq_to_onehot_endpad(s) for s in df['sequence_norm']])
y = np.array(df['strength'], dtype=np.float32)

print(f"\nX shape: {X.shape}, y shape: {y.shape}")
print(f"Strength range: {y.min():.2f} - {y.max():.2f}")

# Train/test split (keep indices for CSV export)
idx = np.arange(len(df))
idx_train, idx_test = train_test_split(idx, test_size=0.1, random_state=RANDOM_STATE)

X_train, X_test = X[idx_train], X[idx_test]
y_train, y_test = y[idx_train], y[idx_test]

train_df = df.iloc[idx_train].reset_index(drop=True)
test_df = df.iloc[idx_test].reset_index(drop=True)

# Further split the training set into train and validation subsets
val_size_from_train = int(len(X_train) * VALIDATION_SPLIT)
train_size = len(X_train) - val_size_from_train

X_train_final = X_train[:train_size]
y_train_final = y_train[:train_size]
X_val = X_train[train_size:]
y_val = y_train[train_size:]

train_df_final = train_df.iloc[:train_size].reset_index(drop=True)
val_df = train_df.iloc[train_size:].reset_index(drop=True)

print(f"\nDataset split:")
print(f"  Training set: {len(X_train_final)} samples")
print(f"  Validation set: {len(X_val)} samples")
print(f"  Test set: {len(X_test)} samples")

# ---------------- Min-Max normalization ----------------
# Compute min and max from the training set only to avoid data leakage
min_strength = float(y_train_final.min())
max_strength = float(y_train_final.max())

print("\n✓ Using Min-Max normalization")
print(f"  Min: {min_strength:.2f}")
print(f"  Max: {max_strength:.2f}")

# Normalize to [0, 1]
y_train_final_norm = ((y_train_final - min_strength) / (max_strength - min_strength)).astype(np.float32)
y_val_norm = ((y_val - min_strength) / (max_strength - min_strength)).astype(np.float32)
y_test_norm = ((y_test - min_strength) / (max_strength - min_strength)).astype(np.float32)

# Save normalization parameters to a PKL file
norm_params = {
    'method': 'minmax',
    'min': min_strength,
    'max': max_strength
}
with open('normalization_params.pkl', 'wb') as f:
    pickle.dump(norm_params, f)
print(f"✓ Min-Max parameters saved: min={min_strength:.2f}, max={max_strength:.2f}")
print("  File: normalization_params.pkl")

# ---------------- Build model ----------------
print("\n" + "=" * 60)
print("Building Model")
print("=" * 60)

inp = Input(shape=(SEQ_LEN, 1, 4), name='onehot_input')

x = Conv2D(32, (6, 1), padding='same')(inp)
x = BatchNormalization()(x)
x = LeakyReLU(alpha=0.1)(x)
x = MaxPooling2D(pool_size=(2, 1))(x)

x = Conv2D(32, (5, 1), padding='same')(x)
x = BatchNormalization()(x)
x = LeakyReLU(alpha=0.1)(x)
x = MaxPooling2D(pool_size=(2, 1))(x)

seq_reduced = SEQ_LEN // 4
channels = 32
x = Reshape((seq_reduced, channels))(x)

attn = MultiHeadAttention(num_heads=MHA_HEADS, key_dim=MHA_KEYDIM)(x, x)
attn = Dropout(DROPOUT_RATE)(attn)
x = Add()([x, attn])
x = LayerNormalization()(x)

ff = Dense(FF_DIM, activation='relu')(x)
ff = Dense(channels)(ff)
ff = Dropout(DROPOUT_RATE)(ff)
x = Add()([x, ff])
x = LayerNormalization()(x)

x = Flatten()(x)
x = Dense(64)(x)
x = BatchNormalization()(x)
x = LeakyReLU(alpha=0.1)(x)
x = Dropout(0.5)(x)
out = Dense(1, activation='linear', name='pred')(x)  # Predict normalized values in [0, 1]

model = Model(inputs=inp, outputs=out)
model.compile(optimizer='adam', loss='mean_squared_error')
model.summary()


# ---------------- Custom callback: track loss each epoch ----------------
class MetricsCallback(Callback):
    def __init__(self):
        super().__init__()
        self.train_losses = []
        self.val_losses = []

    def on_epoch_end(self, epoch, logs=None):
        # Read loss values from logs
        train_loss = logs.get('loss', 0)
        val_loss = logs.get('val_loss', 0)

        # Store metrics history
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)

        # Print per-epoch metrics without running full-dataset inference
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"  Train - Loss: {train_loss:.4f}")
        print(f"  Val   - Loss: {val_loss:.4f}")


print("\n" + "=" * 60)
print("Training")
print("=" * 60)

# Create callbacks
metrics_callback = MetricsCallback()

checkpoint_callback = ModelCheckpoint(
    'best_model.h5',
    monitor='val_loss',
    mode='min',
    save_best_only=True,
    save_weights_only=False,
    verbose=1
)

early_stopping = EarlyStopping(
    monitor='val_loss',
    mode='min',
    patience=50,
    restore_best_weights=True,
    verbose=1
)

# Train without validation_split because validation data is manually prepared
history = model.fit(
    X_train_final, y_train_final_norm,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=(X_val, y_val_norm),
    callbacks=[metrics_callback, checkpoint_callback, early_stopping],
    verbose=0  # Disable default Keras output and use callback logging instead
)

best_idx = int(np.argmin(metrics_callback.val_losses))
best_epoch = best_idx + 1
best_val_loss = metrics_callback.val_losses[best_idx]

print("\n" + "=" * 60)
print("Training Complete")
print("=" * 60)
print(f"Best model was at Epoch {best_epoch}")
print(f"Best Validation Loss: {best_val_loss:.4f}")

# ---------------- Save training curves ----------------
fig = plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(metrics_callback.train_losses, label='Train Loss', linewidth=2)
plt.plot(metrics_callback.val_losses, label='Val Loss', linewidth=2)
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('MSE Loss', fontsize=12)
plt.legend(fontsize=10)
plt.title('Loss History (normalized space)', fontsize=14)
plt.grid(alpha=0.3)
plt.axvline(x=best_idx, color='red', linestyle='--', linewidth=1, alpha=0.7, label=f'Best (Epoch {best_epoch})')
plt.legend(fontsize=10)

# Model summary block
plt.subplot(1, 2, 2)
plt.axis('off')
info_text = f"""
Model Selection:
━━━━━━━━━━━━━━
Min(Validation Loss)

Best Model:
━━━━━━━━━━━━━━
Epoch:    {best_epoch}/{EPOCHS}
Val Loss: {best_val_loss:.4f}

Architecture:
━━━━━━━━━━━━━━
CNN + MultiHeadAttention
Transform: Min-Max [0,1]
"""
plt.text(0.1, 0.5, info_text, fontsize=11, family='monospace',
         verticalalignment='center', transform=plt.gca().transAxes)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
print("\n✓ Training curves saved to training_history.png")
plt.close()

# ---------------- Load the best model and evaluate ----------------
print("\n" + "=" * 60)
print("Final Evaluation (using best model)")
print("=" * 60)

best_model = tf.keras.models.load_model('best_model.h5')

# Predict in normalized [0, 1] space
y_pred_train_norm = best_model.predict(X_train_final).flatten()
y_pred_val_norm = best_model.predict(X_val).flatten()
y_pred_test_norm = best_model.predict(X_test).flatten()

# Convert back to the original scale with Min-Max inverse transform
y_pred_train = y_pred_train_norm * (max_strength - min_strength) + min_strength
y_pred_val = y_pred_val_norm * (max_strength - min_strength) + min_strength
y_pred_test = y_pred_test_norm * (max_strength - min_strength) + min_strength

# Evaluate on the original scale
r2_train = r2_score(y_train_final, y_pred_train)
r2_val = r2_score(y_val, y_pred_val)
r2_test = r2_score(y_test, y_pred_test)

mae_train = mean_absolute_error(y_train_final, y_pred_train)
mae_val = mean_absolute_error(y_val, y_pred_val)
mae_test = mean_absolute_error(y_test, y_pred_test)

pcc_train, _ = pearsonr(y_train_final, y_pred_train)
pcc_val, _ = pearsonr(y_val, y_pred_val)
pcc_test, _ = pearsonr(y_test, y_pred_test)

print("\nTrain Results (Original Scale):")
print(f"  R²:  {r2_train:.4f}")
print(f"  MAE: {mae_train:.4f}")
print(f"  PCC: {pcc_train:.4f}")

print("\nValidation Results (Original Scale):")
print(f"  R²:  {r2_val:.4f}")
print(f"  MAE: {mae_val:.4f}")
print(f"  PCC: {pcc_val:.4f}")

print("\nTest Results (Original Scale):")
print(f"  R²:  {r2_test:.4f}")
print(f"  MAE: {mae_test:.4f}")
print(f"  PCC: {pcc_test:.4f}")

# ---------------- Generate CSV files ----------------
print("\n" + "=" * 60)
print("Generating CSV Files")
print("=" * 60)

train_results = pd.DataFrame({
    'sequence': train_df_final['sequence'].values,
    'true_value': y_train_final,
    'predicted_value': y_pred_train,
    'residual': y_train_final - y_pred_train
})
train_results.to_csv('train_results.csv', index=False)
print(f"✓ Train results saved to train_results.csv ({len(train_results)} samples)")

val_results = pd.DataFrame({
    'sequence': val_df['sequence'].values,
    'true_value': y_val,
    'predicted_value': y_pred_val,
    'residual': y_val - y_pred_val
})
val_results.to_csv('val_results.csv', index=False)
print(f"✓ Validation results saved to val_results.csv ({len(val_results)} samples)")

test_results = pd.DataFrame({
    'sequence': test_df['sequence'].values,
    'true_value': y_test,
    'predicted_value': y_pred_test,
    'residual': y_test - y_pred_test
})
test_results.to_csv('test_results.csv', index=False)
print(f"✓ Test results saved to test_results.csv ({len(test_results)} samples)")

# ---------------- Visualization: predicted vs true on train/val/test ----------------
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# Training set
ax = axes[0, 0]
ax.scatter(y_train_final, y_pred_train, alpha=0.5, s=10, c='blue')
min_val = min(y_train_final.min(), y_pred_train.min())
max_val = max(y_train_final.max(), y_pred_train.max())
ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
ax.set_xlabel('True Fluorescence Strength', fontsize=12)
ax.set_ylabel('Predicted Fluorescence Strength', fontsize=12)
ax.set_title(f'Train Set (R²={r2_train:.4f}, PCC={pcc_train:.2f})', fontsize=14)
ax.grid(alpha=0.3)

ax = axes[1, 0]
residuals_train = y_train_final - y_pred_train
ax.scatter(y_pred_train, residuals_train, alpha=0.5, s=10, c='blue')
ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
ax.set_xlabel('Predicted Fluorescence Strength', fontsize=12)
ax.set_ylabel('Residuals', fontsize=12)
ax.set_title('Train Set Residuals', fontsize=14)
ax.grid(alpha=0.3)

# Validation set
ax = axes[0, 1]
ax.scatter(y_val, y_pred_val, alpha=0.6, s=20, c='green')
min_val = min(y_val.min(), y_pred_val.min())
max_val = max(y_val.max(), y_pred_val.max())
ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
ax.set_xlabel('True Fluorescence Strength', fontsize=12)
ax.set_ylabel('Predicted Fluorescence Strength', fontsize=12)
ax.set_title(f'Validation Set (R²={r2_val:.4f}, PCC={pcc_val:.2f})', fontsize=14)
ax.grid(alpha=0.3)

ax = axes[1, 1]
residuals_val = y_val - y_pred_val
ax.scatter(y_pred_val, residuals_val, alpha=0.6, s=20, c='green')
ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
ax.set_xlabel('Predicted Fluorescence Strength', fontsize=12)
ax.set_ylabel('Residuals', fontsize=12)
ax.set_title('Validation Set Residuals', fontsize=14)
ax.grid(alpha=0.3)

# Test set
ax = axes[0, 2]
ax.scatter(y_test, y_pred_test, alpha=0.6, s=20, c='orange')
min_val = min(y_test.min(), y_pred_test.min())
max_val = max(y_test.max(), y_pred_test.max())
ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
ax.set_xlabel('True Fluorescence Strength', fontsize=12)
ax.set_ylabel('Predicted Fluorescence Strength', fontsize=12)
ax.set_title(f'Test Set (R²={r2_test:.4f}, PCC={pcc_test:.2f})', fontsize=14)
ax.grid(alpha=0.3)

ax = axes[1, 2]
residuals_test = y_test - y_pred_test
ax.scatter(y_pred_test, residuals_test, alpha=0.6, s=20, c='orange')
ax.axhline(y=0, color='r', linestyle='--', linewidth=2)
ax.set_xlabel('Predicted Fluorescence Strength', fontsize=12)
ax.set_ylabel('Residuals', fontsize=12)
ax.set_title('Test Set Residuals', fontsize=14)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('predictions_all_sets.png', dpi=300, bbox_inches='tight')
print("\n✓ Prediction plots saved to predictions_all_sets.png")
plt.close()

# ---------------- Optional: save model architecture diagram ----------------
try:
    dot = model_to_dot(best_model, show_shapes=True)
    svg = dot.create_svg()
    with open("model_architecture.svg", "wb") as f:
        f.write(svg)
    print("✓ Model architecture saved to model_architecture.svg")
except Exception as e:
    print(f"⚠ Model architecture visualization failed: {e}")

# ---------------- Output file summary ----------------
print("\n" + "=" * 60)
print("Output Files Summary")
print("=" * 60)
print("✓ Model: best_model.h5 (Keras HDF5 format)")
print("✓ Normalization parameters: normalization_params.pkl")
print("✓ Training curves: training_history.png")
print("✓ Predictions visualization: predictions_all_sets.png")
print("✓ Train results: train_results.csv")
print("✓ Validation results: val_results.csv")
print("✓ Test results: test_results.csv")
print("\nTotal: 7 files generated")

print("\n" + "=" * 60)
print("All Done!")
print("=" * 60)


# ---------------- Example function for inference with the saved model ----------------
def load_and_predict_example():
    """
    Load the trained model and normalization parameters, then predict a new sequence.
    """
    import tensorflow as tf
    import pickle

    # 1. Load normalization parameters
    with open('normalization_params.pkl', 'rb') as f:
        norm_params = pickle.load(f)

    print("\n=== Prediction Example ===")
    print(f"Normalization method: {norm_params['method']}")

    # 2. Load the model
    model = tf.keras.models.load_model('best_model.h5')

    # 3. Prepare a new example sequence
    test_sequence = "TTGACAATTAATCATCCGGCTCTTATAATGTGTGGAATTGCGAGCGGTTAACAATTTCACACAGGAAACAGACC"

    # 4. One-hot encode the sequence
    X_new = seq_to_onehot_endpad(test_sequence)
    X_new = np.expand_dims(X_new, axis=0)  # Add batch dimension

    # 5. Predict in normalized space
    pred_norm = model.predict(X_new, verbose=0).flatten()[0]

    # 6. Convert back to the original scale
    if norm_params['method'] == 'minmax':
        pred_original = pred_norm * (norm_params['max'] - norm_params['min']) + norm_params['min']
    elif norm_params['method'] == 'log':
        pred_original = np.expm1(pred_norm)
    else:
        pred_original = pred_norm

    print(f"\nSequence: {test_sequence[:40]}...")
    print(f"Predicted strength: {pred_original:.2f}")
    print(f"Normalized prediction: {pred_norm:.4f}")

    return pred_original

# Uncomment the line below to test prediction
# load_and_predict_example()