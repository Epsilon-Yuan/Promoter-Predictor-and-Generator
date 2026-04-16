import argparse
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf


MODEL_PATH = 'cnn_transformer_finetuned.keras'
NORM_PARAMS_PATH = 'normalization_params_finetuned.pkl'
SEQ_LEN = 74
VOCAB = {'A': 0, 'C': 1, 'G': 2, 'T': 3}


def normalize_seq_endpad(seq, seq_len=SEQ_LEN):
    s = seq.strip().upper()
    if len(s) >= seq_len:
        return s[:seq_len]
    return s


def seq_to_onehot_endpad(seq, seq_len=SEQ_LEN):
    mat = np.zeros((seq_len, 1, 4), dtype=np.float32)
    s = seq.upper()
    for i, ch in enumerate(s):
        if i >= seq_len:
            break
        idx = VOCAB.get(ch)
        if idx is not None:
            mat[i, 0, idx] = 1.0
    return mat


def load_predictor(model_path=MODEL_PATH, norm_params_path=NORM_PARAMS_PATH):
    model = tf.keras.models.load_model(model_path)
    with open(norm_params_path, 'rb') as f:
        norm_params = pickle.load(f)
    return model, norm_params


def predict_sequence(sequence, model, norm_params):
    sequence_norm = normalize_seq_endpad(sequence)
    x = seq_to_onehot_endpad(sequence_norm)
    x = np.expand_dims(x, axis=0)

    pred_norm = model.predict(x, verbose=0).flatten()[0]

    if norm_params.get('method') == 'minmax':
        pred = pred_norm * (norm_params['max'] - norm_params['min']) + norm_params['min']
    else:
        pred = pred_norm

    return {
        'input_sequence': sequence,
        'used_sequence': sequence_norm,
        'normalized_prediction': float(pred_norm),
        'predicted_strength': float(pred),
    }


def predict_sequences(sequences, model, norm_params):
    results = []
    for sequence in sequences:
        results.append(predict_sequence(sequence, model, norm_params))
    return results


def build_arg_parser():
    parser = argparse.ArgumentParser(description='Predict promoter strength from sequences in a CSV file.')
    parser.add_argument('input_csv', help='Input CSV file containing sequences')
    parser.add_argument('-o', '--output_csv', default='predictions.csv', help='Output CSV file path')
    parser.add_argument('-c', '--sequence_column', default='sequence', help='Name of the sequence column in the input CSV')
    parser.add_argument('--model_path', default=MODEL_PATH, help='Path to the fine-tuned model')
    parser.add_argument('--norm_params_path', default=NORM_PARAMS_PATH, help='Path to the normalization parameters file')
    return parser


if __name__ == '__main__':
    args = build_arg_parser().parse_args()
    model, norm_params = load_predictor(args.model_path, args.norm_params_path)
    df = pd.read_csv(args.input_csv)

    if args.sequence_column not in df.columns:
        raise ValueError(f"Column '{args.sequence_column}' not found in {args.input_csv}")

    sequences = df[args.sequence_column].astype(str).tolist()
    results = predict_sequences(sequences, model, norm_params)

    result_df = df.copy()
    result_df['used_sequence'] = [item['used_sequence'] for item in results]
    result_df['normalized_prediction'] = [item['normalized_prediction'] for item in results]
    result_df['predicted_strength'] = [item['predicted_strength'] for item in results]
    result_df.to_csv(args.output_csv, index=False)

    print("=" * 70)
    print("Fine-tuned Model Predictor")
    print("=" * 70)
    print(f"Model: {args.model_path}")
    print(f"Normalization file: {args.norm_params_path}")
    print(f"Input CSV: {args.input_csv}")
    print(f"Output CSV: {args.output_csv}")
    print(f"Sequence column: {args.sequence_column}")
    print(f"Normalization method: {norm_params.get('method', 'unknown')}")
    print(f"Total sequences processed: {len(result_df)}")
    print("Prediction complete.")
