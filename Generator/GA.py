import os
import random
import time
from typing import List, Tuple, Optional

import joblib
import numpy as np
import pandas as pd
import pickle
import tensorflow as tf
from tensorflow.keras.models import load_model

# ------------------ Config / Defaults ------------------
SEQ_LEN = 74
BASES = ['A', 'C', 'G', 'T']
VOCAB = {'A': 0, 'C': 1, 'G': 2, 'T': 3}

# ------------------ Utility functions ------------------

def normalize_seq_endpad(seq: str, seq_len: int = SEQ_LEN) -> str:
    s = seq.strip().upper()
    if len(s) >= seq_len:
        return s[:seq_len]
    else:
        return s


def unique_preserve_order(seqs: List[str]) -> List[str]:
    seen = set()
    unique = []
    for seq in seqs:
        if seq not in seen:
            seen.add(seq)
            unique.append(seq)
    return unique


def seq_to_onehot_endpad(seq: str, seq_len: int = SEQ_LEN) -> np.ndarray:
    mat = np.zeros((seq_len, 1, 4), dtype=np.float32)
    s = seq.upper()
    for i, ch in enumerate(s):
        if i >= seq_len:
            break
        idx = VOCAB.get(ch)
        if idx is not None:
            mat[i, 0, idx] = 1.0
    return mat


def gc_content(seq: str) -> float:
    s = seq.upper()
    if len(s) == 0:
        return 0.0
    return 100.0 * (s.count('G') + s.count('C')) / len(s)


# ------------------ Predictor wrapper ------------------
class ModelScorerMinMax:
    def __init__(self, model_path: str, scaler_path: Optional[str] = None, post_transform: str = 'none', batch_size: int = 512):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        self.model = load_model(model_path)
        self.batch_size = batch_size
        self.post_transform = post_transform.lower()

        if scaler_path is None:
            raise ValueError('scaler_path must be provided and point to a normalization .pkl file')
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
        self.scaler = None
        self.norm_params = None
        self._load_normalization(scaler_path)

    def _load_normalization(self, scaler_path: str) -> None:
        # First try the training script format: a pickled dict with min/max values.
        try:
            with open(scaler_path, 'rb') as f:
                loaded = pickle.load(f)
            if isinstance(loaded, dict) and loaded.get('method') == 'minmax':
                if 'min' not in loaded or 'max' not in loaded:
                    raise ValueError("Normalization dict must contain 'min' and 'max'")
                self.norm_params = loaded
                return
        except Exception:
            pass

        # Fall back to sklearn MinMaxScaler objects saved with joblib.
        loaded = joblib.load(scaler_path)
        has_minmax_attr = hasattr(loaded, 'inverse_transform') and (
            hasattr(loaded, 'data_min_') or hasattr(loaded, 'min_')
        )
        if not has_minmax_attr:
            raise ValueError(
                'Unsupported normalization file. Expected either a dict with method/min/max '
                'or a sklearn MinMaxScaler saved with joblib.'
            )
        self.scaler = loaded

    def predict(self, seqs: List[str]) -> np.ndarray:
        X = np.array([seq_to_onehot_endpad(normalize_seq_endpad(s)) for s in seqs], dtype=np.float32)
        preds_scaled = self.model.predict(X, batch_size=self.batch_size, verbose=0).flatten()

        if self.norm_params is not None:
            preds_inv = preds_scaled * (self.norm_params['max'] - self.norm_params['min']) + self.norm_params['min']
        else:
            # inverse_transform expects a 2D array
            try:
                preds_inv = self.scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
            except Exception as e:
                raise RuntimeError(f"Failed to inverse_transform with scaler: {e}")

        if self.post_transform == 'expm1':
            preds_inv = np.expm1(preds_inv)
        elif self.post_transform == 'none':
            pass
        else:
            raise ValueError(f"Unknown post_transform: {self.post_transform}")

        return preds_inv


# ------------------ GA operators ------------------

def random_seq(length: int = SEQ_LEN) -> str:
    return ''.join(random.choices(BASES, k=length))


def mutate(seq: str, mutation_rate: float = 0.01) -> str:
    s = list(seq)
    for i in range(len(s)):
        if random.random() < mutation_rate:
            s[i] = random.choice([b for b in BASES if b != s[i]])
    return ''.join(s)


def crossover(a: str, b: str) -> Tuple[str, str]:
    if len(a) != len(b):
        raise ValueError('Sequence lengths must match')
    pt = random.randint(1, len(a) - 1)
    return a[:pt] + b[pt:], b[:pt] + a[pt:]


def tournament_selection(pop: List[str], fitnesses: np.ndarray, k: int = 3) -> str:
    idxs = random.sample(range(len(pop)), k)
    best = max(idxs, key=lambda i: fitnesses[i])
    return pop[best]


def apply_penalties(seqs: List[str], preds: np.ndarray,
                    penalize_low_gc: bool = False,
                    gc_target: Tuple[float, float] = (40.0, 60.0),
                    forbidden_motifs: List[str] = None,
                    penalty_weight: float = 1.0) -> np.ndarray:
    adjusted = preds.copy()
    for i, s in enumerate(seqs):
        pen = 0.0
        if penalize_low_gc:
            g = gc_content(s)
            if g < gc_target[0]:
                pen += (gc_target[0] - g) * 0.01
            if g > gc_target[1]:
                pen += (g - gc_target[1]) * 0.01
        if forbidden_motifs:
            for m in forbidden_motifs:
                if m in s:
                    pen += penalty_weight
        adjusted[i] = adjusted[i] - pen
    return adjusted


# ------------------ GA main ------------------

def run_ga_minmax(model_path: str,
                  scaler_path: str,
                  pop_size: int = 200,
                  generations: int = 200,
                  mutation_rate: float = 0.01,
                  elitism: float = 0.05,
                  tournament_k: int = 3,
                  seed_seqs: Optional[List[str]] = None,
                  penalize_low_gc: bool = False,
                  gc_target: Tuple[float, float] = (40.0, 60.0),
                  forbidden_motifs: Optional[List[str]] = None,
                  penalty_weight: float = 1.0,
                  batch_size: int = 512,
                  post_transform: str = 'none',
                  verbose: bool = True) -> pd.DataFrame:
    scorer = ModelScorerMinMax(model_path, scaler_path, post_transform=post_transform, batch_size=batch_size)

    pop: List[str] = []
    if seed_seqs:
        pop.extend([normalize_seq_endpad(s) for s in seed_seqs if s])
    pop = unique_preserve_order(pop)
    while len(pop) < pop_size:
        seq = random_seq()
        if seq not in pop:
            pop.append(seq)

    start = time.time()
    history = []

    for gen in range(generations):
        preds = scorer.predict(pop)
        adjusted = apply_penalties(pop, preds, penalize_low_gc=penalize_low_gc,
                                   gc_target=gc_target, forbidden_motifs=forbidden_motifs,
                                   penalty_weight=penalty_weight)

        best_idx = int(np.argmax(adjusted))
        best_seq = pop[best_idx]
        best_fit = float(adjusted[best_idx])
        history.append((gen, best_seq, best_fit))

        if verbose and (gen % max(1, generations // 20) == 0 or gen < 5):
            print(f"Gen {gen:04d} best_adj={best_fit:.4f} seq={best_seq[:20]}...")

        # next generation
        new_pop: List[str] = []
        n_elite = max(1, int(elitism * pop_size))
        elite_idx = np.argsort(adjusted)[-n_elite:]
        for i in elite_idx:
            if pop[i] not in new_pop:
                new_pop.append(pop[i])

        while len(new_pop) < pop_size:
            p1 = tournament_selection(pop, adjusted, k=tournament_k)
            p2 = tournament_selection(pop, adjusted, k=tournament_k)
            c1, c2 = crossover(p1, p2)
            c1 = mutate(c1, mutation_rate)
            c2 = mutate(c2, mutation_rate)
            if c1 not in new_pop:
                new_pop.append(c1)
            if len(new_pop) < pop_size and c2 not in new_pop:
                new_pop.append(c2)
            while len(new_pop) < pop_size and len(new_pop) == len(set(new_pop)):
                seq = random_seq()
                if seq not in new_pop:
                    new_pop.append(seq)
                    break

        pop = new_pop

    # final scoring
    final_preds = scorer.predict(pop)
    final_adj = apply_penalties(pop, final_preds, penalize_low_gc=penalize_low_gc,
                                gc_target=gc_target, forbidden_motifs=forbidden_motifs,
                                penalty_weight=penalty_weight)
    order = np.argsort(final_adj)[::-1]

    rows = []
    for i in order:
        rows.append({
            'sequence': pop[i],
            'predicted_strength': float(final_preds[i]),
            'predicted_strength_adjusted': float(final_adj[i]),
            'gc_percent': float(gc_content(pop[i]))
        })

    df_all = pd.DataFrame(rows).drop_duplicates(subset=['sequence'], keep='first').reset_index(drop=True)
    df_all.to_csv('ga_generated_promoters_all_minmax.csv', index=False)
    df_top = df_all.head(100)
    df_top.to_csv('ga_generated_promoters_top100_minmax.csv', index=False)

    if verbose:
        print(f"GA done in {time.time()-start:.1f}s. Best adjusted: {df_all.iloc[0]['predicted_strength_adjusted']:.4f}")

    return df_all

