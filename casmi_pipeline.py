#!/usr/bin/env python3
"""CASMI 2026: code-only reproduction of a restricted MS/MS ranking pilot.

This file contains NO competition data, predictions, fitted models, or outputs.
Supply an authorized local copy of the Enveda CASMI training Parquet file.
Do not redistribute the competition data or derived per-spectrum records.

Example (in a permitted Kaggle environment):
    python casmi_pipeline.py \
      --train-parquet /kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet \
      --formula C19H24N4O2 --adduct '[M+H]+'

This is a restricted, known-candidate molecular-ranking experiment, not an
official blind competition test or leaderboard submission.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--train-parquet', type=Path, required=True,
                    help='Path to an authorized local train.parquet file')
parser.add_argument('--formula', required=True, help='Formula filter, e.g. C19H24N4O2')
parser.add_argument('--adduct', required=True, help='Adduct filter, e.g. [M+H]+')
args = parser.parse_args()
TRAIN_PATH = args.train_parquet
TARGET_FORMULA = args.formula
TARGET_ADDUCT = args.adduct
if not TRAIN_PATH.is_file():
    parser.error(f'File not found: {TRAIN_PATH}')



# Load only the matching spectrum subset, streaming over parquet to conserve memory.
COLUMNS = ["normalized_smiles", "molecular_formula", "adduct",
           "ms2_mzs", "ms2_normalized_intensities"]
reader = pq.ParquetFile(TRAIN_PATH)
for col in COLUMNS:
    assert col in reader.schema_arrow.names, f"Missing parquet column: {col}"
selected_batches = []
for batch in reader.iter_batches(batch_size=10000, columns=COLUMNS):
    chunk = batch.to_pandas()
    matching = chunk.loc[(chunk["molecular_formula"] == TARGET_FORMULA) &
                         (chunk["adduct"] == TARGET_ADDUCT)]
    if not matching.empty:
        selected_batches.append(matching.copy())
assert selected_batches, "No spectra found for the selected molecular formula and adduct."
reference_spectra = pd.concat(selected_batches, ignore_index=True)
reference_spectra = reference_spectra.dropna(subset=["normalized_smiles"]).reset_index(drop=True)
smiles = reference_spectra["normalized_smiles"].astype(str).to_numpy()
print("Selected spectra:", len(reference_spectra))
print("Distinct SMILES:", len(np.unique(smiles)))


# Build Morgan fingerprints and skip unparseable molecules explicitly.
fp_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
fingerprints = {}
for s in np.unique(smiles):
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        continue
    fp = fp_generator.GetFingerprint(mol)
    arr = np.zeros(1024, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    fingerprints[s] = arr
valid_rows = np.array([s in fingerprints for s in smiles])
if not valid_rows.all():
    print("Discarding spectra with invalid molecular structures:", (~valid_rows).sum())
    reference_spectra = reference_spectra.loc[valid_rows].reset_index(drop=True)
    smiles = reference_spectra["normalized_smiles"].astype(str).to_numpy()
assert len(np.unique(smiles)) >= 5, "Not enough valid candidate molecules."
print("Valid spectra:", len(smiles), "Valid structures:", len(fingerprints))

def weighted_vector(idx, power=0.5):
    row = reference_spectra.iloc[int(idx)]
    mzs = np.asarray(row["ms2_mzs"], dtype=float)
    intensities = np.asarray(row["ms2_normalized_intensities"], dtype=float)
    if mzs.shape != intensities.shape:
        raise ValueError(f"Unequal spectrum arrays in row {idx}")
    vec = np.zeros(5000, dtype=np.float32)
    valid = np.isfinite(mzs) & np.isfinite(intensities) & (intensities > 0)
    bins = np.floor(mzs[valid] * 10).astype(int)
    weights = intensities[valid] ** power
    inside = (bins >= 0) & (bins < len(vec))
    np.add.at(vec, bins[inside], weights[inside])
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


# Split by exact normalized SMILES to prevent within-identity leakage.
unique_molecules = np.unique(smiles).copy()
rng = np.random.default_rng(2026)
rng.shuffle(unique_molecules)
cut = int(0.8 * len(unique_molecules))
train_molecules = set(unique_molecules[:cut])
test_molecules = set(unique_molecules[cut:])
train_indices = np.flatnonzero(np.isin(smiles, list(train_molecules)))
test_indices = np.flatnonzero(np.isin(smiles, list(test_molecules)))
assert len(train_indices) and len(test_indices)
assert not (train_molecules & test_molecules)
print(f"Train: {len(train_indices)} spectra / {len(train_molecules)} structures")
print(f"Held-out: {len(test_indices)} spectra / {len(test_molecules)} structures")


# Development split; model selection uses development data only.
sub_molecules = np.array(sorted(train_molecules))
rng = np.random.default_rng(123)
rng.shuffle(sub_molecules)
cut = int(len(sub_molecules) * 0.8)
model_molecules = set(sub_molecules[:cut])
dev_molecules = set(sub_molecules[cut:])
model_indices = np.flatnonzero(np.isin(smiles, list(model_molecules)))
dev_indices = np.flatnonzero(np.isin(smiles, list(dev_molecules)))
assert len(model_indices) and len(dev_indices)
assert not (model_molecules & dev_molecules)

X_model = np.stack([weighted_vector(i) for i in model_indices])
y_model = np.stack([fingerprints[smiles[i]] for i in model_indices]).astype(np.float32)
X_dev = np.stack([weighted_vector(i) for i in dev_indices])
true_dev = smiles[dev_indices]
dev_candidates = np.array(sorted(dev_molecules))
dev_candidate_fps = np.stack([fingerprints[s] for s in dev_candidates]).astype(np.float32)
dev_candidate_fps /= np.maximum(np.linalg.norm(dev_candidate_fps, axis=1, keepdims=True), 1e-8)
components = min(256, X_model.shape[0] - 1, X_model.shape[1] - 1)
assert components >= 1
svd = TruncatedSVD(n_components=components, random_state=42)
with threadpool_limits(limits=2):
    X_model_reduced = svd.fit_transform(X_model)
    X_dev_reduced = svd.transform(X_dev)

rows = []
for alpha in [0.1, 1.0, 10.0, 100.0]:
    with threadpool_limits(limits=2):
        m = Ridge(alpha=alpha).fit(X_model_reduced, y_model)
        pred = np.clip(m.predict(X_dev_reduced), 0, 1)
    pred /= np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-8)
    scores = pred @ dev_candidate_fps.T
    ordering = np.argsort(-scores, axis=1)
    ranks = np.array([np.where(dev_candidates[ordering[i]] == s)[0][0] + 1
                      for i, s in enumerate(true_dev)])
    rows.append({"alpha": alpha, "top1": (ranks <= 1).mean(),
                 "top5": (ranks <= 5).mean(), "top10": (ranks <= 10).mean(),
                 "median_rank": float(np.median(ranks))})
tuning = pd.DataFrame(rows)
print("Development tuning:\n", tuning.to_string(index=False))
# Original research selected alpha=0.1; keep it fixed for the held-out evaluation.
SELECTED_ALPHA = 0.1
print("Held-out model hyperparameter fixed at alpha", SELECTED_ALPHA)


# Final held-out evaluation: fit SVD and Ridge only on train molecules.
X_train = np.stack([weighted_vector(i) for i in train_indices])
y_train = np.stack([fingerprints[smiles[i]] for i in train_indices]).astype(np.float32)
X_test = np.stack([weighted_vector(i) for i in test_indices])
final_components = min(256, len(X_train) - 1, X_train.shape[1] - 1)
final_svd = TruncatedSVD(n_components=final_components, random_state=42)
with threadpool_limits(limits=2):
    X_train_reduced = final_svd.fit_transform(X_train)
    X_test_reduced = final_svd.transform(X_test)
    final_model = Ridge(alpha=SELECTED_ALPHA).fit(X_train_reduced, y_train)
    predictions = np.clip(final_model.predict(X_test_reduced), 0, 1)
predictions /= np.maximum(np.linalg.norm(predictions, axis=1, keepdims=True), 1e-8)

# Caution: candidate identities are derived from the held-out labeled data.
# This is a known-candidate ranking benchmark, NOT an official blind CASMI test.
test_candidates = np.array(sorted(test_molecules))
test_candidate_fps = np.stack([fingerprints[s] for s in test_candidates]).astype(np.float32)
test_candidate_fps /= np.maximum(np.linalg.norm(test_candidate_fps, axis=1, keepdims=True), 1e-8)
with threadpool_limits(limits=1):
    scores = predictions @ test_candidate_fps.T
order = np.argsort(-scores, axis=1)
true_test = smiles[test_indices]
test_ranks = np.array([np.where(test_candidates[order[i]] == s)[0][0] + 1
                       for i, s in enumerate(true_test)])
summary = pd.DataFrame([{"spectra": len(test_ranks), "candidate_molecules": len(test_candidates),
                         "top1": (test_ranks <= 1).mean(), "top5": (test_ranks <= 5).mean(),
                         "top10": (test_ranks <= 10).mean(),
                         "median_rank": np.median(test_ranks)}])
print("Held-out evaluation:\n", summary.to_string(index=False))
