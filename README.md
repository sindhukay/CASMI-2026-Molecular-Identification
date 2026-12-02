# CASMI-2026-Molecular-Identification
Machine learning for molecular identification using MS/MS spectra


## Project Overview

This project investigates machine learning for molecular structure identification using tandem mass spectrometry (MS/MS) data from the Enveda CASMI 2026 competition.

The experimental pipeline uses spectral feature extraction, molecular fingerprints, dimensionality reduction, and Ridge regression to rank candidate molecular structures.

## Technologies

Python, NumPy, Pandas

PyArrow

RDKit

Scikit-learn

Kaggle Notebooks

## Methodology

Selected a molecular formula and adduct subset containing 1,787 spectra and 452 distinct molecular structures.

Generated 1,024-bit Morgan molecular fingerprints.

Converted MS/MS spectra into numerical feature vectors.

Created molecule-disjoint training, development, and held-out evaluation splits.

Applied dimensionality reduction and Ridge regression.

Ranked candidate structures using predicted molecular fingerprints.


| Metric | Result |
|---|---:|
| Evaluation spectra | 343 |
| Candidate molecules | 91 |
| Top-1 accuracy | 29.45% |
| Top-5 accuracy | 51.31% |
| Top-10 accuracy | 56.56% |
| Median correct rank | 5 |

**Important:** These results are from a restricted molecular-ranking experiment. They are not official Kaggle competition leaderboard scores.

## Reproducibility

The experimental pipeline was executed and saved successfully on Kaggle.

View the Kaggle notebook

Limitations

The model was evaluated within a restricted molecular formula and adduct subset, with a known candidate pool. Further testing is needed to understand performance across broader chemical structures and the official competition test data.

Future Work

Expand molecular and spectral coverage.

Explore advanced spectral representations.

Compare alternative machine-learning models.

Evaluate larger candidate sets.

Data Usage

The project uses competition data subject to Enveda CASMI 2026 rules. Original datasets and restricted competition-derived artifacts are not redistributed in this repository.


## How to Run

This project requires authorized access to the Enveda
CASMI 2026 competition dataset.

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the molecular-ranking pipeline

In an authorized Kaggle environment:

```bash
python casmi_pipeline.py \
  --train-parquet /kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra/train.parquet \
  --formula C19H24N4O2 \
  --adduct '[M+H]+'
```

### 3. Review the results

The script prints development-set tuning results
and held-out molecular-ranking accuracy.

The standalone script has not yet been tested
end to end independently of the Kaggle notebook.

### Data Restrictions

Competition data is not included in this repository.
Users must obtain authorized access through Kaggle
and comply with the competition's data-use rules.
