# Cross-Dataset Crack Detection with Domain Generalization

## Overview

This project investigates the performance degradation of crack detection and crack segmentation models under cross-dataset domain shift. The study focuses on transferring models across the DeepCrack, Crack500, CFD, and AigleRN datasets.

A controlled factor-isolation framework is used to analyze the contribution of image-level and annotation-related factors, including illumination, resolution, sharpness/noise, and labeling policy. The experimental design is organized through an S1–S6 evaluation ladder, with mean Intersection over Union (mIoU) as the primary segmentation metric.

The main objective is to identify which domain factors contribute most significantly to cross-dataset performance degradation and to evaluate the generalization capability of crack segmentation models beyond their training dataset.

## Project Structure

```text
.
├── configs/
│   └── default.yaml
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── models/
│   ├── checkpoints/
│   └── exports/
├── notebooks/
├── reports/
│   └── figures/
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── utils/
│   └── visualization/
├── LICENSE
└── README.md

## Datasets

The project currently targets the following crack datasets:

- DeepCrack
- Crack500
- CFD
- AigleRN

Dataset files should be stored according to their respective licenses and usage conditions. Raw datasets and generated results are excluded from version control where appropriate.

## Environment Requirements

- Linux
- Python 3.11
- `pyenv`
- Python virtual environment
- PyTorch

The validated development environment currently includes:

```text
Python:  3.11.9
PyTorch: 2.16.0+cpu
CUDA:    False
Device:  cpu
Seed:    42
```

The current PyTorch installation is CPU-only and is intended for local development and environment validation. The GPU environment required for the main training experiments must be specified before Phase P2.

## Environment Setup

Clone the repository and enter the project directory:

```bash
git clone <  git clone https://github.com/mjrafieng-hub/crack-domain-generalization.git
  
>
cd crack-domain-generalization
```

Select the validated Python version with `pyenv`:

```bash
pyenv local 3.11.9
```

Create the virtual environment:

```bash
python -m venv .venv
```

Activate the environment:

```bash
source .venv/bin/activate
```

Install the project dependencies when the dependency specification is available:

```bash
python -m pip install --upgrade pip
```

Run the environment validation script:

```bash
python src/utils/env_check.py
```

## Configuration

The default experiment configuration is stored in:

```text
configs/default.yaml
```

The currently verified configuration includes:

```yaml
seed: 42
device: "auto"
input_size: [512, 512]
```

## Evaluation

The primary evaluation metric is mean Intersection over Union:

```text
mIoU
```

Cross-dataset evaluation will compare models trained on one dataset or source-domain configuration against unseen target datasets. The S1–S6 experimental ladder will be used to isolate the effects of selected domain-shift factors.

## Project Status

**Phase P0 Completed — Entering Phase P1**

Official progress:

```text
P0: 5% / 5%
Total project progress: 5% / 100%
```

Completed P0 activities:

- Audited and updated `.gitignore`
- Added ignore rules for virtual environments, caches, datasets, results, and model artifacts
- Created `configs/default.yaml`
- Validated the local Python and PyTorch environment
- Confirmed CPU execution and seed configuration
- Resolved the initial Git history conflict
- Synchronized the repository with GitHub

Phase P1 will cover:

- Literature review
- Dataset analysis
- Annotation-policy comparison
- Domain-shift characterization
- Definition of the S1–S6 experimental protocol

## Reproducibility

The following information will be recorded for each experiment:

- Python and library versions
- Configuration file
- Random seed
- Dataset split
- Preprocessing pipeline
- Model architecture
- Training hardware
- Evaluation metrics
- Associated Git commit

## License

See the [`LICENSE`](LICENSE) file for the applicable project license and usage conditions.
