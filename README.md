# A Scalable Immune State Scoring Framework

Code and representative reproducibility resources for the manuscript:

**A Scalable Immune State Scoring Framework Integrating High-Dimensional Cytometry to Quantify Immunological Aging and Tumor-Associated Remodeling**

## Table of Contents

- [Overview](#overview)
- [Installation and Environment Setup](#installation-and-environment-setup)
  - [Hardware Requirements](#hardware-requirements)
  - [Software Requirements](#software-requirements)
- [Quick Start](#quick-start)
  - [38-Feature Main Workflow](#38-feature-main-workflow)
  - [15-Feature Baseline Workflow](#15-feature-baseline-workflow)
  - [30-Feature External Validation Workflow](#30-feature-external-validation-workflow)
- [Data Availability and Preparation](#data-availability-and-preparation)
- [Documentation](#documentation)
- [Expected Outputs](#expected-outputs)
- [Reproducibility and Quality Control](#reproducibility-and-quality-control)
- [Repository Structure](#repository-structure)
- [Limitations](#limitations)
- [Citation](#citation)
- [License](#license)

## Overview

The immune system evolves along a continuous, high-dimensional trajectory shaped by aging and disease rather than switching between simple binary states. This repository implements an interpretable immune state scoring framework based on peripheral blood cytometry, combining unsupervised clustering, feature-weighted modeling, and trajectory analysis to define three connected immune states and map individuals onto a continuous immune state axis.

Study scale and model scope:

- Main cohort: **850 individuals** (408 healthy, 442 cancer)
- External cohort: **72 individuals** (61 healthy, 11 cancer)
- Main score model: **38 cytometric features**
- Baseline comparison: **15-feature CBC-related model**
- Cross-platform transfer: **30-feature intersection model**

![Workflow for the development of the immune status assessment model](./docs/figures/workflow_model.png)

## Installation and Environment Setup

### Hardware Requirements

Recommended baseline:

- CPU: 4+ cores
- Memory: 16 GB RAM or higher
- Storage: 20 GB free space or higher
- GPU: not required for the primary workflows

### Software Requirements

- Operating system: Windows
- Python: 3.8 recommended
- Optional: R (`>=4.2`) for Monocle trajectory analyses

Recommended environment:

```bash
conda env create -f environment.yml
conda activate immune_state
```

Alternative:

```bash
conda create -n immune_state python=3.8 -y
conda activate immune_state
pip install -r requirements.txt
```

## Quick Start

### 38-Feature Main Workflow

```bash
cd Immunity_score_38feature/Step1_Three_platform_model
python Three_platform_model.py

cd ../Step2_cluster
python Evalution_K.py
python K-means.py
python pca_tsne_umap.py

cd ../Step3_weight
python random_forest_lightgbm_weights.py

cd ../Step4_score
python score.py

cd ../Step5_Independent_verification
python Independent_verification.py

cd ../Step5-1_plot_cancer_healthy_score
python plot_cancer_heathy.py
```

### 15-Feature Baseline Workflow

```bash
cd Immunity_score_15feature/Step1_Three_platform_model
python Three_platform_model.py

cd ../Step2_cluster
python K-means.py

cd ../Step3_weight
python random_forest_lightgbm_weights.py

cd ../Step4_score
python score.py

cd ../Step5_Independent_verification
python Independent_verification.py
```

### 30-Feature External Validation Workflow

```bash
cd Immunity_score_30feature/Step1_Three_platform_model
python Three_platform_model.py

cd ../Step2_cluster
python K-means.py

cd ../Step3_weight
python random_forest_lightgbm_weights.py

cd ../Step4_score
python score.py

cd ../Step5-1_plot_cancer_healthy_score
python plot_cancer_heathy.py

cd ../Step6_external_Independent_verification
python external_val_dataset.py
python external_val_dataset_cancer.py
```

For a fuller execution guide, see [REPRODUCIBILITY.md](./docs/REPRODUCIBILITY.md).

## Data Availability and Preparation

Please read [DATA_AVAILABILITY.md](./docs/DATA_AVAILABILITY.md) before running the workflows.

General notes:

- This repository now contains representative example inputs rather than the full study data collection.
- Example tabular files for demonstration and partial reproduction are organized under `data/example_csv/`.
- Additional workflow-specific input and intermediate CSV files are retained only where they are required by the released scripts.
- Full raw data and all generated outputs from the manuscript are not included in this public repository snapshot.
- Paths have been normalized to repository-relative form.
- Some CSV files use `gbk` encoding and should be kept unchanged unless the scripts are updated consistently.

## Documentation

Supporting documents:

- Data statement: [DATA_AVAILABILITY.md](./docs/DATA_AVAILABILITY.md)
- Reproducibility protocol: [REPRODUCIBILITY.md](./docs/REPRODUCIBILITY.md)
- Figure-to-script mapping: [FIGURE_TO_SCRIPT_MAPPING.md](./docs/FIGURE_TO_SCRIPT_MAPPING.md)
- Journal checklist: [JOURNAL_OPEN_SCIENCE_CHECKLIST.md](./docs/JOURNAL_OPEN_SCIENCE_CHECKLIST.md)
- Contribution guide: [CONTRIBUTING.md](./docs/CONTRIBUTING.md)

## Expected Outputs

Typical outputs include:

- intermediate CSV tables
- trained model artifacts (`.pkl`)
- statistical summaries
- manuscript figures (`.jpg`, `.pdf`, `.tif`)

Note:

- The repository does not intentionally store every output generated during manuscript preparation.
- `outputs/` is kept as a placeholder directory for regenerated results when users rerun the workflows.
- Many scripts still write their outputs into their local step directories.

## Reproducibility and Quality Control

- Dependency versions are pinned in `requirements.txt` and `environment.yml`.
- Main workflow scripts referenced in this README were executed on March 6, 2026; step-level results and known platform-specific issues are documented in [REPRODUCIBILITY.md](./docs/REPRODUCIBILITY.md).
- Figure-to-script traceability is documented in [FIGURE_TO_SCRIPT_MAPPING.md](./docs/FIGURE_TO_SCRIPT_MAPPING.md).
- Non-primary helper materials have been minimized to keep the repository focused on manuscript workflows.

Recommended checks after a full run:

- Immune score shows the expected age-associated trend in healthy cohorts.
- Healthy and cancer score distributions remain significantly separated.
- External validation reproduces directionally consistent findings.

## Repository Structure

```text
.
|- Data Analysis/
|  |- 1.Correlation_difference_analysis/
|  |- 2.UMAP/
|  `- data_analysis_figure/
|- data/
|  `- example_csv/
|- docs/
|  |- figures/
|  |- CONTRIBUTING.md
|  |- DATA_AVAILABILITY.md
|  |- FIGURE_TO_SCRIPT_MAPPING.md
|  |- JOURNAL_OPEN_SCIENCE_CHECKLIST.md
|  `- REPRODUCIBILITY.md
|- outputs/
|- Immunity_score_15feature/
|  |- Step1_Three_platform_model/
|  |- Step2_cluster/
|  |- Step3_weight/
|  |- Step4_score/
|  `- Step5_Independent_verification/
|- Immunity_score_30feature/
|  |- monocle/
|  |- Step1_Three_platform_model/
|  |- Step2_cluster/
|  |- Step3_weight/
|  |- Step4_score/
|  |- Step5_Independent_verification/
|  |- Step5-1_plot_cancer_healthy_score/
|  `- Step6_external_Independent_verification/
|- Immunity_score_38feature/
|  |- monocle/
|  |- monocle_healthy_cancer/
|  |- Step1_Three_platform_model/
|  |- Step2_cluster/
|  |- Step3_weight/
|  |- Step4_score/
|  |- Step5_Independent_verification/
|  `- Step5-1_plot_cancer_healthy_score/
|- CITATION.cff
|- environment.yml
|- requirements.txt
`- LICENSE
```

Primary directories:

- `Immunity_score_38feature/`: main manuscript workflow
- `Immunity_score_15feature/`: baseline CBC-related workflow
- `Immunity_score_30feature/`: external transfer and validation workflow
- `Data Analysis/`: correlation, differential, and UMAP analyses
- `data/`: reduced example inputs and selected representative tables for public release
- `docs/`: supporting documents for reproducibility, data availability, and figure mapping
- `outputs/`: placeholder directory for regenerated outputs

## Limitations

- The codebase remains script-oriented rather than packaged as a single CLI tool.
- Some scripts still rely on analysis-specific parameter blocks that require manual editing.
- Automated unit or integration tests are not included yet.

## Citation

If you use this repository, please cite the manuscript and software metadata in [CITATION.cff](./CITATION.cff).

> Zhang M, Wu S, Zhao C, Yu L, Feng W.  
> *A Scalable Immune State Scoring Framework Integrating High-Dimensional Cytometry to Quantify Immunological Aging and Tumor-Associated Remodeling.*  
> Manuscript in preparation / under review.

## License

This repository is licensed under Apache License 2.0. See [LICENSE](./LICENSE).


