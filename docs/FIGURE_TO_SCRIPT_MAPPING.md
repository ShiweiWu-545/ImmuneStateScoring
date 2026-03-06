# Figure-to-Script Mapping

This document links major manuscript analyses to script locations in this repository.

## Core Workflow Figure

- Workflow diagram:
  - `docs/figures/workflow_model.png`
  - `data/workflow_model.png`

## Model Development and Scoring

- 38-feature training workflow:
  - `Immunity_score_38feature/Step1_Three_platform_model/`
  - `Immunity_score_38feature/Step2_cluster/`
  - `Immunity_score_38feature/Step3_weight/random_forest_lightgbm_weights.py`
  - `Immunity_score_38feature/Step4_score/score.py`

- 15-feature baseline workflow:
  - `Immunity_score_15feature/Step1_Three_platform_model/`
  - `Immunity_score_15feature/Step2_cluster/`
  - `Immunity_score_15feature/Step3_weight/random_forest_lightgbm_weights.py`
  - `Immunity_score_15feature/Step4_score/score.py`

- 30-feature external transfer and validation:
  - `Immunity_score_30feature/Step6_external_Independent_verification/`

## Statistical and Differential Analyses

- Correlation and differential analyses:
  - `Data Analysis/1.Correlation_difference_analysis/`

## UMAP and Cell Landscape Analyses

- UMAP and gating analyses:
  - `Data Analysis/2.UMAP/1.Gate/`

## Pseudotime / Monocle Analyses

- Monocle scripts and intermediates:
  - `Immunity_score_30feature/monocle/`
  - `Immunity_score_38feature/monocle/`
  - `Immunity_score_38feature/monocle_healthy_cancer/`

