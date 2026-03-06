# Reproducibility Guide

## Environment

1. Create environment:

```bash
conda create -n immune_state python=3.8 -y
conda activate immune_state
pip install -r requirements.txt
```

2. Optional for Monocle analyses:

- Install R (>=4.2) and required Monocle ecosystem packages.

## Recommended Execution Order

### A. 38-feature main workflow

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

### B. 15-feature baseline workflow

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

### C. 30-feature external validation workflow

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

## Output Expectations

Typical outputs include:

- intermediate CSV files
- model files (`.pkl`)
- statistical summaries
- manuscript-ready figures (`.jpg`, `.pdf`, `.tif`)

## Minimal Sanity Checks

- Score should show negative association with age in healthy cohorts.
- Healthy vs cancer score distributions should be significantly different.
- External validation should reproduce directionally consistent trends.

## Tested Status

Test date: March 6, 2026

Tested environment:

- Windows
- Python 3.8.20
- Local Conda environment: `immunity_score`
- Core dependencies imported successfully; `adjustText` was not installed but was not required by the README workflow steps

Execution summary:

- `Step1_Three_platform_model` completed successfully for the 15-feature, 30-feature, and 38-feature workflows.
- `Step2_cluster/Evalution_K.py` and `Step2_cluster/K-means.py` failed on this Windows machine with a scientific stack backend error: `OSError: [WinError -1066598273] Windows Error 0xc06d007f`, originating from `threadpoolctl` / `sklearn` / numerical backend calls.
- `Step2_cluster/pca_tsne_umap.py` in the 38-feature workflow also failed with the same fatal backend exception during PCA/SVD computation.
- `Step3_weight`, `Step4_score`, `Step5_Independent_verification`, `Step5-1_plot_cancer_healthy_score`, and `Step6_external_Independent_verification` generally executed their data-processing logic and printed intermediate statistics, but terminated during plotting, correlation, or figure-saving stages with the same Windows fatal exception (`0xc06d007f`) in NumPy / SciPy / Matplotlib / Seaborn backend calls.

Practical interpretation:

- Repository-relative paths are largely correct.
- Main input tables required by the README workflows are present.
- The current blocker for clean end-to-end execution is the Windows numerical backend stack, not missing repository files.
