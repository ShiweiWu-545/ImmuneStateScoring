# Data Availability

## Summary

This repository contains analysis scripts, selected representative inputs, and a reduced set of example or processed files for demonstration and partial reproduction of the immune state scoring workflows.

The study framework described in the manuscript is based on high-dimensional peripheral blood immunophenotyping data including:

- Main cohort: 408 healthy donors + 442 cancer patients
- External cohort: 61 healthy donors + 11 cancer patients

## Data Sources

- Primary cohort source cited in manuscript:
  - Dyikanov D, et al. *Cancer Cell* (2024)
- External cohort from additional experimental platforms as described in manuscript Methods.

## Data in This Repository

- `data/example_csv/` contains representative example tables for demonstration and selected downstream analyses.
- `data/` also retains a small number of shared public or processed inputs required by released scripts, such as workflow figures and selected sampled cytometry tables.
- Some workflow-specific CSV inputs and intermediate tables are retained under `Immunity_score_*` and `Data Analysis/` only where they are required for the released code to run.
- This repository does not aim to provide the full study data collection or every derived output generated during manuscript preparation.

## Restrictions

- Full raw cohort data, complete local working datasets, and all manuscript-generation outputs are not included in this public repository snapshot.
- Data access may still be governed by source publication terms, institutional policy, or local ethics requirements.
- Users are responsible for compliance with local IRB/ethics and data-use requirements when reusing external or reconstructed datasets.

## Reuse Guidance

- Use only repository-relative paths.
- Keep column names and encodings consistent (`utf-8`/`gbk` as required by specific scripts).
- Preserve healthy/cancer grouping definitions when reproducing manuscript analyses.
- If full reproduction is required, replace the released example files with locally authorized full datasets using the same schema expected by the scripts.

