# Journal Open-Science Checklist

This checklist summarizes repository readiness for journal-style open code submission.

## Metadata and Legal

- [x] `LICENSE` present (Apache-2.0)
- [x] `CITATION.cff` present
- [x] Manuscript title and scope documented in `README.md`

## Environment and Dependency Locking

- [x] `requirements.txt` with pinned versions
- [x] `environment.yml` for Conda-based setup
- [x] Installation instructions included in `README.md`

## Reproducibility

- [x] End-to-end workflow commands documented
- [x] Data statement provided (`docs/DATA_AVAILABILITY.md`)
- [x] Reproducibility protocol provided (`docs/REPRODUCIBILITY.md`)
- [x] Figure-to-script traceability provided (`docs/FIGURE_TO_SCRIPT_MAPPING.md`)

## Repository Hygiene

- [x] Paths normalized to repository-relative format
- [x] Output directory convention established (`outputs/`)
- [x] Contribution guidelines included (`CONTRIBUTING.md`)
- [x] `.gitignore` included

## Remaining Risks / Recommended Next Improvements

- [ ] Add automated smoke tests for key pipelines (minimal CI)
- [ ] Add a small public toy dataset dedicated for one-command reproducibility
- [ ] Publish a release tag and DOI (e.g., Zenodo)
