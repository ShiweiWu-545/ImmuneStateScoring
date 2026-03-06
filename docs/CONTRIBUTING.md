# Contributing

Thank you for considering contributions to this repository.

## Scope

This repository supports reproducible analyses for the manuscript:

**A Scalable Immune State Scoring Framework Integrating High-Dimensional Cytometry to Quantify Immunological Aging and Tumor-Associated Remodeling**.

## How to Contribute

1. Open an issue describing the bug, improvement, or reproducibility concern.
2. Keep changes minimal and focused on one topic.
3. Update documentation when behavior, parameters, or outputs change.
4. Prefer repository-relative paths only. Do not add machine-specific absolute paths.

## Coding and Reproducibility Conventions

- Keep Python compatibility with the pinned environment in `requirements.txt`.
- Keep random seeds explicit in model and clustering scripts where possible.
- Avoid breaking existing script entry points used in `README.md`.
- When adding new datasets or outputs, document location and expected schema.

## Pull Request Checklist

- [ ] Code runs in the documented environment.
- [ ] Documentation updated (`README.md` and/or docs).
- [ ] No absolute local paths introduced.
- [ ] Output changes are explained.

## Contact

For scientific questions, please contact the corresponding authors listed in the manuscript.
