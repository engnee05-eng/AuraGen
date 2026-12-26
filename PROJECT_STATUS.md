# AuraGen project status

## Implemented components

- The insurance form provides contextual guidance, a guided wizard and a downloadable PDF receipt.
- The FastAPI service handles scoring, assistance feedback and local proposal quotes.
- The cognitive pipeline extracts time-window features and predicts assistance need and workload.
- Local model training and research scripts are included under `ollama/` and `research/`.
- The M.Tech report is available in DOCX and PDF formats.

## Evidence and limitations

`data/model_metadata.json` records 2,175 training windows across 36 synthetic subjects. It reports a primary F1 of 0.9942 and a deployed-policy F1 of 0.9883 under subject-isolated evaluation. These figures describe the recorded experiment and do not establish performance on insurance customers.

The same metadata records zero real production training windows. The separate TutorTrace metrics show ROC-AUC 0.7828 and F1 0 at the recorded thresholds. External threshold transfer therefore needs further investigation. The research results are stored in `research/results/ml_experiments.json`.

## Continuation priorities

1. Reproduce cognitive-model tests in an environment where pytest can create temporary directories. The current workspace run encountered Windows access-denied errors during temporary directory setup.
2. Evaluate with appropriately consented, independently labeled insurance-form sessions before making real-world accuracy claims.
3. Compare thresholds on held-out external sessions and report precision, recall and false assistance rates alongside ROC-AUC.
4. Reconcile report claims with the saved experiment outputs and clearly identify synthetic and external results.
5. Verify the browser flows and local model benchmarks in the intended runtime environment. Their scripts are present, but their corresponding result files were absent in the inspected checkout.

## Local launch

Use `run.bat` on Windows or follow the setup commands in `README.md`. The application is a demonstration. Use fictional form data.
