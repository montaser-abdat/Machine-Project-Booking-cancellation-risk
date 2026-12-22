# BookingGuard: rules for anyone (or any AI) editing this project

Full instructions: `docs/PROJECT_INSTRUCTIONS.md`. Decisions: `docs/METHODOLOGY_DECISIONS.md`.

- Target `is_canceled`, 1 = cancelled. Cost = FN + 2 x FP. Accuracy never selects a model.
- Splits are by **arrival date**: train Jul 2015 - Jun 2016, validation Jul - Dec 2016, test Jan - Aug 2017.
- Models are compared on `prospective_split()`: validation bookings created after 30 June 2016. Never report results on all validation arrivals as the headline.
- Development code may only call `load_development()` / `development_split()`.
  `load_sealed_test()` belongs to `src/final_evaluation.py`, which runs once and writes a lock. Never delete the lock.
- Only `config.FEATURES` may enter a model. Reasons for every excluded column are in `DATA_DICTIONARY.md`.
- Everything that learns from data (imputer, encoder, scaler, selector, PCA) lives inside a scikit-learn Pipeline.
- The model score is not a probability. Do not label it as one.
- Every reported number comes from a file in `reports/results/`. Never type results by hand.
- Log every run, including failures, in `reports/experiment_log.csv`.
- The 2017 period was seen in an earlier version of the project. Always disclose this.
- No force-push, no rewritten history. Talk to the student in simple Palestinian Arabic, code in English.
