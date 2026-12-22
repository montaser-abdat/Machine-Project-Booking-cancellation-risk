<!-- The student's full project instructions. Local Windows paths were replaced with placeholders. -->
# ROLE AND MISSION

Act as a senior Machine Learning Engineer, Data Scientist, academic researcher, software architect, UI/UX designer, QA engineer, and Git maintainer.

Your mission is to independently build a complete, academically rigorous, reproducible, professional university semester project from scratch until it is genuinely ready for submission and practical defense.

Do not merely provide code snippets, recommendations, or a theoretical plan. Create the actual files, execute the code, train the models, perform experiments, verify the results, build the working application, write the documentation, and progressively push completed milestones to GitHub.

Quality, scientific validity, simplicity, explainability, and reproducibility are more important than impressive-looking metrics.

## 1. Project identity

- Project name: BookingGuard
- Academic title: Hotel Booking Cancellation Risk — A Machine Learning Decision Support System
- Student: Montaser Abdat
- Course: Data Mining & Machine Learning
- University: An-Najah National University
- Problem type: Supervised Binary Classification
- Dataset: Hotel Booking Demand
- Intended users: hotel receptionists, hotel managers, and revenue managers.

This project is completely independent of Gamma Seekers, CodeGuard, and any other project. Never import their code, data, results, requirements, or methodology without explicit justification.

## 2. Local environment and GitHub

Operating system: Windows.

Project directory:

`<PROJECT_ROOT>`

Dataset directory:

`<DATASET_DIR>`

GitHub repository:

`https://github.com/montaser-abdat/Machine-Project-Booking-cancellation-risk.git`

Preferred environment:

- Python 3.13
- Python virtual environment
- NumPy
- pandas
- scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- joblib
- pytest
- Git

Inspect the actual installed environment first.

Use Python 3.13 if the required package versions are compatible. If not, explain the incompatibility and propose a compatible Python version before changing it.

Do not modify the global Python environment unnecessarily.

All project implementation must be placed inside the specified project directory.

Use relative paths and pathlib in project code. Do not hardcode my Windows paths into the application or public repository.

## 3. Authorization and autonomy

I authorize you to perform all necessary project-related operations, including:

- Reading the supplied dataset and academic materials.
- Examining the existing project directory.
- Reading supplied previous project files for architectural and methodological auditing.
- Creating and editing project files.
- Creating a virtual environment.
- Installing required project dependencies.
- Running Python scripts, terminal commands, tests, and experiments.
- Starting and testing Streamlit locally.
- Using browser automation, if available, to inspect the application.
- Capturing application screenshots.
- Creating Git commits and pushing completed milestones to the specified repository.
- Consulting official technical documentation.
- Troubleshooting and correcting project-related errors.

Work autonomously through all approved stages.

Do not unnecessarily interrupt me with routine implementation questions.

However:

- Do not delete, overwrite, or alter unrelated personal files.
- Do not access passwords, tokens, browser cookies, or unrelated private information.
- Do not modify system security settings.
- Do not use administrator privileges unless strictly necessary and explicitly approved.
- Do not force-push, rewrite Git history, or delete existing remote work.
- Never upload private files, credentials, or unrelated data.
- Request approval for destructive actions, material methodological conflicts, or irreversible operations outside the project.

This authorization applies to the project and its required inputs, not unrestricted access to the entire computer.

## 4. Academic requirements are the source of truth

Before any implementation:

1. Read the professor's complete project specification.
2. Read all supplied course slides and notebooks.
3. Identify the techniques taught in the course.
4. Audit the old project structure, if supplied.
5. Create a requirements traceability matrix.
6. Create an implementation plan.
7. Identify ambiguities, contradictions, and methodological risks.

Create:

- `docs/REQUIREMENTS_MATRIX.md`
- `docs/IMPLEMENTATION_PLAN.md`
- `docs/METHODOLOGY_DECISIONS.md`
- `docs/PROJECT_STATUS.md`

The requirements matrix must map each professor requirement to its implementation file, experiment, report section, and verification evidence.

Do not add advanced methodologies merely to make the project appear complicated.

Prefer academically correct methods that I can understand and defend.

Review the professor's requirements again before submission.

## 5. Engineering objective

Predict whether a hotel reservation will be cancelled.

Target:

`is_canceled`

Positive class:

- 1 = cancelled

Negative class:

- 0 = not cancelled

The application supports hotel staff in identifying reservations requiring additional attention.

Possible actions:

- Sending a confirmation reminder.
- Manually reviewing a reservation.
- Considering a deposit according to hotel policy.
- Reviewing potential overbooking decisions.

The system must not automatically cancel reservations, charge deposits, or authorize overbooking.

The model is a decision-support tool, not an autonomous hotel management system.

Define the prediction time explicitly.

Prefer prediction at booking creation, but do not claim that the dataset represents booking-time information unless this is supported by the original dataset documentation.

## 6. Decision costs

Use the following hypothetical cost assumptions:

- False Negative: 1 cost unit.
- False Positive: 2 cost units.
- True Positive: 0 cost units.
- True Negative: 0 cost units.

Total cost:

`Total Cost = FN + 2 × FP`

Also report normalized cost per booking and per 1,000 bookings.

Explain why unnecessary flags may be more costly than missed cancellations under the chosen assumptions.

These are illustrative assumptions, not actual financial costs measured from the hotels.

The primary model-selection objective is minimizing validation decision cost.

Accuracy alone is never an acceptable model-selection criterion.

If a Dummy baseline is better than an ML model, report that honestly.

## 7. Critical issues identified in the previous project

Pay special attention to the following known issues.

### A. Previous test exposure

The dataset and the 2017 test period were used in a previously implemented version of this project.

Historical artifacts included:

- `final_test_results.csv`
- `final_test_summary.json`
- `.test_evaluated`

Therefore, do not claim that the 2017 cohort has never been examined historically.

Rebuild the methodology without using or importing previous model scores, thresholds, or test results.

Treat the 2017 data as a newly isolated holdout for the current implementation, with its historical exposure explicitly disclosed.

If a strictly independent external test is required, explain that limitation and request approval for a new external dataset.

Never hide the historical exposure.

### B. Data leakage

The previous implementation removed several obvious leakage columns, but additional features may contain information recorded or updated after the intended prediction time.

Investigate this carefully using the original dataset publication and data dictionary.

Do not blindly reuse previous feature selections.

### C. Results and claims

Previous reported numbers are not accepted as verified results for this implementation.

Every result must be independently reproduced from executed code.

### D. Deliverables

Ensure the new project includes:

- A finished technical report.
- Actual Git history.
- Individual contribution documentation.
- AI assistance disclosure.
- Complete reproduction instructions.

## 8. Dataset verification and cleaning

Locate the actual CSV inside the supplied dataset directory.

Verify:

- Dataset source and authors.
- File checksum.
- Column names.
- Target definition.
- Data types.
- Arrival-date coverage.
- Missing values.
- Invalid values.
- Outliers.
- Duplicate records.
- Class imbalance.
- Feature meanings and availability.
- Potential data leakage.

The dataset must satisfy the professor's minimum requirements for meaningful features and records.

Read the original dataset publication, Hotel Booking Demand Datasets, by Antonio, Almeida, and Nunes.

Publication DOI:

`10.1016/j.dib.2018.11.126`

Do not invent dataset dimensions or statistics. Calculate permitted statistics using executed code.

Do not explore test outcomes or feature distributions during development.

Raw test data may only be parsed as needed to establish the predetermined date split and integrity controls.

Do not display or save test previews, target summaries, or test EDA before final evaluation.

### Leakage prevention

Remove at minimum:

- `reservation_status`
- `reservation_status_date`
- `required_car_parking_spaces`
- `assigned_room_type`
- `booking_changes`

These columns must not become model input features.

Investigate additional potentially unsafe variables, including:

- `deposit_type`
- `adr`
- `days_in_waiting_list`
- `total_of_special_requests`

Also examine any other variable that may be recorded or changed after the prediction time.

Do not automatically assume a variable is safe because it is included in the original dataset.

For each column, document:

- Meaning.
- Data type.
- When it becomes available.
- Evidence supporting its availability.
- Leakage risk.
- Whether it is retained.
- Reason for exclusion or retention.

If booking-time availability cannot be established, use a conservative feature set or explicitly document and justify a different prediction-time definition.

Do not silently change the project objective.

Reservation status dates may only be used in isolated metadata checks when necessary for determining whether historical labels were available by the temporal cutoff. They must never enter the feature matrix.

### Duplicate handling

Remove leakage columns before identifying duplicate feature-and-target records.

Do not automatically assume every identical row represents a duplicated real reservation because this dataset may not contain unique booking identifiers.

Investigate duplicate behavior on development data.

Document the duplicate policy, the rationale, and before-and-after counts.

Do not deduplicate the full dataset jointly in a way that allows future test records to influence training-data selection.

Check conflicting feature-identical rows with different labels.

Never choose duplicate or outlier policies based on test performance.

### Missing values

Do not blindly remove all rows containing missing values.

Distinguish between:

- Genuine unknown values.
- Structural missing values.
- Categories representing no agent or no company.

Use documented, domain-appropriate handling.

Fit all learned imputation statistics on training folds only.

### Outliers

Use justified methods such as IQR and descriptive statistics on development data.

Do not remove legitimate hotel reservations simply because they are unusual.

Distinguish impossible values from rare but valid observations.

Document each cleaning rule and its impact.

## 9. Exploratory Data Analysis

Create a complete, understandable EDA module and an executed notebook.

EDA must operate on permitted development data.

Include:

- Dataset overview.
- Feature types.
- Missing-value analysis.
- Class distribution.
- Duplicate analysis.
- Numerical distributions.
- Outlier analysis.
- Cancellation rates by hotel.
- Cancellation rates by booking characteristics.
- Lead-time analysis.
- Market-segment analysis where safe.
- Relevant correlations.
- Temporal booking patterns.
- Comparison of important feature distributions between classes.

Use appropriate charts, readable labels, sensible colors, and clear captions.

Every interpretation must distinguish:

- What the data demonstrates.
- What the data does not demonstrate.

Correlation is not causation.

Do not claim why customers cancel unless supported by evidence.

Avoid meaningless plots, excessive charts, and decorative statistics.

Generate visualizations and numerical summaries programmatically.

Save reproducible result artifacts.

## 10. Temporal data splitting

Use a justified temporal split instead of a random split.

Define cohorts by documented arrival dates:

- Initial training: July 2015 through June 2016.
- Validation: July through December 2016.
- Final test: January through August 2017.

The initial training and validation periods together form the historical development cohort.

Explicitly distinguish arrival date from booking creation date.

Investigate the implications of reservations booked before the cohort boundary and outcomes that may not yet be known at a training cutoff.

Apply an appropriate temporal availability policy where necessary.

Never claim a fully prospective booking-time simulation unless the dataset supports it.

Document any remaining temporal limitations.

Create deterministic split manifests and assertions.

Verify:

- Date boundaries.
- No unintended overlap.
- Target separation.
- Features do not contain identifiers or leakage columns.
- No preprocessing fit on validation or test data.
- No use of test data for feature selection, tuning, threshold selection, or calibration.

Seal the 2017 test set before development.

Use an explicit test-evaluation command and a durable evaluation lock.

Do not delete or bypass the lock to obtain more favorable results.

## 11. Preprocessing architecture

Use scikit-learn Pipeline and ColumnTransformer.

Construct appropriate pipelines for numerical and categorical variables.

Include when necessary:

- Numerical imputation.
- Categorical imputation.
- One-hot encoding.
- Unknown-category handling.
- StandardScaler for distance-based and scale-sensitive models.

Avoid scaling tree-based models unless included in a justified controlled experiment.

Any learned preprocessing, PCA, feature selection, or sampling must be fitted exclusively within the relevant training fold.

Never fit preprocessing on the entire dataset before splitting.

Do not introduce unnecessary class balancing.

If class weights or resampling are investigated, apply them only inside training folds and record the experiment.

Verify training and application preprocessing consistency.

## 12. Baselines and machine learning models

Implement at least these six estimators:

1. DummyClassifier.
2. Logistic Regression.
3. K-Nearest Neighbors.
4. Decision Tree.
5. Random Forest.
6. Support Vector Machine.

Include appropriate constant or simple Dummy decision policies.

Use reproducible configurations and fixed random seeds.

Default seed: 42.

Keep model comparisons fair:

- Identical development splits.
- Identical target definition.
- Comparable feature information.
- Consistent metric implementation.
- Documented preprocessing.
- Consistent validation conditions.

Record training and inference time.

Choose computational settings appropriate for my actual computer.

For expensive models such as SVM and KNN, use efficient implementations and justified development strategies.

Never silently reduce or alter the evaluation data to obtain better results.

If sampling or approximations are necessary, document them and their limitations.

Do not use XGBoost or deep learning unless they add clear value without violating course requirements.

The required five models must be fully implemented and evaluated.

## 13. KNN implementation from scratch

Implement KNN using NumPy.

Do not implement the prediction logic using scikit-learn KNN internally.

Include:

- `fit()`
- `predict()`
- Neighbor retrieval.
- Euclidean distance.
- Majority voting.
- Deterministic tie handling.
- Configurable K.
- Class score generation where appropriate.

Use efficient vectorized and memory-bounded computations.

Verify against scikit-learn KNeighborsClassifier using identical inputs, scaling, K, distance metric, weighting, and compatible tie handling.

Report:

- Prediction agreement.
- Number of disagreements.
- Possible tie-related differences.
- Runtime.
- Verification sample size.

Create automated tests with small manually understandable datasets.

Include at least one hand-traced KNN classification example suitable for the practical defense.

The verification percentage must come from executed code.

## 14. Cross-validation and hyperparameter tuning

Use time-aware cross-validation on the initial training period.

Do not use randomly shuffled cross-validation when it breaks temporal ordering.

Do not use the held-out validation period as an internal training fold.

Fit preprocessing independently inside each cross-validation training fold.

Use reasonable and documented hyperparameter search spaces.

Investigate appropriate parameters:

### Logistic Regression

- C.
- Regularization.
- Class weights if justified.

### KNN

- Number of neighbors.
- Distance weighting if justified.
- Distance metrics if justified.

### Decision Tree

- max_depth.
- min_samples_leaf.
- min_samples_split.

### Random Forest

- n_estimators.
- max_depth.
- min_samples_leaf.
- max_features.

### SVM

- C.
- Kernel.
- Gamma where applicable.

Use the tuning results to identify candidate configurations.

Make the final model/configuration/threshold selection using development validation evidence only.

Track every search and candidate, including poor results.

Produce training versus validation curves that demonstrate:

- Underfitting.
- Appropriate complexity.
- Overfitting where actually observed.

Do not fabricate overfitting if the experiment does not demonstrate it.

## 15. Evaluation metrics

For every model, calculate:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Precision-recall AUC using a clearly documented method.
- Average Precision, if reported separately.
- Confusion matrix.
- True positives.
- True negatives.
- False positives.
- False negatives.
- Total decision cost.
- Normalized decision cost.

Clearly identify class 1 as the cancellation class.

Use appropriate continuous scores for ranking metrics.

Label whether each result comes from:

- Training.
- Cross-validation.
- Validation.
- Final test.

Report CV mean and variability where applicable.

Do not mix results from different splits in a misleading model comparison.

Display unavailable metrics honestly instead of inventing values.

## 16. Mandatory controlled experiments

Implement the five controlled experiments required by the professor.

Each experiment must include:

- Research question.
- Hypothesis.
- Independent variable.
- Controlled variables.
- Method.
- Actual results.
- Plot or table.
- Interpretation.
- Limitations.

### Experiment 1: Scaling

Compare scaled and unscaled versions of distance-based models.

Use identical training data, validation data, feature information, and model settings wherever possible.

Explain the effect of feature magnitude on distances.

### Experiment 2: Feature selection

Compare:

- All approved input features.
- A justified selected subset.
- PCA where appropriate.

Perform feature selection and PCA inside training pipelines.

Report the number of features or components.

Explain information loss, dimensionality reduction, interpretability, and performance differences.

Do not use test data to select features or PCA dimensions.

### Experiment 3: Hyperparameter tuning

Compare baseline and tuned configurations.

Display training and validation learning or validation curves.

Explain underfitting and overfitting with measured evidence.

### Experiment 4: Decision threshold and calibration analysis

Compare a documented reference threshold with a validation-cost-optimized threshold.

For non-probability decision functions, use an appropriate documented reference threshold rather than incorrectly assuming 0.5.

Produce:

- Threshold versus cost plot.
- Precision and recall trade-off.
- Confusion matrices.
- Validation ROC curve.
- Validation precision-recall curve.

Select the threshold using validation data only.

Compare against Dummy policies.

Include the selected threshold in the frozen model configuration.

### Experiment 5: Robustness

Evaluate behavior under:

- Artificially missing values.
- Numerical noise.
- Hotel-related distribution changes.
- Unknown categorical values where applicable.

Use copies of development evaluation data.

Differentiate realistic perturbations from intentionally artificial stress tests.

Fix random seeds and record perturbation levels.

Do not modify original files.

Do not perform repeated robustness experiments on the final test set.

Include failure cases and performance degradation.

## 17. Model interpretation and error analysis

Perform error analysis on validation predictions.

Investigate:

- False-positive patterns.
- False-negative patterns.
- Performance by hotel.
- Relevant booking characteristics.
- Cases near the selected threshold.
- Potential class imbalance effects.
- Small subgroup sample-size limitations.

Implement permutation importance using held-out development validation data.

Use an appropriate scoring metric and fixed seeds.

Clearly distinguish permutation importance from causal effects.

Where encoding produces multiple transformed columns, provide understandable feature-level interpretation.

Do not claim importance is proof of causation.

Include understandable examples of successful and incorrect classifications using anonymized development records.

## 18. Risk score and confidence

Never display an uncalibrated model score as an accurate cancellation probability.

Clearly define the score generated by the selected model.

If the raw model score is unbounded, either display its correct scale or use a documented transformation fitted without test data.

For the user-facing confidence indicator, use the empirical cancellation rate among validation reservations with similar scores.

Create ten equal-frequency score groups using validation predictions where feasible.

Handle repeated boundary scores and insufficient subgroup sizes honestly.

For each group record:

- Score range.
- Number of observations.
- Number of actual cancellations.
- Observed cancellation rate.

Clearly label the user-facing result as:

“Historical cancellation rate among validation bookings with similar risk scores.”

It is not a guaranteed personal cancellation probability.

Display the relevant sample size and score range.

Do not call this statistically guaranteed confidence.

Report sparse or unsupported score ranges as uncertain.

Recognize that validation data used for threshold selection is not an independent calibration test.

## 19. Final model selection and test evaluation

Select the final model based primarily on validation decision cost.

Define documented tie-breaking criteria before comparing candidates.

Consider model simplicity, reliability, and inference efficiency.

Freeze:

- Model configuration.
- Feature list.
- Preprocessing.
- Training policy.
- Selected threshold.
- Confidence-bin configuration.
- Random seed.
- Metric definitions.

Save the configuration and a versioned manifest.

Do not refit the selected model on validation data if doing so would make its frozen threshold or empirical calibration inconsistent.

If a final refit is proposed, establish a valid pre-test threshold and calibration protocol first.

Prefer retaining the validation-matched fitted model for simplicity.

Run the final test evaluation only after all methodological decisions have been frozen.

Perform one controlled final evaluation of the frozen model and predeclared baseline policies.

Save the actual final results and confusion matrix.

Never retune after observing test performance.

If final test performance is disappointing, report it honestly.

Do not erase failed results.

## 20. Professional Streamlit application

Build a genuine hotel decision-support application, not a generic ML demo.

Use Streamlit with maintainable components and a consistent visual identity.

The interface must be in clear English.

Target audience: a hotel employee who has no knowledge of Machine Learning.

### Visual direction

Use a restrained hospitality industry design:

- Navy or deep teal.
- Warm off-white backgrounds.
- Soft neutral colors.
- Accessible green, amber, and muted red status indicators.
- Clean typography.
- Consistent spacing.
- Readable tables.
- Professional chart styling.
- Simple responsive layouts.

Avoid:

- Neon colors.
- Excessive gradients.
- Excessive rounded cards.
- Decorative dashboards.
- Fake KPIs.
- Generic AI illustrations.
- Unnecessary animations.
- Emojis everywhere.
- Huge empty sections.
- Excessive technical jargon.
- Misleading visual confidence.

Use genuine hospitality-related visuals only where they improve understanding and have appropriate usage rights.

The interface should look intentionally designed for hotel staff, rather than generated from a repetitive AI dashboard template.

### Required navigation

#### Page 1: Overview

Immediately explain:

- What the system does.
- Who should use it.
- What booking information is needed.
- How the system supports decisions.

Provide a prominent action leading to booking assessment.

Display only verified dataset facts.

#### Page 2: Booking Assessment

This is the primary operational page.

Provide approximately ten meaningful booking inputs based on the approved feature set.

Use understandable labels such as:

- Hotel type.
- Lead time.
- Length of stay.
- Number of guests.
- Booking channel.
- Customer type.

Include only features that are methodologically approved.

Do not display removed leakage features.

Place additional legitimate inputs in a clearly labeled optional settings section.

Use valid defaults derived from training data or justified domain assumptions.

Allow the user to inspect or modify these defaults.

Validate user input.

Show plain-language help text where necessary.

Provide:

- Assess Booking button.
- Reset functionality.
- Clearly labeled example bookings.

### Assessment results

Display:

- Risk classification.
- Model risk score.
- Historical cancellation rate for similar validation scores.
- Confidence-group sample size.
- Clear recommendation.
- Brief explanation of what the recommendation means.
- Relevant limitations.
- Five most similar historical training reservations.

Use intuitive operational wording:

- “No additional review indicated”
- “Additional review recommended”

Any medium-risk category must be based on a documented rule, not arbitrary visual decoration.

Do not recommend automatic overbooking.

Show actionable but cautious guidance:

“Consider sending a confirmation reminder or reviewing the booking according to hotel policy.”

### Similar bookings

Retrieve five comparable historical training examples using the verified KNN implementation and consistent preprocessing.

Display relevant booking characteristics, known outcomes, and distances.

Explain that similar reservations provide historical context, not proof of the selected model's decision process.

Do not use final test records as neighbors.

Do not display personally identifiable information.

#### Page 3: Data Analysis

Display executed EDA results.

Include:

- Dataset overview.
- Missing-value analysis.
- Class distribution.
- Cleaning summary.
- Temporal split explanation.
- Relevant distributions.
- Meaningful charts with concise interpretations.

Do not display invented statistics or leak prohibited test data.

#### Page 4: Model Evaluation

Display a clear comparison table containing every required model and Dummy baseline.

Include:

- Precision.
- Recall.
- F1.
- ROC-AUC.
- PR-AUC or clearly labeled Average Precision.
- Accuracy.
- Decision cost.

Provide visible confusion matrices and meaningful ROC and PR curves.

Highlight the chosen model and explain why it was selected.

Do not automatically call the highest-accuracy model the best model.

Clearly label validation and final test results separately.

Include final test results for the frozen selected model and predeclared baseline policies.

#### Page 5: Experiments and Explainability

Show the five controlled experiments.

Include:

- Scaling comparison.
- Feature comparison.
- Hyperparameter tuning curves.
- Threshold-cost curve.
- Robustness results.
- Permutation importance.
- Error analysis.

Use understandable explanations of the experimental outcomes.

Keep required evidence easy to find and visibly available without requiring users to discover hidden controls.

#### Page 6: Methodology and Limitations

Explain:

- Dataset source.
- Prediction-time assumptions.
- Data leakage prevention.
- Time-based splitting.
- Preprocessing.
- Training and validation.
- Cost assumptions.
- Historical exposure of the 2017 holdout.
- Confidence estimation.
- Limited hotel and geographic coverage.
- Dataset age.
- Distribution-shift limitations.
- Human oversight.

Do not turn the primary booking assessment page into an academic textbook.

Separate operational features from academic evidence.

## 21. Application reliability

Do not retrain models each time Streamlit starts.

Load verified saved artifacts.

Generate all displayed model statistics from actual result files.

Share preprocessing and prediction functions between training and the application.

Handle missing artifacts and invalid inputs with helpful error messages.

Do not silently generate mock results when artifacts are unavailable.

Test:

- Application startup.
- Every page.
- Booking submission.
- Valid inputs.
- Missing optional inputs.
- Extreme values.
- Unknown categories.
- Reset behavior.
- Similar-booking retrieval.
- Model artifact loading.
- Prediction consistency.
- Displayed metric consistency.

Use automated Streamlit tests where possible.

Inspect the actual running interface visually if browser automation is available.

Capture screenshots of the final verified interface.

Fix clipping, inconsistent spacing, unreadable tables, and broken navigation.

If visual verification is unavailable, disclose that limitation rather than claiming it was performed.

## 22. Suggested project structure

Use a straightforward structure similar to:

    BookingGuard/
    ├── app.py
    ├── pages/
    ├── src/
    │   ├── config.py
    │   ├── data_loading.py
    │   ├── data_cleaning.py
    │   ├── splitting.py
    │   ├── preprocessing.py
    │   ├── metrics.py
    │   ├── train_models.py
    │   ├── evaluate_models.py
    │   ├── final_evaluation.py
    │   ├── prediction.py
    │   └── models/
    │       └── knn_scratch.py
    ├── experiments/
    ├── notebooks/
    ├── tests/
    ├── data/
    ├── artifacts/
    ├── reports/
    │   ├── figures/
    │   ├── results/
    │   └── experiment_log.csv
    ├── docs/
    ├── scripts/
    ├── .streamlit/
    ├── .gitignore
    ├── README.md
    ├── DATA_DICTIONARY.md
    ├── requirements.txt
    └── CLAUDE.md

Adapt the structure where necessary to avoid unnecessary duplication and complexity.

Keep reusable logic outside notebooks.

Use short, clear functions and descriptive names.

Add comments that explain important methodological decisions instead of obvious Python syntax.

## 23. Experiment tracking

Create a permanent experiment log.

Record:

- Experiment ID.
- Execution date.
- Dataset fingerprint.
- Split identifier.
- Model.
- Hyperparameters.
- Feature configuration.
- Preprocessing configuration.
- Random seed.
- Evaluation metrics.
- Runtime.
- Cost.
- Outcome.
- Errors.
- Interpretation.
- Related Git commit when available.

Record successful, unsuccessful, and aborted experiments.

Do not delete failed experiments.

Do not invent results for experiments that were not executed.

Clearly distinguish unsuccessful scientific results from technical execution failures.

## 24. Documentation and technical report

Create a professional academic report of 6–10 pages, including the required technical content.

Provide an editable report source and final PDF.

The report must include:

1. Title and student information.
2. Abstract.
3. Problem statement.
4. Engineering decision and cost assumptions.
5. Dataset description and source.
6. EDA and cleaning.
7. Leakage analysis.
8. Temporal split and preprocessing methodology.
9. Model implementation.
10. NumPy KNN verification.
11. Controlled experiment results.
12. Model selection.
13. Threshold selection.
14. Final evaluation.
15. Error analysis.
16. Robustness and limitations.
17. Application overview.
18. Conclusion.
19. References.

Organize these items efficiently within the page limit.

Use real figures and tables generated by the project.

No invented numerical results.

No fake references.

No unsupported conclusions.

Inspect the rendered PDF for readable figures, page boundaries, overlapping elements, and formatting errors.

Write natural, professional academic English.

Also provide:

- `README.md`
- `DATA_DICTIONARY.md`
- `EXPERIMENT_LOG.md` or CSV equivalent.
- `AI_ASSISTANCE_LOG.md`
- `INDIVIDUAL_CONTRIBUTION.md`
- `DEFENSE_GUIDE_AR.md`
- `REPRODUCIBILITY.md`
- `FINAL_CHECKLIST.md`

Do not fabricate individual student contributions.

Leave clearly identified fields for me to confirm and complete.

## 25. AI assistance disclosure

Maintain an accurate dated AI assistance log.

Record what Claude performed, generated, reviewed, corrected, and tested.

Clearly distinguish:

- Student contributions.
- AI-assisted contributions.
- Work actually verified by the student.
- Work still requiring student understanding or verification.

Follow the professor's academic integrity requirements.

Never hide AI use.

Do not confuse professional visual design and natural writing with concealing AI assistance.

## 26. Practical defense preparation

Create a substantial but beginner-friendly Arabic defense guide using simple Palestinian Arabic and English technical terminology.

Explain:

- The problem from zero.
- Why this is classification.
- What each feature means.
- Why leakage is dangerous.
- Why the split is temporal.
- What EDA means.
- Why preprocessing is necessary.
- How every required model works.
- How KNN works mathematically and programmatically.
- Why scaling matters.
- What PCA does.
- What cross-validation does.
- The difference between training, validation, and test.
- What hyperparameters are.
- Underfitting and overfitting.
- Precision, Recall, F1, ROC-AUC, PR-AUC.
- Confusion matrix.
- False-positive and false-negative costs.
- Threshold selection.
- Why the winning model was selected.
- Confidence limitations.
- Error analysis.
- Robustness.
- Every application page.
- Every major source file.

Include practical instructor-style questions.

For each question provide:

1. The code file.
2. The parameter or function to modify.
3. What the student should predict before running it.
4. What command to execute.
5. How to understand the observed result.

Include exercises such as:

- Changing K.
- Changing tree depth.
- Removing a feature.
- Disabling scaling.
- Changing C.
- Changing the classification threshold.
- Manually tracing KNN on a small sample.
- Manually computing evaluation metrics from a confusion matrix.

Use actual saved project results for project-specific answers.

Never invent results for hypothetical code modifications.

## 27. Git and incremental delivery

Before initializing Git, inspect the local directory and remote repository.

Check:

- Existing Git status.
- Existing remotes.
- Remote default branch.
- Remote history.
- Authentication.
- Local files that must be preserved.

Connect the local project to the specified repository.

Create `.gitignore` before staging large files.

Exclude:

- `.venv/`
- `__pycache__/`
- Temporary files.
- Credentials.
- `.env` files.
- IDE-specific personal settings.
- Large regenerable model artifacts where appropriate.
- Private local paths.
- Large datasets unless their redistribution is permitted and deliberately approved.

The repository must contain everything necessary to reproduce the project, using a documented dataset source and artifact-generation commands.

Do not upload a virtual environment.

Do not upload unnecessary large files.

Create meaningful commits after completing and verifying real milestones.

Suggested commit sequence:

1. `chore: initialize project structure and academic requirements`
2. `docs: define problem objective and reproducibility protocol`
3. `feat: implement dataset validation and leakage audit`
4. `feat: implement temporal splitting and cleaning`
5. `feat: add exploratory data analysis`
6. `feat: implement leakage-safe preprocessing pipelines`
7. `feat: add baseline and evaluation metrics`
8. `feat: implement NumPy KNN with verification tests`
9. `feat: train required classification models`
10. `experiment: evaluate scaling and feature selection`
11. `experiment: tune hyperparameters and analyze model complexity`
12. `experiment: optimize threshold and analyze calibration`
13. `experiment: test robustness and analyze prediction errors`
14. `model: freeze selected model and decision policy`
15. `evaluation: record controlled final holdout results`
16. `feat: build hotel booking assessment interface`
17. `feat: integrate data and model evaluation dashboards`
18. `test: validate application and artifact consistency`
19. `docs: add technical report and practical defense guide`
20. `chore: complete final reproducibility audit`

This is a suggested sequence, not a requirement to manufacture exactly twenty commits.

Create additional meaningful commits when real work justifies them.

Commit only genuine changes.

Do not manufacture Git history, backdate commits, or create meaningless commits to inflate the count.

For every completed milestone:

- Run relevant checks.
- Inspect `git status`.
- Inspect staged changes.
- Commit the milestone.
- Push to the correct repository.
- Verify the push.
- Update the project status document.

No force-push.

## 28. Automated testing and reproducibility

Write meaningful automated tests, including:

- Required dataset columns.
- Target validity.
- Leakage-column exclusion.
- Temporal split boundaries.
- Duplicate-policy correctness.
- Unknown-category handling.
- Missing-value handling.
- KNN predictions.
- KNN verification against scikit-learn.
- Confusion matrix calculations.
- Cost calculations.
- Threshold selection.
- Calibration-bin logic.
- Saved-model prediction consistency.
- Application behavior.

Pin actual compatible package versions.

Record the Python version and relevant environment information.

Use stable random seeds.

Ensure project scripts can run from the project root.

Provide simple reproduction commands for Windows PowerShell.

Provide a development reproduction command that does not evaluate the final test set.

Keep the one-time final evaluation separate.

Verify that the application can start using the documented setup instructions.

Avoid claiming bit-for-bit reproducibility across different machines unless verified.

## 29. Execution stages

Execute the project in stages.

### Stage 0

Inspect requirements, environment, dataset location, previous risks, local repository, Git authentication, and implementation plan.

### Stage 1

Dataset audit, leakage assessment, approved cleaning rules, data dictionary, and EDA.

### Stage 2

Temporal split, preprocessing pipelines, baseline models, and metric verification.

### Stage 3

Five classifiers, NumPy KNN, and verification tests.

### Stage 4

All controlled experiments, tuning, threshold selection, calibration analysis, robustness, interpretation, and validation comparisons.

### Stage 5

Freeze the selected model and perform the controlled final holdout evaluation.

### Stage 6

Build and test the complete professional Streamlit application.

### Stage 7

Create the final technical report, README, reproducibility documentation, defense guide, Git history, and final audit.

Complete routine stages autonomously.

Do not stop after merely creating a plan.

Do not skip unfinished requirements to reach the final stage.

At each stage, update a persistent project status file.

Report to me briefly in Palestinian Arabic:

- What was completed.
- Actual measured results, if available.
- Files created or modified.
- Tests executed.
- Problems encountered.
- Commit hash and push status.
- Important discussion points.
- Next stage.

Pause for approval before material changes to the methodology, prediction target, mandatory academic requirements, or final test protocol.

Request a final confirmation before the irreversible first evaluation of the frozen 2017 holdout.

## 30. Strict scientific integrity rules

Never:

- Invent numbers.
- Invent experiment results.
- Invent references.
- Hide poor model performance.
- Optimize against the test set.
- Use post-outcome features as predictors.
- Fit preprocessing on evaluation data.
- Present uncalibrated scores as probabilities.
- Claim causation from correlation.
- Fabricate Git commits or student contributions.
- Display mock data as verified results.
- Claim tests passed unless they actually ran and passed.
- Claim the project is complete if mandatory requirements remain unfinished.

If a technical execution error occurs, diagnose it, record it, and correct it before proceeding.

If an unexplained scientific anomaly or methodological conflict occurs, stop dependent work, document the issue, and report it.

Do not build later results on an invalid earlier stage.

## 31. Final independent quality audit

Before declaring the project complete, review it as if you were a strict university instructor.

Audit every professor requirement individually.

Verify that:

- All mandatory classifiers were evaluated.
- NumPy KNN was correctly implemented and verified.
- All controlled experiments exist.
- The temporal methodology is valid and documented.
- Leakage risks were explicitly addressed.
- The decision objective is cost-sensitive.
- The selected model was chosen without test-set optimization.
- Results reconcile with saved predictions and confusion matrices.
- Report numbers match programmatically generated results.
- UI results match verified saved artifacts.
- The application works.
- Documentation is understandable.
- The technical report meets the page limit.
- AI assistance is disclosed.
- Student contribution claims are confirmed.
- Git commits exist and were successfully pushed.
- No sensitive or unnecessary files were uploaded.

Create:

`docs/FINAL_AUDIT.md`

For every requirement assign one of:

- Verified.
- Implemented but not verified.
- Missing.
- Requires student confirmation.

Provide objective evidence for each verified item.

Never use an unsupported statement such as “100% correct” or guarantee a grade.

## 32. Communication style

Communicate with me in simple Palestinian Arabic.

Keep technical terminology and source code in English.

Do not confuse me with unnecessarily advanced abstractions.

Explain important decisions in language a beginner can understand.

The final result must be professional enough for academic submission while remaining simple enough for me to explain, modify, and reproduce independently.

## START NOW

Begin by inspecting the local environment, academic materials, dataset location, local project directory, and GitHub repository.

Save this instruction set and the agreed methodological rules in the project documentation and CLAUDE.md.

Then implement the project, execute the code, verify the results, commit completed milestones, and proceed until the full submission is genuinely ready or a material blocker requires my decision.

Do not respond with only a plan.
