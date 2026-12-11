# PRD: Freight Rate Prediction Challenge

**Project Type:** Machine Learning Regression  
**Role:** Machine Learning Engineer Assessment  
**Execution Environment:** Local development using Google Antigravity  
**Deadline:** 48 hours from project initiation  
**Primary Objective:** Build, validate and deliver a reliable freight-rate prediction system.

---

# 1. Project Overview

## 1.1 Objective

Develop an end-to-end machine learning solution that predicts freight rates for individual loads using the supplied historical labeled dataset.

The solution must demonstrate sound machine learning engineering practices, including:

- Exploratory Data Analysis (EDA)
- Data cleaning and preprocessing
- Feature engineering
- Appropriate training and validation strategy
- Model experimentation and selection
- Regression performance evaluation
- Final prediction generation
- Reproducibility and documentation

The final solution must generate predictions for all 12,000 records in `data/validation.csv` and produce the December prediction chart using the provided scoring script.

## 1.2 Business Context

Freight rate prediction is a regression problem in which the system estimates the expected rate associated with a freight load based on its available characteristics.

The model should learn meaningful relationships between load attributes and historical freight rates while generalizing to unseen loads.

The exact feature definitions, target variable, units, business constraints and evaluation metric must be established by inspecting the supplied project files.

Do not assume column meanings or business rules without verifying them.

## 1.3 Success Criteria

The project is considered complete when:

1. A defensible validation strategy has been implemented.
2. Multiple appropriate modeling approaches have been evaluated.
3. The final model demonstrates reliable out-of-sample performance.
4. Predictions have been generated for every validation load.
5. December predictions have been generated successfully.
6. The provided scorer executes without errors.
7. All required submission files are available.
8. The GitHub repository contains reproducible implementation instructions.
9. The report contains the validation methodology and December prediction chart.
10. The Loom walkthrough is prepared and recorded.

---

# 2. Existing Project Environment

The project already contains the assessment files.

Antigravity MUST inspect the existing directory before modifying anything.

Expected project resources:

```text
project/
│
├── README.md
├── requirements.txt
├── score.py
├── Freight_Rate_ML_Assessment.pdf
│
├── data/
│   ├── train_test.csv
│   ├── validation.csv
│   ├── validation_predictions_template.csv
│   └── december_chart_inputs.csv
│
└── PRD.md
```

The structure above represents the expected resources. Verify actual filenames and paths before implementation.

## 2.1 Existing Dependencies

The supplied requirements file currently contains:

```text
matplotlib>=3.8,<4
numpy>=1.26,<3
pandas>=2.0,<3
```

These dependencies must be preserved.

Additional machine learning libraries may be installed when justified.

Potential candidates:

- scikit-learn
- CatBoost
- XGBoost
- LightGBM

Do not assume these libraries are mandatory or prohibited.

Inspect the assessment instructions and scoring requirements before selecting additional dependencies.

Maintain a clear distinction between the dependencies required by the provided scorer and those required by the modeling pipeline.

---

# 3. Autonomous Execution Instructions

Antigravity will operate as an autonomous ML engineering agent.

It is expected to make reasonable technical decisions independently, execute experiments, inspect results and improve the solution iteratively.

## 3.1 Operating Principles

1. Inspect before implementing.
2. Understand the data before selecting models.
3. Validate before optimizing.
4. Prefer evidence over assumptions.
5. Prioritize predictive performance and reproducibility.
6. Avoid unnecessary infrastructure and software complexity.
7. Maintain clean, modular Python code.
8. Document important decisions.
9. Verify outputs before declaring completion.

## 3.2 Autonomy

Antigravity is authorized to:

- Read all project files.
- Inspect datasets and their schemas.
- Execute Python scripts.
- Install appropriate dependencies.
- Create and modify project source files.
- Conduct EDA.
- Train and compare multiple models.
- Tune model hyperparameters.
- Run validation experiments.
- Generate predictions.
- Create charts and reports.
- Debug implementation issues.
- Improve the solution based on measured results.

Do not interrupt the workflow for routine implementation decisions.

Ask for human input only when an essential ambiguity cannot be resolved from the supplied files or when an action could compromise the assessment.

## 3.3 Time Management

The assessment has a strict two-day deadline.

Suggested allocation:

| Phase | Time |
|---|---:|
| Project inspection and EDA | 3 hours |
| Data preprocessing and feature engineering | 3 hours |
| Model experimentation | 5 hours |
| Validation and optimization | 3 hours |
| Final predictions and scorer | 1 hour |
| Documentation and report | 2 hours |
| Loom preparation | 1 hour |
| Remaining time | Buffer |

These are planning estimates, not rigid limits.

Prioritize a working, validated submission over excessive experimentation.

---

# 4. Phase 1: Project Inspection and Data Audit

Before writing the modeling pipeline, inspect:

- README.md
- Assessment PDF
- score.py
- requirements.txt
- All CSV files in data/

Understand the scoring script thoroughly.

Identify:

- Required prediction file paths.
- Expected column names.
- Expected row counts.
- Target variable.
- Prediction format.
- Evaluation metrics, if applicable.
- Any constraints imposed by the scorer.
- How the December chart is generated.

Do not modify the supplied scoring script unless absolutely necessary and explicitly justified.

## 4.1 Dataset Inspection

Analyze `train_test.csv`, `validation.csv`, and `december_chart_inputs.csv`.

Determine:

- Number of rows and columns.
- Column data types.
- Missing-value distribution.
- Duplicate records.
- Unique categorical values.
- Numerical feature distributions.
- Target distribution.
- Outliers and unusual values.
- Potentially irrelevant identifiers.
- High-cardinality categorical features.
- Relationships between features and the target.

Identify whether the development dataset contains temporal, geographical, carrier-related or other meaningful patterns.

These are investigation areas, not assumptions about available columns.

## 4.2 Data Quality

Investigate potential issues such as:

- Missing numerical values.
- Missing categorical values.
- Incorrect data types.
- Inconsistent categorical labels.
- Invalid numerical values.
- Duplicate loads.
- Extreme target values.
- Inconsistent units.
- Unusual feature distributions.
- Potential target leakage.

Document every significant data-quality issue and how it was addressed.

Avoid blindly removing outliers or rows with missing values.

Any data-cleaning decision must be justified.

## 4.3 Data Leakage Audit

Pay particular attention to:

- Features derived from the target.
- Information unavailable at prediction time.
- Post-event or post-booking information.
- Duplicate or near-duplicate loads across splits.
- Identifiers that encode target information.
- Statistical preprocessing performed using validation data.

All learned preprocessing operations must be fitted exclusively on the training portion of each validation split.

---

# 5. Phase 2: Exploratory Data Analysis

Perform EDA to understand the freight-rate prediction problem.

Investigate:

1. Target variable distribution.
2. Numerical feature distributions.
3. Categorical feature frequencies.
4. Missing-value patterns.
5. Feature correlations.
6. Relationships between individual features and freight rates.
7. Potential nonlinear relationships.
8. Outlier behavior.
9. Temporal patterns, if relevant.
10. Distribution differences between development and prediction datasets.

Generate useful visualizations.

Prioritize visualizations that lead to meaningful modeling decisions rather than producing charts merely for presentation.

Save important EDA findings and charts in the project.

Create a concise summary of the most important findings for the final report and Loom walkthrough.

---

# 6. Phase 3: Training and Validation Strategy

This is one of the most important parts of the assessment.

The development dataset is `data/train_test.csv`.

The final prediction dataset is `data/validation.csv`.

Antigravity must determine the most appropriate validation strategy after inspecting the data.

## 6.1 Split Selection

Investigate whether the data requires:

- Random train-validation splitting.
- Stratified splitting using appropriate target bins, if justified.
- Temporal splitting.
- Group-based splitting.
- Grouped temporal validation.

Do not automatically choose a random split.

The decision must reflect the likely data-generation process and the intended prediction scenario.

If loads contain meaningful temporal dependencies, investigate temporal validation.

If repeated entities or related load records can create leakage, investigate group-based validation.

If the data supports it, use a robust validation design rather than relying on one arbitrary split.

## 6.2 Validation Requirements

- Use a fixed random seed wherever applicable.
- Preserve a clear separation between training and validation data.
- Never use final validation labels, which are not provided, for model selection.
- Keep preprocessing inside the modeling pipeline.
- Evaluate the final candidate using the same validation methodology used during experimentation.
- Record all split decisions.

## 6.3 Evaluation Metrics

Inspect `score.py` and the assessment PDF to identify the official evaluation metric.

Use the official metric as the primary model-selection criterion.

Additionally, where useful, evaluate:

- MAE
- RMSE
- R²
- Median Absolute Error

Do not optimize a metric that conflicts with the official scoring objective.

Explain the practical meaning of the selected metric.

---

# 7. Phase 4: Feature Engineering

Investigate the available columns and develop features based on their actual meanings.

Potential feature-engineering directions include:

- Distance-related transformations.
- Origin and destination combinations.
- Geographic relationships.
- Temporal features.
- Carrier or equipment-related features.
- Load characteristics.
- Interaction features.
- Frequency-based categorical features.
- Log transformations for highly skewed numerical variables.

Only implement features supported by available data.

Avoid creating arbitrary features without a reasonable hypothesis.

Feature engineering must be reproducible and applied consistently to development, validation and December datasets.

Any encoding or statistical transformations must avoid information leakage.

---

# 8. Phase 5: Model Experimentation

The objective is to identify the strongest practical regression model for the dataset.

Do not commit to a specific algorithm before inspecting the data.

## 8.1 Baseline

Build a simple baseline model first.

Possible choices:

- Mean or median prediction.
- Linear Regression.
- Ridge Regression.
- Random Forest Regressor.

Select an appropriate baseline based on the dataset.

The baseline establishes a reference point for evaluating improvements.

## 8.2 Candidate Models

Investigate suitable algorithms, including:

**Tree-based models:**
- Random Forest
- Extra Trees
- Gradient Boosting

**Gradient boosting libraries:**
- CatBoost
- XGBoost
- LightGBM

**Linear models:**
- Ridge
- ElasticNet

Not every algorithm needs to be implemented.

Prioritize models that are appropriate for the dataset's numerical and categorical structure.

CatBoost should be considered if the dataset contains substantial categorical information.

## 8.3 Model Comparison

Maintain an experiment log containing:

- Model name.
- Important hyperparameters.
- Validation strategy.
- Validation metric.
- Training time.
- Relevant observations.

Compare all candidates using consistent validation conditions.

Select the final model based on measured generalization performance, not algorithm popularity.

## 8.4 Hyperparameter Optimization

Perform targeted hyperparameter optimization on the strongest candidates.

Prefer:

- Randomized search.
- Optuna, if justified.
- Small, controlled parameter searches.
- Early stopping where supported.

Avoid spending excessive time tuning weak models.

Do not overfit the validation set through repeated uncontrolled experimentation.

---

# 9. Phase 6: Final Model Selection

Choose the final model based on:

1. Validation performance.
2. Generalization behavior.
3. Stability across validation splits, where applicable.
4. Prediction behavior on unseen datasets.
5. Computational efficiency.
6. Implementation complexity.

Consider an ensemble only if experiments demonstrate a meaningful and reproducible improvement.

Do not use an ensemble simply to make the solution appear more sophisticated.

Once the final approach is selected:

- Retrain the chosen model using the appropriate complete labeled development data.
- Preserve the final preprocessing pipeline.
- Save the trained model and associated configuration if useful.
- Record the final model configuration.
- Ensure predictions can be reproduced.

---

# 10. Phase 7: Final Prediction Generation

## 10.1 Validation Predictions

Input:

`data/validation.csv`

Template:

`data/validation_predictions_template.csv`

Output:

`validation_predictions.csv`

Requirements:

- Generate a prediction for every validation row.
- Preserve the template's exact `load_id` values.
- Match predictions using `load_id`, not assumptions about row ordering.
- Do not modify or lose identifiers.
- Ensure there are exactly 12,000 output rows.
- Ensure the output has exactly two columns:

```csv
load_id,predicted_rate
```

- No missing or infinite predictions.
- No additional index column.
- Preserve the expected data types.

Validate the completed CSV before submission.

## 10.2 December Predictions

Input:

`data/december_chart_inputs.csv`

Generate predictions for every row.

Populate the existing `predicted_rate` column.

Preserve all other columns and their required structure.

Follow the scoring script's exact expectations.

If the December input must be modified, preserve an untouched backup of the original file.

The final December prediction dataset must be compatible with the provided scorer.

## 10.3 Scoring

Install the required dependencies and execute:

```bash
python -m pip install -r requirements.txt

python score.py \
  --predictions validation_predictions.csv \
  --december-predictions data/december_chart_inputs.csv
```

The expected chart output is:

```text
scorer_results/candidate_december.png
```

Verify that the scorer executes successfully and that the chart exists.

Do not fabricate, manually recreate or substitute a chart for the one generated by the official scoring script.

---

# 11. Phase 8: Code Architecture

Build a clean, modular Python project.

Suggested structure:

```text
freight-rate-prediction/
│
├── README.md
├── PRD.md
├── requirements.txt
├── score.py
├── .gitignore
│
├── data/
│   ├── train_test.csv
│   ├── validation.csv
│   ├── validation_predictions_template.csv
│   └── december_chart_inputs.csv
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── utils.py
│
├── notebooks/
│   └── exploratory_analysis.ipynb
│
├── models/
│
├── reports/
│   ├── figures/
│   └── freight_rate_assessment_report.pdf
│
├── experiments/
│   └── experiment_log.csv
│
├── scorer_results/
│   └── candidate_december.png
│
└── validation_predictions.csv
```

This is a suggested structure.

Modify it where necessary to suit the actual project.

Keep the architecture simple. Do not create unnecessary abstractions.

## 11.1 Implementation Standards

- Use modular Python code.
- Follow PEP 8 conventions.
- Use meaningful variable and function names.
- Add type hints where appropriate.
- Handle exceptions explicitly.
- Avoid duplicated preprocessing logic.
- Keep configuration separate from implementation.
- Set reproducible random seeds.
- Include useful logging.
- Avoid hardcoded machine-specific paths.
- Ensure the pipeline runs from the project root.

Use notebooks for exploration, but keep the final production prediction pipeline executable through Python scripts.

---

# 12. Phase 9: Reproducibility and Execution

The project must be reproducible on another machine with the required files and dependencies.

Provide simple commands in README.md.

The expected workflow should resemble:

```bash
# Install dependencies
python -m pip install -r requirements.txt

# Run exploration if needed
python -m src.evaluate

# Train the model
python -m src.train

# Generate predictions
python -m src.predict

# Run the official scorer
python score.py \
  --predictions validation_predictions.csv \
  --december-predictions data/december_chart_inputs.csv
```

Adjust these commands to match the actual implementation.

A single command to reproduce the complete pipeline is desirable if practical.

Do not make the execution process unnecessarily complicated.

---

# 13. Phase 10: Final Report

Generate a professional PDF or DOCX report.

Suggested filename:

`reports/freight_rate_assessment_report.pdf`

The report must contain:

## 13.1 Problem Overview

- Description of the freight-rate prediction task.
- Objective and expected outputs.

## 13.2 Data Exploration

- Dataset dimensions.
- Important feature observations.
- Target distribution.
- Data-quality issues.
- Missing values and outliers.
- Relevant visualizations.

## 13.3 Data Cleaning and Feature Engineering

- Cleaning decisions.
- Missing-value treatment.
- Categorical encoding.
- Feature transformations.
- Important engineered features.

## 13.4 Validation Strategy

Explain:

- Why the selected split strategy was appropriate.
- How the development data was divided.
- Whether temporal or group-based patterns were considered.
- How data leakage was prevented.
- Which evaluation metrics were used.

## 13.5 Model Selection

- Models evaluated.
- Comparison of validation results.
- Final model selection.
- Reasons behind the decision.
- Important hyperparameters.

## 13.6 December Prediction Chart

Include the exact chart generated by:

`score.py`

Expected file:

`scorer_results/candidate_december.png`

The chart must be embedded in the report.

## 13.7 Conclusion

Summarize:

- Final approach.
- Validation performance.
- Important findings.
- Limitations and possible future improvements.

All reported numbers must come from actual experiment outputs.

Never invent results, metrics or findings.

---

# 14. Phase 11: Loom Walkthrough

Prepare a 2-3 minute Loom walkthrough with the camera enabled.

The presentation must cover:

1. Key findings from EDA.
2. Data-quality issues and their treatment.
3. Reasoning behind the chosen model.
4. Training and validation strategy.
5. How the data was split.
6. Important parts of the implementation.

Suggested timing:

| Duration | Content |
|---|---|
| 0:00-0:20 | Introduce the problem |
| 0:20-0:50 | EDA and data-quality findings |
| 0:50-1:25 | Feature engineering and model selection |
| 1:25-2:00 | Validation methodology and results |
| 2:00-2:40 | Code walkthrough and final deliverables |

Prepare a concise speaking script based on actual findings.

Do not claim that the model achieved results that have not been verified.

---

# 15. Phase 12: GitHub Submission

The final repository must contain:

- Source code.
- Dependency files.
- README.md.
- PRD.md.
- Experiment documentation.
- Reproducible execution instructions.
- Final prediction CSV, if permitted by repository size and assessment rules.
- Assessment report.
- Required supporting charts.

Before publishing:

- Inspect `.gitignore`.
- Check for API keys and secrets.
- Check for unintended personal information.
- Check repository contents.
- Verify that the repository is publicly accessible or otherwise accessible to the evaluator.

Do not commit unnecessary intermediate