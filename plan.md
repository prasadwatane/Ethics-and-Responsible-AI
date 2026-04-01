# Ethical Credit Scoring System - 10 Day Plan

## Day 1: Project Setup & Data Loading
Create project structure with folders: data/, notebooks/, src/, app/.
Set up requirements.txt with: pandas, numpy, scikit-learn, flask, matplotlib,
seaborn, fairlearn, jupyter. Load the German Credit dataset and save raw data.
Write a data_loader.py script. Commit all setup files.

## Day 2: Exploratory Data Analysis (EDA)
In notebooks/eda.ipynb, analyze the dataset: class distribution, feature types,
missing values, and basic stats. Create 4-5 visualizations (histograms,
correlation heatmap, credit risk by age/gender). Document findings in markdown cells.

## Day 3: Data Preprocessing
Build src/preprocessor.py: encode categorical variables, scale numerical features,
handle class imbalance using SMOTE. Split data into train/test sets (80/20).
Save processed data to data/processed/.

## Day 4: Model Building
Build src/model.py with three classifiers: Logistic Regression, Random Forest,
and Gradient Boosting. Train all three models and save them using joblib.
Log accuracy, precision, recall, F1 score for each model in results/metrics.json.

## Day 5: Fairness & Bias Analysis
Build src/fairness.py using the fairlearn library. Analyze model fairness across
gender and age groups. Calculate demographic parity, equalized odds, and
disparate impact metrics. Document findings and flag any biased outcomes.

## Day 6: Responsible AI Report
Create notebooks/responsible_ai_report.ipynb. Document: bias findings, fairness
metrics, model explainability using SHAP values, and ethical considerations.
Add recommendations for reducing bias. This notebook will form the presentation.

## Day 7: Flask Web App - Backend
Build app/app.py with Flask. Create endpoints: GET / (home), POST /predict
(takes applicant details, returns credit score + risk label + fairness flag).
Load the best model and preprocessor. Test all endpoints with sample inputs.

## Day 8: Flask Web App - Frontend
Build app/templates/index.html with a clean form for applicant details
(age, job, housing, credit amount, duration, etc.). Show prediction result,
risk level (Low/Medium/High), and an ethical warning if the model flags bias risk.
Style with basic CSS in app/static/style.css.

## Day 9: Jupyter Notebook Presentation
Polish notebooks/presentation.ipynb as the final documented presentation.
Include: project overview, EDA highlights, model comparison, fairness analysis,
demo screenshots, conclusions, and ethical recommendations. Add clear markdown
headers and explanations between all code cells.

## Day 10: Final Cleanup & README
Write a comprehensive README.md: project description, setup instructions,
how to run the app, how to view the notebook, dataset source, ethical considerations,
and team members. Clean up all code, add comments, run all notebooks top-to-bottom
to verify they work. Final commit with tag v1.0.
