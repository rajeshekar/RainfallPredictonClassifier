# Rainfall Prediction Classifier

This repo contains  Jupyter notebook that walks through the end-to-end workflow for predicting whether it will rain in Australia on the following day. The notebook follows the final project from IBM's Machine Learning Specialist track and focuses on data preparation, feature engineering, model building, and evaluation of classification pipelines.

## Dataset
- Source: Australian Bureau of Meteorology observations distributed on Kaggle (`weatherAUS.csv`).
- The notebook downloads a pre-hosted copy from IBM Cloud Object Storage, so an internet connection is required the first time you run it.
- Raw data spans 2008–2017 and includes temperature, humidity, pressure, wind, sunlight, and target labels (`RainToday`, `RainTomorrow`).
- The dataset itself is not stored in this repository; update the `url` variable inside the notebook if you want to point to a local CSV file.

## Repository layout
- `FinalProject_AUSWeather.ipynb` – main notebook with data munging, feature engineering, model training, and evaluation.

## Notebook highlights
1. **Data preparation** – reads the weather dataset, drops rows with missing values for a cleaner baseline experiment, renames `RainTomorrow` to `RainToday` (and the old `RainToday` to `RainYesterday`) so the target column is semantically correct, and expands the `Date` column into a categorical `Season` feature before dropping the raw timestamp.
2. **Quick data inspection** – prints schema info and class counts to confirm field types, class imbalance, and to sanity check preprocessing decisions.
3. **Feature engineering & splitting** – separates the target label (`RainToday`) from predictors, creates train/test partitions with stratification, and automatically infers numeric vs. categorical columns to keep preprocessing flexible.
4. **Modeling pipeline** – builds a `scikit-learn` `Pipeline` that standardizes numeric features, one-hot encodes categorical features, and feeds the transformed matrix into a learner. Hyperparameters are tuned through `GridSearchCV` with 5-fold cross-validation.
5. **Classifiers compared** – evaluates both a `RandomForestClassifier` (baseline) and a `LogisticRegression` model by swapping the final pipeline step, reusing the same preprocessing, and plotting confusion matrices.
6. **Interpretability** – extracts feature importances from the tuned random forest to visualize which engineered signals drive the predictions most.

## Software requirements
- Python 3.9 or newer
- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `jupyter` (Notebook or Lab)

Create a fresh environment if you do not already have compatible versions installed:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

## Running the notebook
1. Activate your environment (`source .venv/bin/activate`).
2. Launch Jupyter: `jupyter lab` or `jupyter notebook`.
3. Open `FinalProject_AUSWeather.ipynb`.
4. Run the cells in order. The first execution downloads the dataset; subsequent runs reuse the cached CSV if you modify the `url` to point to local storage.
5. Use the provided plots, reports, and markdown prompts to record your observations or extend the analysis.

## Model results (current notebook output)
- Tuned random forest (`n_estimators=100`, `max_depth=20`, `min_samples_split=2`) reached **0.85 cross-validation accuracy** and **0.84 hold-out accuracy**, with recall of 0.51 for the rainy class (`Yes`).
- Logistic regression (liblinear solver) maintained **0.83 hold-out accuracy**; it is simpler but slightly less accurate and produces similar recall (≈0.51) for rainy days.
- Confusion matrix heatmaps and scikit-learn classification reports are rendered in the notebook for both models so you can inspect precision/recall trade-offs and class imbalance behavior.

## Extending the project
- Experiment with less aggressive missing-value strategies (e.g., imputation) to avoid discarding rows.
- Expand the hyperparameter grids or try additional models (gradient boosting, calibrated probabilities) using the same pipeline structure.
- Engineer new seasonal or geographic aggregates (rolling means, location clustering) to give the models more temporal and spatial context.
