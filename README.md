# Investor Risk Profile Classification

An end-to-end machine-learning project that classifies investors into four MiFID II-aligned risk profiles from their transaction behaviour — benchmarking five algorithms with cross-validation, tuning the winner, and shipping the trained pipeline as a Dockerised Streamlit decision-support tool.

## What it does

- **4-class classification** of investor risk profiles: `Conservative`, `Income`, `Balanced`, `Aggressive`.
- **Dataset pipeline**: starts from a 21,629-row / 17-column transactional dataset. After deduplication, feature selection and cardinality cleaning, the model trains on 20,374 clients × **10 features** (4 categorical, 6 numerical).
- **Exploratory analysis grounded in statistics**: IQR outlier detection, skewness/kurtosis diagnostics, correlation heatmaps, **ANOVA F-tests** (numerical features vs. target) and **Chi-Square tests** (categorical features vs. target) to justify every feature-engineering decision.
- **Feature engineering**: dropped the redundant `customerID` identifier and 5 mathematically-derived redundant features (`total_transactions`, `sell_count`, etc., identified via 0.94–0.99 correlations), merged a `Predicted_` prefix in `investmentCapacity` to fix high cardinality (9 → 4 categories), applied a **stratified 80/20 train-test split** and **IQR capping (winsorization)** via a custom, leakage-safe sklearn transformer (`IQRCapper`).
- **Model selection**: benchmarked 5 algorithms (KNN, SVM, Decision Tree, Random Forest, XGBoost) in full preprocessing pipelines with 5-fold stratified cross-validation, scoring **accuracy and F1-macro**. Tuned the strongest candidate with `GridSearchCV` (SVM) and `RandomizedSearchCV` (XGBoost, 40 iterations).
- **Honest, real results**: the tuned XGBoost model reaches **47.80% accuracy / 38.08% F1-macro / 45.31% F1-weighted** on a held-out test set of 4,075 clients (a 25% random-guess baseline for 4 balanced classes). The walkthrough explains *why* these numbers are modest — self-reported behaviour is a noisy proxy for risk tolerance.
- **Error analysis framed for the domain**: nearly all misclassifications fall between *adjacent* risk classes; the dangerous failure mode for a MiFID II suitability context — `Conservative` predicted as `Aggressive` — occurs **0 times**, and the reverse 5 times (1.08%). Top predictive features (`investmentCapacity`, `dominant_channel`) match MiFID II's emphasis on financial capacity.
- **Shipped, not just a notebook**: the trained pipeline (+ label encoder + feature-column list) is serialized to `models/model_xgb_tuned.pkl` and served by a two-page Streamlit app with a prediction form, per-class probabilities, a **confidence-threshold manual-review flag**, and a runtime column-validation check to prevent silent prediction errors.

## Tech stack

- **Language & data**: Python, Pandas, NumPy
- **ML & statistics**: scikit-learn, XGBoost, SciPy (`scipy.stats` for ANOVA / Chi-Square)
- **Visualization**: Matplotlib, Seaborn, Plotly
- **App & deployment**: Streamlit, Pillow, Docker

## How to run

### Run the app locally

```bash
git clone https://github.com/akbarabie/risk_profile_prediction.git
cd risk_profile_prediction

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
streamlit run src/streamlit_app.py
```

The app opens at `http://localhost:8501`.

### Run with Docker

```bash
docker build -t risk-profile-app .
docker run -p 8501:8501 risk-profile-app
```

### Reproduce the notebook

```bash
pip install -r requirements.txt
pip install scipy jupyter           # scipy is used in the notebook but not listed in requirements.txt
jupyter notebook notebooks/notebook.ipynb
```

## Project structure

```
risk_profile_prediction/
├── data/
│   └── profile_investor.csv            # 21,629-row source dataset (17 columns)
├── docs/
│   ├── profile_resiko.png              # app preview
│   ├── eda_target_distribution.png
│   ├── eda_correlation_heatmap.png
│   ├── eda_boxplot_outliers.png
│   └── results_confusion_matrix.png
├── models/
│   └── model_xgb_tuned.pkl             # serialized pipeline + label encoder + feature list
├── notebooks/
│   └── notebook.ipynb                  # full EDA → feature engineering → modeling → evaluation
├── src/
│   ├── streamlit_app.py                # app entry point / page router
│   ├── eda.py                          # interactive EDA page
│   ├── prediction.py                   # prediction form + inference page
│   └── custom_transformers.py          # IQRCapper custom transformer (pickle-safe import)
├── Dockerfile
├── requirements.txt
├── LICENSE
└── README.md
```

## Screenshots

<!-- TODO(owner): insert app, EDA and confusion-matrix screenshots here -->

---

**Author:** Muhammad Akbar Suharbi — [GitHub](https://github.com/akbarabie) · [LinkedIn](https://www.linkedin.com/in/muhammad-akbar-suharbi-6955ba189/)