# Diabetes risk analysis

**Question:** How do age, height, weight, BMI, and physical activity relate to self-reported diabetes status (no diabetes, prediabetes, or diabetes), and what type of diabetes do people with diabetes report?

**Live app:** _link to be added after deployment_. To run the app on your own machine, see [Run it locally](#run-it-locally). A backup recording of the working page is in [demo/backup-demo.webm](demo/backup-demo.webm).

The page scores each answer with the saved random forest in `models/random_forest.joblib`. It does not retrain when someone presses Estimate.

The app does not diagnose diabetes. Every answer comes from a phone survey, and no blood test checks it.

## Data

| Item | Detail |
| --- | --- |
| Source | U.S. Centers for Disease Control and Prevention (CDC), Behavioral Risk Factor Surveillance System (BRFSS), combined landline and cell phone public-use file |
| Link | https://www.cdc.gov/brfss/annual_data/annual_2024.html |
| Time period | Interviews collected in 2024. Some states finished in early 2025. CDC released the file in August 2025. |
| Coverage | 49 states, the District of Columbia, Guam, Puerto Rico, and the U.S. Virgin Islands |
| Full file | 457,670 interviews, 345 columns |
| Our sample | 40,000 interviews, split once into train (24,001), validation (8,000), and test (7,999) |

The target is `DIABETE4`: no diabetes, prediabetes, or diabetes. Pregnancy-only diabetes, "don't know", and refusals are left out. The sample only uses people who were asked the sugary-soda question, because soda is one of the model inputs. The model inputs are age, BMI, sugary drinks per day, exercise, cigarette smoking, e-cigarettes, smokeless tobacco, heavy drinking, and sex. [reports/contract.md](reports/contract.md) has the full definitions.

The data are a U.S. government work in the public domain. Cite CDC when you share the results.

## Results

Three things the data show (weighted with the BRFSS survey weight):

1. People who report diabetes are older and heavier. Their mean age is 60.5 years, against 47.1 for people without diabetes. Their mean BMI is 31.8, against 27.9. About half of them (52.5%) have a BMI of 30 or more, against 29.8%. See [reports/relationships.md](reports/relationships.md).
2. They exercise less: 68.2% of people with diabetes exercised outside work in the past 30 days, against 81.4% of people without diabetes. Part of this gap is age.
3. Most people asked about their diabetes type said type 2. Of the 496 people with diabetes who were asked, 84.0% said type 2, 7.0% said type 1, and 8.9% did not know. See [reports/diabetes_type.md](reports/diabetes_type.md).

The final model is a random forest. The team picked it by macro F1 on the validation split, which gives each of the three classes the same weight. Accuracy would be misleading here, because 83.5% of the sample has no diabetes. A model that always says "no diabetes" gets 83.5% accuracy and still finds no one.

| Model | Macro F1 | ROC AUC | Recall: no diabetes | Recall: prediabetes | Recall: diabetes |
| --- | --- | --- | --- | --- | --- |
| Majority class (baseline) | 0.303 | 0.500 | 1.000 | 0.000 | 0.000 |
| Logistic regression | 0.398 | 0.724 | 0.614 | 0.258 | 0.605 |
| **Random forest (chosen)** | **0.400** | 0.700 | 0.635 | 0.121 | 0.674 |

The random forest beats the baseline by about 0.10 macro F1. It finds about 7 in 10 people with diabetes. Prediabetes is the hardest class: the forest finds only about 1 in 8, and logistic regression does better there. BMI and age carry the most weight in the forest, followed by sugary drinks. The test split has not been scored yet. Full numbers: [reports/model_comparison.md](reports/model_comparison.md).

## Run it locally

You need Python 3.12 and git. From a terminal:

```bash
git clone https://github.com/owAziz/DiabetesRiskAnalysis.git
cd DiabetesRiskAnalysis
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Open the app in the browser. The chosen model is already in the repo.
streamlit run app.py
```

Run the tests with `python -m pytest`. That includes a check that the page's scores match `models/random_forest.joblib` on validation rows.

To rebuild all three models, the validation predictions, and the comparison report:

```bash
PYTHONPATH=src python -m diabetes_risk.train
```

The 40,000-row tables in `data/processed/` are already in git, so the steps above do not need the raw CDC file. To rebuild everything from the raw file, put `LLCP2024.XPT` (about 1 GB) in `data/raw/` and run:

```bash
python src/diabetes_risk/load.py                 # thin table: data/processed/brfss2024_thin.parquet
python src/diabetes_risk/describe.py             # cleaned table: data/processed/clean.csv
PYTHONPATH=src python -m diabetes_risk.features  # numeric table: data/processed/features.csv
```

## Notebooks

Run them in this order. Train the models first, because the last two notebooks load them.

| Notebook | What it covers |
| --- | --- |
| [01_cleaning](notebooks/01_cleaning.ipynb) | Data quality and cleaning decisions ([reports/data_quality.md](reports/data_quality.md)) |
| [02_eda](notebooks/02_eda.ipynb) | Week 3 exploratory plots: target skew, distributions, and the age cap |
| [02_relationships](notebooks/02_relationships.ipynb) | Age, BMI, height, weight, and exercise by diabetes status |
| [03_features](notebooks/03_features.ipynb) | Week 4 numeric feature table, written to `data/processed/features.csv` |
| [04_modeling](notebooks/04_modeling.ipynb) | Week 5 cross-validation, feature importance, and the model comparison |
| [05_error_analysis](notebooks/05_error_analysis.ipynb) | Where the random forest is wrong, by age, BMI, and exercise |

## Layout

Shared code lives in `src/diabetes_risk/`. Notebooks are for exploration and call that code. The analysis rules are in [reports/contract.md](reports/contract.md), and the task plan is in [tasks/plan.md](tasks/plan.md).

| Place | What goes here |
| --- | --- |
| `app.py` | The Streamlit app |
| `src/diabetes_risk/` | Loading, cleaning, the split, features, training, and evaluation |
| `notebooks/` | The notebooks listed above |
| `data/raw/` | The CDC file, unchanged. Git ignores this folder because the file is about 1 GB. |
| `data/processed/` | The 40,000-row tables and the frozen split. These files are in git. |
| `models/` | Trained models. Git keeps `random_forest.joblib` for the app and ignores the rest. |
| `reports/` | The contract, result tables, and figures |
| `tests/` | Tests for the shared code |

## Team

| Name | GitHub | Plan tasks |
| --- | --- | --- |
| Abdulaziz Alabdulkareem | [owAziz](https://github.com/owAziz) | 1-2: project layout and analysis contract |
| Latifa Aljbali | [laajbali](https://github.com/laajbali) | 3-4: data download, sample, and data dictionary |
| Nasser Abanmy | [nasabanmi](https://github.com/nasabanmi) | 5-6: cleaning and the frozen split |
| Abdulmalk Alnajem | [AbdulmalkNaj](https://github.com/AbdulmalkNaj) | 7-8: data quality and relationship charts |
| Bandar Alshahrani | [bandar345](https://github.com/bandar345) | 9: diabetes type; the Streamlit app |
| Latifah Alsulihem | [ISLatifahAlsulihem](https://github.com/ISLatifahAlsulihem) | 10-11: model training and model choice |

Built for the Data Science track, Tuwaiq Club, King Saud University.
