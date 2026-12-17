<div align="center">

# 🥬 Smart Food Waste Predictor

### Make smarter food-storage decisions. Use food before it goes to waste.

A machine-learning-powered Streamlit application that estimates food spoilage risk and remaining shelf life using food type, purchase date, and storage location.

</div>

---

## ✨ Overview

Food is often wasted because people forget what they have stored, when they purchased it, or how long it typically remains suitable for storage. **Smart Food Waste Predictor** is designed to help users make more informed decisions about the food in their fridge, freezer, and pantry.

The application lets users select a food item, enter its purchase date, and choose its storage location. It then estimates a risk category and the number of days remaining based on shelf-life information and trained machine-learning models.

> **Important:** The model's training labels are simulated from published shelf-life guidance with  variation. The reported test metrics measure performance against those  labels; they are not  100% proof of  spoilage detection or food safety.

## 🎯 Main features

- **Food lookup:** Search foods available in the FoodKeeper lookup data.
- **Storage selection:** Choose fridge, freezer, or pantry where supported by the source data.
- **Spoilage-risk estimate:** Classifies an item as Low, Medium, or High risk.
- **Remaining shelf-life estimate:** Predicts estimated days remaining.
- **Kitchen list:** Add multiple items and sort them by which should be used first.
- **Model comparison:** View Decision Tree and KNN risk predictions.
- **CSV export:** Download the kitchen's use-soon list.
- **Interactive interface:** Built with Streamlit.

## 🧠 Machine-learning approach

The project combines shelf-life guidance from USDA FoodKeeper with product information from Open Food Facts.

### 1. Data sources

| Source | How it is used |
|---|---|
| [USDA FoodKeeper](https://www.fsis.usda.gov/food-safety/safe-food-handling-and-preparation/food-safety-basics/foodkeeper-app) | Food categories and typical storage shelf-life guidance |
| [Open Food Facts](https://world.openfoodfacts.org/data) | Packaged-food product names, brands, categories, Nutri-Score and NOVA information |

The notebook uses a FoodKeeper Excel workbook and an Open Food Facts tab-separated product export (`.csv.gz`). Obtain the source files from their respective official sources and place them in the `dataset/` directory using the filenames expected by the notebook (see [Dataset setup](#-dataset-setup)).

### 2. Data preparation and matching

The notebook performs the following preparation steps:

1. Converts FoodKeeper storage durations (hours, days, weeks, months and years) into days.
2. Creates normalized shelf-life columns for pantry, refrigerator and freezer storage.
3. Reads the Open Food Facts export in chunks to handle a large source file.
4. Filters records with missing essential product fields, invalid barcodes, unsuitable names/categories, non-English text, and low completeness.
5. Removes duplicate product barcodes and normalizes selected product fields.
6. Uses **TF-IDF** text features and a weighted similarity score (70% product-name similarity and 30% category similarity) to match Open Food Facts products to FoodKeeper foods.
7. Applies a minimum matching-score threshold, removes duplicates, limits over-represented matches, and samples products across FoodKeeper categories.

The notebook sets a target sample size of 55,000 products for the matching/sample stage. The actual final number should be confirmed from the notebook run and generated data.

### 3. Training-label generation

The notebook creates synthetic training examples by:

- Selecting a storage location for which a FoodKeeper shelf-life value is available.
- Adding random variation to the typical shelf-life value.
- Generating elapsed storage days.
- Deriving a Low, Medium or High risk label from the share of estimated shelf life used.
- Calculating remaining days.

Because these labels are generated from rules and random variation rather than observed spoilage outcomes, model evaluation should be interpreted as learning the synthetic labeling process.

### 4. Models

| Model | Task |
|---|---|
| Decision Tree Classifier | Predicts Low / Medium / High risk |
| K-Nearest Neighbors (KNN) | Predicts Low / Medium / High risk |
| Linear Regression | Estimates remaining shelf-life days |

The final feature pipeline uses numeric features (`days_stored`, `shelf_life_days`, `nova_group`, `pct_used`, `nominal_days_left`) and categorical features (`storage_condition`, `fk_category`, `nutriscore_grade`). Numeric values are imputed and scaled; categorical values are one-hot encoded.

## 📊 Reported evaluation

The notebook's final feature-engineered experiment reports the following results on its held-out 20% test split:

| Model | Metric | Result |
|---|---|---:|
| Decision Tree | Accuracy | 88.5% |
| Decision Tree | Macro F1 | 0.871 |
| KNN | Accuracy | 87.0% |
| KNN | Macro F1 | 0.854 |
| Linear Regression | MAE | 24.3 days |
| Linear Regression | R² | 0.916 |

The notebook also records a baseline accuracy of 39.4% and baseline MAE of 114.5 days for the earlier feature set. These figures are dataset- and split-specific. They should not be interpreted as real-world food spoilage accuracy because the target labels are synthetic.

## 🖥️ Application preview / workflow

1. Open **Check one food**.
2. Search for a food item.
3. Select a supported storage location.
4. Enter the purchase date.
5. Review the estimated risk, shelf-life usage and remaining days.
6. Open **My kitchen** to manage several stored items and download the list.
7. Open **About the models** to review the model workflow, metrics and limitations.

## 📁 Project structure

The repository is expected to follow this structure. Some folders/files are generated by running the notebook.

```text
Smart-Food-Waste-Predictor/
│
├── app.py
├── project.ipynb
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   └── README.md                 # Dataset download and placement instructions
│
└── model/
    ├── model_info.json
    ├── foodkeeper_lookup.csv
    ├── risk_decision_tree.pkl
    ├── risk_knn.pkl
    └── remaining_days_linear.pkl
```

The local `venv/` directory is intentionally excluded from Git. Large raw and intermediate dataset files are also excluded; see `.gitignore` and the dataset instructions.

## ⚙️ Getting started

### Prerequisites

- Python 3.10 or later (use the Python version with which the model artifacts were trained, where possible)
- Git
- The project model files in `model/`

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
cd YOUR-REPOSITORY
```

Replace the URL with your GitHub repository URL.

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can instead run:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

Run this command from the project root (the directory containing `app.py` and `model/`):

```bash
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`.

## 🗂️ Dataset setup

The raw datasets are not committed to this repository because the Open Food Facts export can be very large.

1. Download the FoodKeeper data from the [USDA FoodKeeper resource](https://www.fsis.usda.gov/food-safety/safe-food-handling-and-preparation/food-safety-basics/foodkeeper-app).
2. Download the Open Food Facts data from its [official data page](https://world.openfoodfacts.org/data).
3. Put the files in a local `dataset/` folder.
4. Make sure the filenames match the paths configured near the beginning of `project.ipynb`. The notebook currently expects:
   - `FoodKeeper_Full_Data.xlsx`
   - `en.openfoodfacts.org.products.csv.gz`
5. Run the notebook cells in order to reproduce data cleaning, product matching, sample generation and model training.

The Streamlit application itself reads the saved files in `model/`; it does not load the full raw datasets at startup.

## 📦 Model artifacts

The application loads these files from `model/`:

- `model_info.json`
- `risk_decision_tree.pkl`
- `risk_knn.pkl`
- `remaining_days_linear.pkl`
- `foodkeeper_lookup.csv`

**Keep the `model/` folder in the repository** if you want a cloned copy to run the Streamlit application immediately. Check file sizes before pushing: GitHub blocks individual regular Git files larger than 100 MB. If an artifact exceeds that limit, use Git LFS or provide a documented download method instead.

Pickle/joblib files should only be loaded from a trusted source. Scikit-learn model files may also require compatible library versions to load successfully.

## 🛠️ Built with

- Python
- Pandas and NumPy
- Scikit-learn
- TF-IDF text vectorization
- Joblib
- Jupyter Notebook
- Streamlit
- Matplotlib and Seaborn

## ⚠️ Limitations and responsible use

- The model is an educational/project prototype, not a food-safety certification system.
- Training labels are simulated using FoodKeeper shelf-life values and random variation; there are no observed spoilage labels in the described training pipeline.
- Food coverage depends on the FoodKeeper lookup data and available storage guidance.
- Some FoodKeeper entries may provide date-based guidance rather than a numeric duration and therefore cannot be used for a day-based prediction.
- Actual shelf life depends on factors not fully represented here, such as temperature, packaging, handling, product condition and whether the package has been opened.
- A model prediction cannot determine whether food is safe to eat. Follow official food-safety guidance and inspect food appropriately; when in doubt, discard it.

## 🔮 Future improvements

- Validate predictions against real, observed storage and spoilage data.
- Improve food-name matching and manually review uncertain matches.
- Add confidence information and clearer handling of missing shelf-life guidance.
- Track storage temperature, opened/unopened status and packaging conditions.
- Expand food coverage and evaluate model performance on external data.
- Add automated tests and reproducible data/model versioning.

## 📄 Data acknowledgements

This project uses data from USDA FoodKeeper and Open Food Facts. Please review and follow the terms, attribution requirements and licensing conditions of each source when redistributing source data or derived datasets.

---

<div align="center">

**Built to help households plan ahead and reduce avoidable food waste. 🥬**

</div>
