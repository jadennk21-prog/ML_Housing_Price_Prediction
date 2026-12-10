# HDB Resale Price Prediction

## 1. Project Title and Description

### Project Title

**HDB Resale Price Prediction using Machine Learning**

### Description

This project develops a machine learning regression pipeline to predict **HDB resale prices** using historical HDB resale transaction data.

The project implements an end-to-end machine learning workflow covering:

* Data cleaning and transformation
* Exploratory Data Analysis (EDA)
* Feature engineering
* Feature preprocessing
* Train/validation/test splitting
* Baseline model training
* Hyperparameter tuning using GridSearchCV
* Model evaluation
* Final model selection

The pipeline uses Scikit-learn pipelines and `ColumnTransformer` to ensure that feature preprocessing is consistently applied during model training and prediction.

---

# 2. Prerequisites and Installation

## Prerequisites

The following are required:

* Python 3.9 or above
* pip
* Git

## Python Libraries

The project uses the following main libraries:

```text
pandas
numpy
scikit-learn
PyYAML
```

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd regression
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment.

### macOS / Linux

```bash
source .venv/bin/activate
```

### Windows

```bash
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

If `requirements.txt` is not available:

```bash
pip install pandas numpy scikit-learn pyyaml
```

---

# 3. Instructions for Executing the Pipeline

The main entry point of the project is:

```text
src/main.py
```

Before running the pipeline, ensure that the dataset path and model configuration are correctly specified in:

```text
src/config.yaml
```

The pipeline can then be executed from the project root using:

```bash
python src/main.py
```

The pipeline performs the following operations:

1. Load configuration from `config.yaml`
2. Load the HDB resale dataset
3. Clean and transform the data
4. Create the preprocessing pipeline
5. Split the dataset into training, validation, and test sets
6. Train baseline regression models
7. Perform hyperparameter tuning on Ridge and Lasso
8. Evaluate all models on the validation set
9. Select the model with the highest validation R² score
10. Evaluate the selected model on the unseen test set

---

# 4. Description of Logical Steps / Flow of the Pipeline

The overall pipeline follows this workflow:

```text
                  config.yaml
                       │
                       ▼
                Load HDB Dataset
                       │
                       ▼
                 Data Cleaning
                       │
                       ▼
              Feature Engineering
                       │
                       ▼
           Train / Validation / Test
                    Split
                       │
                       ▼
              Feature Preprocessing
                       │
             ┌─────────┴─────────┐
             ▼                   ▼
      Baseline Models       Hyperparameter
                            Tuning
             │                   │
             └─────────┬─────────┘
                       ▼
                Model Evaluation
                       │
                       ▼
             Select Best Model
             Based on Validation R²
                       │
                       ▼
              Final Test Evaluation
```

## Step 1: Configuration

The pipeline loads configuration parameters from `config.yaml`.

These include:

* Dataset path
* Target column
* Numerical features
* Nominal features
* Ordinal features
* Passthrough features
* Hyperparameter search space
* Cross-validation settings
* Scoring method

---

## Step 2: Data Loading

The dataset is loaded into a Pandas DataFrame:

```python
df = pd.read_csv(config["file_path"])
```

---

## Step 3: Data Cleaning

The `DataPreparation` class performs the following cleaning operations.

### Duplicate Removal

Duplicate rows are removed:

```python
df.drop_duplicates(inplace=True)
```

### Flat Type Standardisation

`FOUR ROOM` is standardised to `4 ROOM` to ensure consistent categorical values.

### Lease Commencement Date

Absolute values are taken for `lease_commence_date`.

### Storey Range Conversion

The original `storey_range` is represented as a range, such as:

```text
04 TO 06
```

It is converted into the average storey:

```text
5.0
```

This transforms the categorical range into a numerical feature.

### Missing Town and Flat Model Names

Missing `town_name` and `flatm_name` values are filled using their corresponding ID columns.

### Removal of Unnecessary Columns

The following columns are removed:

```text
id
town_id
flatm_id
```

### Date Transformation

The `month` column is converted into separate numerical features:

```text
year
month
```

For example:

```text
2020-05
```

becomes:

```text
year  = 2020
month = 5
```

### Remaining Lease Conversion

The `remaining_lease` column is converted into the total number of remaining lease months.

For example:

```text
72 years 5 months
```

becomes:

```text
869 months
```

The original `remaining_lease` column is then removed.

### Removal of Additional Columns

The following columns are removed after feature extraction:

```text
remaining_lease
block
street_name
```

---

# 5. Overview of Key Findings from EDA

Exploratory Data Analysis was performed to understand the HDB resale dataset and identify patterns that could influence resale prices.

The EDA focused on:

* Numerical feature distributions
* Categorical feature distributions
* Target variable distribution
* Missing values
* Duplicate records
* Outliers
* Feature relationships
* Correlation between numerical features and resale price

### Key EDA Findings

The analysis identified several characteristics of the dataset that were considered during preprocessing and model development:

* HDB resale prices vary considerably across transactions.
* Property characteristics such as floor area, storey level, lease information, and flat type provide useful information for predicting resale prices.
* Categorical variables such as town and flat model require encoding before being used by the regression models.
* Features have different numerical scales, making standardisation appropriate for the numerical features.
* Some variables required transformation from their original string representation into numerical features before modelling.
* Duplicate records and inconsistent categorical values were addressed during data cleaning.

> **Note:** Specific numerical findings, correlation values, and visualisations should be added here based on the actual EDA results.

For example:

```text
- The strongest numerical correlation with resale price was [feature].
- The resale price distribution was [describe distribution].
- [Feature] showed [positive/negative] relationship with resale price.
- [Feature] contained [number] missing values before cleaning.
```

---

# 6. Feature Handling Description

Different feature types are processed using separate preprocessing strategies.

The project uses Scikit-learn's `ColumnTransformer` to apply the appropriate transformation to each feature group.

## Numerical Features

Numerical features are standardised using `StandardScaler`.

```python
Pipeline(
    steps=[
        ("scaler", StandardScaler())
    ]
)
```

Standardisation transforms numerical features so that they have a mean close to 0 and a standard deviation close to 1.

This is particularly useful for linear models with regularisation, such as Ridge and Lasso.

---

## Nominal Categorical Features

Nominal categorical features are processed using `OneHotEncoder`.

```python
OneHotEncoder(handle_unknown="ignore")
```

Each category is converted into a separate binary feature.

`handle_unknown="ignore"` ensures that previously unseen categories during prediction do not cause the pipeline to fail.

---

## Ordinal Features

The `flat_type` feature is treated as an ordinal feature.

An `OrdinalEncoder` is used with explicitly defined categories from the configuration file:

```python
OrdinalEncoder(
    categories=[config["flat_type_categories"]],
    handle_unknown="use_encoded_value",
    unknown_value=-1
)
```

This allows the predefined ordering of flat types to be maintained.

Unknown categories are encoded as `-1`.

---

## Passthrough Features

Features specified as passthrough features in the configuration are retained without transformation.

The `ColumnTransformer` also uses:

```python
remainder="passthrough"
```

so any features not explicitly assigned to a transformer are passed through unchanged.

---

# 7. Explanation of Model Choices

Three baseline regression models are trained:

### Linear Regression

Linear Regression provides a simple baseline for predicting resale prices.

It assumes a linear relationship between the input features and the target variable.

It is useful as a reference point for comparing the performance of regularised regression models.

---

### Ridge Regression

Ridge Regression introduces L2 regularisation to reduce the effect of large model coefficients.

It is useful when there are many correlated or high-dimensional features, particularly after one-hot encoding categorical variables.

---

### Lasso Regression

Lasso Regression uses L1 regularisation.

In addition to reducing coefficient magnitudes, Lasso can shrink some coefficients to zero, which can effectively perform feature selection.

---

## Hyperparameter Tuning

GridSearchCV is used to tune the Ridge and Lasso models.

The tuned models are:

```text
Ridge
Lasso
```

The hyperparameter search space is defined in `config.yaml`.

GridSearchCV evaluates different combinations of hyperparameters using cross-validation and selects the best combination according to the configured scoring metric.

---

# 8. Evaluation of Models

The project evaluates models using four regression metrics:

## Mean Absolute Error (MAE)

MAE measures the average absolute difference between the predicted and actual resale prices.

```text
Lower MAE = better performance
```

It is easy to interpret because it represents the average prediction error in the same unit as the target variable.

---

## Mean Squared Error (MSE)

MSE calculates the average squared prediction error.

```text
Lower MSE = better performance
```

Because errors are squared, larger errors have a greater influence on the metric.

---

## Root Mean Squared Error (RMSE)

RMSE is the square root of MSE.

```text
Lower RMSE = better performance
```

RMSE is expressed in the same unit as the target variable and places greater emphasis on larger prediction errors.

---

## R² Score

R² measures how much of the variation in resale prices is explained by the model.

```text
Higher R² = better performance
```

The pipeline uses the validation R² score to select the best-performing model:

```python
best_model_name = max(
    all_metrics,
    key=lambda k: all_metrics[k]["R²"]
)
```

---

## Model Evaluation Process

Baseline models are evaluated on the validation set:

```text
Linear Regression
Ridge
Lasso
```

Tuned models are then evaluated:

```text
Ridge (Tuned)
Lasso (Tuned)
```

The model with the highest validation R² score is selected as the best model.

The selected model is then evaluated once on the test dataset.

This provides a final estimate of performance on unseen data.

---

# 9. Considerations for Deployment

Several considerations should be addressed before deploying the model into a production environment.

## Model and Preprocessor Persistence

The trained model should be saved together with its preprocessing pipeline.

Because the project uses:

```python
Pipeline(
    steps=[
        ("preprocessor", self.preprocessor),
        ("regressor", model)
    ]
)
```

the preprocessing and regression model can be treated as a single pipeline.

This helps ensure that new input data receives the same transformations used during training.

---

## Input Validation

Incoming HDB property data should be validated before making predictions.

Validation should include:

* Required columns are present
* Correct data types
* Valid categorical values
* Valid numerical ranges
* Missing-value handling

---

## Data Drift

HDB market conditions can change over time.

Changes in factors such as:

* Property prices
* Location demand
* Flat types
* Lease remaining
* Economic conditions

may cause the distribution of new data to differ from the training data.

Model performance should therefore be monitored after deployment.

---

## Model Retraining

The model should be periodically retrained using newer HDB resale transaction data.

Retraining can help the model adapt to changes in the resale market and maintain prediction performance.

---

## Monitoring

After deployment, the following should be monitored:

* MAE
* RMSE
* R²
* Prediction errors
* Feature distribution changes
* Data drift
* Model performance over time

---

## API / Application Deployment

The trained pipeline could be exposed through a REST API using a framework such as FastAPI or Flask.

A user could provide property information such as:

```text
Town
Flat Type
Flat Model
Floor Area
Storey
Remaining Lease
Year
Month
```

and receive a predicted resale price.

---

# 10. Project Structure

```text
regression/
│
├── data/
│   └── <HDB dataset>.csv
│
├── src/
│   ├── main.py
│   ├── config.yaml
│   ├── data_preparation.py
│   └── model_training.py
│
├── requirements.txt
└── README.md
```

---

# 11. Summary

This project implements an end-to-end machine learning pipeline for HDB resale price prediction.

The pipeline:

1. Loads and cleans HDB resale data.
2. Performs feature engineering.
3. Handles numerical, nominal, and ordinal features using a `ColumnTransformer`.
4. Splits the dataset into training, validation, and test sets.
5. Trains Linear Regression, Ridge, and Lasso baseline models.
6. Performs GridSearchCV hyperparameter tuning for Ridge and Lasso.
7. Evaluates models using MAE, MSE, RMSE, and R².
8. Selects the model with the highest validation R² score.
9. Evaluates the selected model on the unseen test dataset.

The resulting pipeline provides a reproducible framework for developing and evaluating HDB resale price prediction models.
