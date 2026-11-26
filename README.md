# Diabetes Prediction | Machine Learning & MLOps

A machine learning project for binary diabetes classification using tabular health measurements. The project integrates a Random Forest classifier, cross-validated hyperparameter optimization, DVC pipeline orchestration, and MLflow experiment tracking into a modular machine learning workflow.

The objective is to demonstrate an end-to-end machine learning pipeline, covering data preparation, model training, hyperparameter optimization, experiment tracking, model evaluation, and inference.

## Key Features

- Random Forest classification using scikit-learn.
- Automated hyperparameter optimization using GridSearchCV.
- Three-fold cross-validation with parallel execution.
- Model evaluation using accuracy, confusion matrix, and classification report.
- MLflow integration for experiment tracking, parameter logging, and model management.
- DVC-based pipeline orchestration and artifact tracking.
- YAML-based configuration management.
- Modular and maintainable Python implementation.
- Model serialization for subsequent evaluation and inference.

## System Architecture

```mermaid
flowchart TD
    A[Raw Dataset] --> B[Data Preprocessing]
    B --> C[Processed Dataset]
    A --> D[Training and Test Split]
    D --> E[Random Forest Classifier]
    E --> F[Hyperparameter Optimization]
    F --> G[Best Estimator]
    G --> H[Holdout Evaluation]
    G --> I[Model Serialization]
    A --> J[Model Evaluation]
    I --> J
    F --> K[MLflow Experiment Tracking]
    H --> K
    J --> K
    L[YAML Configuration] -.-> B
    L -.-> D
    L -.-> J
```

The project follows a modular machine learning architecture in which data preparation, model training, and evaluation are implemented as separate components.

DVC manages pipeline execution and dependencies, while MLflow provides experiment tracking and model logging capabilities.

## Dataset

The dataset consists of 768 observations, eight predictor variables, and one binary target variable representing diabetes classification.

| Feature | Description |
| --- | --- |
| Pregnancies | Number of pregnancies |
| Glucose | Glucose measurement |
| BloodPressure | Blood pressure measurement |
| SkinThickness | Skin thickness measurement |
| Insulin | Insulin measurement |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age of the individual |
| Outcome | Binary target variable |

### Target Classes

| Class | Description |
| --- | --- |
| 0 | Negative diabetes classification |
| 1 | Positive diabetes classification |

## Technical Implementation

### 1. Data Preprocessing

The preprocessing module handles dataset loading and preparation using pandas.

The preprocessing stage performs the following operations:

- Loads the raw CSV dataset.
- Reads dataset paths from the YAML configuration.
- Prepares the processed dataset.
- Exports the resulting data for pipeline artifact management.

Implementation:

```text
src/preprocess.py
```

### 2. Model Training

The project uses a Random Forest classifier, an ensemble learning algorithm that combines multiple decision trees to perform classification.

The training workflow includes:

- Separation of input features and target labels.
- An 80/20 training and testing split.
- Random Forest model initialization.
- Cross-validated hyperparameter optimization.
- Selection of the best-performing estimator.
- Holdout model evaluation.
- Model serialization.

Random Forest is particularly suitable for structured tabular data because of its ability to capture nonlinear relationships and interactions between features.

Implementation:

```text
src/train.py
```

### 3. Hyperparameter Optimization

GridSearchCV is used to systematically evaluate different Random Forest hyperparameter configurations.

| Hyperparameter | Search Space |
| --- | --- |
| `n_estimators` | 100, 200 |
| `max_depth` | 5, 10, None |
| `min_samples_split` | 2, 5 |
| `min_samples_leaf` | 1, 2 |

The optimization process evaluates:

- 24 hyperparameter combinations.
- 3 cross-validation folds.
- 72 cross-validation fits.
- Parallel execution using `n_jobs=-1`.

The selected estimator is refitted on the training dataset and evaluated using the held-out test dataset.

### 4. Experiment Tracking

MLflow is integrated into the machine learning workflow to support experiment management and model tracking.

The integration includes:

- Hyperparameter logging.
- Accuracy logging.
- Confusion matrix logging.
- Classification report logging.
- Trained model logging.
- Experiment comparison.
- Model artifact management.

MLflow allows model configurations and evaluation results to be organized and inspected through a centralized experiment tracking interface.

### 5. Model Evaluation

The evaluation module loads the serialized Random Forest model and generates predictions for the configured dataset.

Evaluation metrics used throughout the project include:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.

Evaluation results are recorded through MLflow.

Implementation:

```text
src/evaluate.py
```

### 6. Pipeline Orchestration

DVC (Data Version Control) is used to define and manage the machine learning pipeline.

The pipeline consists of three primary stages:

| Stage | Responsibility |
| --- | --- |
| Preprocessing | Dataset preparation |
| Training | Model training and hyperparameter optimization |
| Evaluation | Saved model evaluation and metric logging |

DVC manages stage dependencies, generated artifacts, and pipeline execution.

Pipeline configuration is maintained in `dvc.yaml`, while `dvc.lock` records the pipeline state.

## Technology Stack

| Technology | Purpose |
| --- | --- |
| Python | Core programming language |
| pandas | Data processing and manipulation |
| scikit-learn | Machine learning and model evaluation |
| Random Forest | Classification algorithm |
| GridSearchCV | Hyperparameter optimization |
| MLflow | Experiment tracking and model management |
| DVC | Machine learning pipeline orchestration |
| PyYAML | Configuration management |
| Pickle | Model serialization |
| Git | Source code version control |

## Repository Structure

```text
Diabetes-prediction/
│
├── .dvc/                   # DVC configuration and metadata
│
├── data/
│   ├── raw/                # Original dataset
│   └── processed/          # Processed dataset
│
├── models/                 # Trained machine learning artifacts
│
├── src/
│   ├── preprocess.py       # Data preprocessing
│   ├── train.py            # Model training and optimization
│   └── evaluate.py         # Model evaluation
│
├── dvc.yaml                # Pipeline stage definitions
├── dvc.lock                # Pipeline execution state
├── params.yaml             # Project configuration
├── .gitignore              # Git exclusion rules
└── README.md               # Project documentation
```

## Prerequisites

Before running the project, ensure the following tools are installed:

- Python 3
- pip
- Git

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/fahadCoder/Diabetes-prediction.git
cd Diabetes-prediction
```

### 2. Create a Virtual Environment

Using a virtual environment is recommended to isolate project dependencies.

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install pandas scikit-learn PyYAML mlflow dvc
```

### 4. Configure MLflow

The project supports MLflow experiment tracking through a configurable tracking backend.

For local experiment tracking, the following tracking URI can be used:

```text
sqlite:///mlflow.db
```

Configure the tracking URI in the training and evaluation scripts according to your environment.

For remote experiment tracking, configure your preferred MLflow tracking server and authentication settings.

Store authentication credentials securely using environment variables or a secret management solution.

## Configuration Management

Project configuration is maintained in:

```text
params.yaml
```

The YAML configuration centralizes dataset paths, model output paths, and training settings.

This separates configuration from implementation and provides a convenient mechanism for managing pipeline settings.

## Usage

All commands should be executed from the repository root directory after configuring MLflow.

### Run Individual Pipeline Stages

#### Data Preprocessing

```bash
python src/preprocess.py
```

#### Model Training

```bash
python src/train.py
```

#### Model Evaluation

```bash
python src/evaluate.py
```

### Run the Complete DVC Pipeline

To execute the configured machine learning pipeline:

```bash
dvc repro
```

To visualize the pipeline dependencies:

```bash
dvc dag
```

To inspect the pipeline status:

```bash
dvc status
```

DVC reproduces pipeline stages according to their defined dependencies and execution state.

## MLflow Experiment Tracking

To launch the MLflow dashboard using a local SQLite tracking backend:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open the dashboard in your browser:

```text
http://127.0.0.1:5000
```

The MLflow dashboard provides an interface for inspecting:

- Experiment runs.
- Model hyperparameters.
- Evaluation metrics.
- Logged model artifacts.
- Experiment comparisons.

## Model Inference

After training, the serialized model can be loaded and used to generate predictions.

```python
import pickle
import pandas as pd

# Load the trained model
with open("models/model.pkl", "rb") as file:
    model = pickle.load(file)

# Load input data
data = pd.read_csv("data/raw/data.csv")

# Select input features
features = data.drop(columns=["Outcome"])

# Generate predictions
predictions = model.predict(features.head(5))

print("Predictions:", predictions)
```

The model returns binary predictions corresponding to the two target classes.

| Prediction | Interpretation |
| --- | --- |
| 0 | Negative diabetes classification |
| 1 | Positive diabetes classification |

Only load serialized model artifacts from trusted sources.

## Model Evaluation Summary

| Component | Configuration |
| --- | --- |
| Problem Type | Binary Classification |
| Algorithm | Random Forest |
| Dataset Size | 768 observations |
| Input Features | 8 |
| Target Classes | 2 |
| Training Split | 80% |
| Testing Split | 20% |
| Optimization Method | GridSearchCV |
| Cross-Validation | 3-fold |
| Hyperparameter Combinations | 24 |
| Cross-Validation Fits | 72 |
| Parallel Execution | Enabled |
| Evaluation Metrics | Accuracy, Precision, Recall, F1-score |
| Experiment Tracking | MLflow |
| Pipeline Management | DVC |
| Model Format | Pickle |

Numerical evaluation results are generated during model training and recorded through MLflow for experiment analysis and comparison.

## Engineering Design

The project incorporates several machine learning engineering principles:

- **Modularity:** Independent components for preprocessing, training, and evaluation.
- **Configuration Management:** Centralized pipeline settings through YAML.
- **Experiment Management:** Structured tracking of model parameters, metrics, and artifacts.
- **Pipeline Automation:** Dependency-based workflow execution using DVC.
- **Model Optimization:** Systematic hyperparameter selection through cross-validation.
- **Model Reusability:** Serialized model artifacts for subsequent inference.
- **Parallel Computation:** Parallelized hyperparameter optimization using available CPU resources.
- **Maintainability:** Clear separation of responsibilities across project modules.

## Contributing

Contributions, suggestions, and improvements are welcome.

1. Fork the repository.
2. Create a feature branch.

   ```bash
   git checkout -b feature/your-feature
   ```

3. Implement and validate your changes.
4. Commit your changes.

   ```bash
   git commit -m "Add new feature"
   ```

5. Push your branch.

   ```bash
   git push origin feature/your-feature
   ```

6. Open a pull request.

## Disclaimer

This project is intended for educational, research, and machine learning experimentation purposes. It is not a clinically validated diagnostic system and should not be used as a substitute for professional medical diagnosis.
