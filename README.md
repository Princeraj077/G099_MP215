# G099_MP215 — Warehouse Picking Time Prediction

## 1. Project Overview

| Detail | Description |
|---|---|
| **Course** | SCSE3040 — MLOps Mini Project |
| **Group ID** | G099 |
| **Problem ID** | MP215 |
| **Client** | Kochi Fulfilment Centre |
| **Task** | Warehouse order picking time prediction |
| **ML task** | Regression |
| **Target variable** | `pick_seconds` |
| **Evaluation metric** | Mean Absolute Error (MAE) |

The objective is to predict the time, in seconds, required to pick an order at a fulfilment centre.

This project implements an end-to-end MLOps pipeline covering data quality investigation, preprocessing, model training, experiment tracking, model registration, prediction serving, automated testing, Docker containerization, CI, Kubernetes configuration, drift monitoring, retraining and final holdout predictions.

The project-specific requirements are documented in `PROBLEM.md`, the group details in `GROUP.md`, and the submission requirements in `STUDENT_HANDBOOK.md`.

## 2. Team Members and Responsibilities

| Enrolment Number | Name | Role | Responsibilities |
|---|---|---|---|
| S24CSEU2188 | Saurabh Lodha | Data Lead & Service Lead | Data investigation, cleaning, preprocessing, FastAPI implementation, model integration, request validation and API testing |
| S24CSEU2179 | Prince Raj Verma | Model Lead | Model training, evaluation, MLflow tracking, model registration, drift monitoring, retraining and holdout predictions |
| S24CSEU1687 | Ohm Gupta | Ops Lead | Docker configuration, GitHub Actions CI, structured JSON logging and Kubernetes configuration |

Every member is expected to commit using their own GitHub account, understand the complete MLOps pipeline and explain their contribution during the individual viva.

## 3. Dataset and Features

The project uses three datasets:

| Dataset | Records | Time period | Purpose |
|---|---:|---|---|
| `train.csv` | 1,000 | January–June 2026 | Initial model training |
| `later.csv` | 300 | July–August 2026 | Drift monitoring, evaluation and retraining |
| `holdout_features.csv` | 250 | September 2026 | Final prediction generation |

**Target:** `pick_seconds`

The model uses exactly eight input features:

| Feature | Description |
|---|---|
| `items_in_order` | Number of items in the order |
| `aisle_distance_m` | Aisle distance in metres |
| `picker_exp_months` | Picker experience in months |
| `shelf_height_m` | Shelf height in metres |
| `shift_hour` | Hour of the shift |
| `order_weight_kg` | Order weight in kilograms |
| `zone_type` | Warehouse zone category |
| `shift` | Work shift |

`record_id` is retained for record identification and final prediction output. `date` is used for temporal analysis and chronological splitting of the later dataset. Neither is used as a model input.

### Data integrity

The original and repository copies of the datasets were compared using SHA-256.

| Dataset | SHA-256 |
|---|---|
| `train.csv` | `76343112f38ae36602c173655627dd2a2e9fc36d5fb58835a395c05b3d6d0292` |
| `later.csv` | `d07453da77b685244e01d6379bcdcbcb24ec8c2868b2c4815d413af6522de375` |
| `holdout_features.csv` | `a7ef53821fc0bb53bfb053be97b718843cee3fd3bc29a6ed6865668eea0ee339` |

All corresponding original and repository files had matching hashes.

## 4. Pipeline Architecture

The project follows this workflow:

```text
Original Datasets
       |
       v
DVC Data Versioning
       |
       v
Data Quality Investigation
       |
       v
Data Cleaning and Preprocessing
       |
       v
Processed Training Dataset
       |
       v
Model Training and Evaluation
       |
       v
MLflow Experiment Tracking
       |
       v
Model Registration and Champion Selection
       |
       +---------------------------+
       |                           |
       v                           v
FastAPI Prediction Service    Drift Monitoring
       |                           |
       v                           v
Docker Container              Retraining and Evaluation
       |                           |
       v                           v
Kubernetes Configuration      Champion Model Update
       
       Holdout Features
              |
              v
       Champion Model
              |
              v
     Holdout Predictions
```

The source code is organized into reusable modules under `src/`. Project paths, feature definitions, model settings and monitoring parameters are maintained in `params.yaml` and loaded by the Python code using `yaml.safe_load`.

## 5. Data Quality and Preprocessing

The Data Lead investigated all seven data-quality problems specified in the project requirements.

| Check | Finding |
|---|---|
| Leaking column | Not present |
| Unit mix-up | Present in `picker_exp_months` for the Evening shift |
| Sentinel values | Not present |
| Duplicate rows | Not present |
| Stuck sensor | Present in `shelf_height_m` |
| Target typos | 9 incorrect values |
| Spelling variants | Present in `zone_type` |

### Corrections implemented

1. **Unit mix-up:** Evening shift picker experience values were recorded in days rather than months. The cleaning logic converts them to months using the factor 30.

2. **Stuck sensor:** 86 repeated readings of `shelf_height_m` at 1.62 were identified between 20 March and 4 April 2026 and handled by the cleaning process.

3. **Target typos:** Nine `pick_seconds` values containing an extra zero were corrected.

| Record ID | Original value | Corrected value |
|---|---:|---:|
| R00016 | 2920 | 292 |
| R00191 | 3030 | 303 |
| R00237 | 2700 | 270 |
| R00246 | 3990 | 399 |
| R00271 | 1890 | 189 |
| R00595 | 3600 | 360 |
| R00646 | 2400 | 240 |
| R00731 | 2050 | 205 |
| R00983 | 1400 | 140 |

4. **Category standardization:** Spelling variants in `zone_type` were standardized into the three valid categories: `ambient`, `bulky` and `chilled`.

The original raw training data is preserved. Cleaning is implemented in `src/cleaning/data_cleaning.py`, and the processed training dataset is stored separately:

```text
data/processed/train_clean.csv
```

The findings are documented in:

```text
reports/findings.yaml
reports/data_quality_report.json
```

## 6. Model Training and MLflow

### Model training

Regression algorithm was evaluated using Mean Absolute Error (MAE).

| Model | MAE |
|---|---:|
| `LinearRegression` | 14.6062 |

**Selected initial model:** `LinearRegression`

**Initial validation MAE:** `14.6062`

The selected model uses a scikit-learn pipeline combining preprocessing and regression:

- `StandardScaler` for the six numeric features.
- `OneHotEncoder(handle_unknown="ignore")` for `zone_type` and `shift`.

This ensures that the same preprocessing is applied during training and inference.

### MLflow experiment tracking

MLflow is used for experiment tracking, artifact logging and model registration.

**Tracking URI:**

```text
sqlite:///mlflow.db
```

**Experiment name:** `warehouse_pick_prediction`

The project maintains at least three experiment runs. Each run logs:

- Model parameters.
- Evaluation metrics, including an MAE metric.
- Model artifacts.
- `data_sha256`, containing the SHA-256 hash of the original `train.csv`.
- Run information.

**Original training data SHA-256:**

```text
76343112f38ae36602c173655627dd2a2e9fc36d5fb58835a395c05b3d6d0292
```

**Best recorded run ID:**

```text
ab07ebe2cced49b9aa2d195e8b5ec9b3
```

**Registered model:** `warehouse_pick_model`

The MLflow Model Registry contains versions 1 and 2. The selected production model is assigned the `champion` alias.

**Current champion:** Version 2

The champion model, including its preprocessing pipeline, is saved at:

```text
models/model.joblib
```

The MLflow database is maintained at the repository root as `mlflow.db`.

## 7. Drift Monitoring and Retraining

### Population Stability Index (PSI)

PSI was calculated using 10 bins for every numeric feature, comparing the cleaned training dataset with `later.csv`.

| Numeric feature | PSI |
|---|---:|
| `items_in_order` | 2.6894 |
| `aisle_distance_m` | 0.0839 |
| `picker_exp_months` | 0.0223 |
| `shelf_height_m` | 0.0821 |
| `shift_hour` | 0.0209 |
| `order_weight_kg` | 0.1151 |

**Most drifted feature:** `items_in_order`

**PSI:** `2.6894`

### Performance monitoring by shift

The v1 model was evaluated on `later.csv`, with MAE calculated separately for each shift.

| Shift | MAE |
|---|---:|
| Morning | 22.3737 |
| Evening | 24.2491 |
| Night | 150.0597 |

**Worst-served group:** Night shift

### Retraining and promotion

The later dataset was sorted chronologically by `date` before splitting.

| Dataset portion | Usage |
|---|---|
| First 70% of date-sorted `later.csv` | Retraining |
| Last 30% of date-sorted `later.csv` | Evaluation |

The v2 model was trained using the cleaned original training data combined with the first 70% of the later dataset.

Both v1 and v2 were evaluated on the same final 30%.

| Model | Evaluation MAE |
|---|---:|
| v1 | 39.6178 |
| v2 | 23.1961 |

**MAE improvement:** Approximately 41.45%

**Promotion threshold:** v2 must achieve at least 12% lower MAE than v1.

**Promotion decision:** PROMOTE V2

Version 2 achieved the required improvement and became the current champion through the MLflow `champion` alias.

## 8. FastAPI Prediction Service

The prediction service is implemented in `app/main.py` using FastAPI and Pydantic.

### API endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Health check |
| `/predict` | POST | Generate a picking time prediction |
| `/docs` | GET | Interactive Swagger API documentation |

The `/predict` endpoint accepts exactly these eight model input fields:

```json
{
  "items_in_order": 25,
  "aisle_distance_m": 120.0,
  "picker_exp_months": 18.0,
  "shelf_height_m": 1.45,
  "shift_hour": 14,
  "order_weight_kg": 12.5,
  "zone_type": "chilled",
  "shift": "Morning"
}
```

### Input validation

The Pydantic request schema enforces the two client rules:

- `items_in_order` cannot exceed 65.
- `shelf_height_m` cannot be negative.

Unexpected additional fields are also rejected.

Invalid requests receive HTTP 422 before model inference.

### Prediction response

A successful request returns:

```json
{
  "prediction": 329.0109228047684
}
```

The API loads the trained pipeline from `models/model.joblib`. It does not require the original training CSV files during prediction.

### Logging and error handling

Structured JSON logging uses Python's `logging` module and writes to stdout.

Prediction events are logged as JSON lines without customer personal details. Model-loading and inference failures are handled with appropriate HTTP error responses.

### API testing

Automated tests are implemented using pytest and FastAPI `TestClient` in:

```text
tests/test_api.py
```

The test suite includes checks for:

- Health endpoint response.
- Successful prediction requests.
- Correct feature ordering.
- The two client validation rules.
- Missing and unexpected request fields.
- Boundary values.
- Model-loading and prediction failures.

The tests use a mocked model and small sample inputs. They do not depend on the original CSV datasets.

The API was also tested against the actual saved model. Health checks, valid prediction requests and invalid-input validation were exercised successfully.

The project requires at least three pytest tests, including a `TestClient` test.

## 9. Docker Containerization

Docker packages the API, its dependencies and the saved model artifact.

| Setting | Value |
|---|---|
| Base image | `python:3.12-slim` |
| Working directory | `/app` |
| Exposed port | `8000` |
| Server | Uvicorn |
| Host | `0.0.0.0` |
| Image name | `mp215-api:1.0` |

The Dockerfile installs the pinned dependencies from `requirements.txt` before copying the application code. It exposes port 8000 and starts Uvicorn on `0.0.0.0`.

A `.dockerignore` file prevents unnecessary files, such as Git metadata, caches and raw training CSVs, from being copied into the build context.

### Build and run

```powershell
docker build -t mp215-api:1.0 .

docker run -d --name mp215-test -p 8000:8000 mp215-api:1.0
```

### Test the container

```powershell
Invoke-RestMethod http://localhost:8000/health
```

To test predictions, send a POST request to:

```text
http://localhost:8000/predict
```

The request body must contain the eight fields shown in the FastAPI section.

Inspect logs:

```powershell
docker logs mp215-test
```

Stop and remove the test container:

```powershell
docker stop mp215-test
docker rm mp215-test
```

The Docker image was built successfully. The container loaded the saved model, returned `{"status":"ok"}` from `/health` and generated the expected sample prediction.

## 10. Continuous Integration

GitHub Actions is configured in:

```text
.github/workflows/ci.yml
```

The workflow runs on every push and performs these steps:

1. Checks out the repository.
2. Sets up Python 3.12.
3. Installs the pinned dependencies from `requirements.txt`.
4. Runs the automated test suite using pytest.

The workflow uses the required `on: push` trigger.

A successful GitHub Actions run has been observed. The latest run should also show a green tick before final submission.

## 11. Kubernetes Configuration

Kubernetes manifests are provided in `k8s/`.

### Deployment

| Setting | Value |
|---|---|
| Deployment name | `mp215-api` |
| Replicas | 3 |
| Container image | `mp215-api:1.0` |
| Container port | 8000 |

Both readiness and liveness probes use the `/health` endpoint. The liveness probe has a longer initial delay.

### Service

| Setting | Value |
|---|---|
| Service name | `mp215-svc` |
| Service type | `ClusterIP` |
| Service port | 80 |
| Target port | 8000 |
| Selector | `app: mp215-api` |

The Service selector matches the Deployment's Pod labels.

### Apply the manifests

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

Useful inspection commands:

```bash
kubectl get deployments
kubectl get pods
kubectl get services
kubectl describe deployment mp215-api
```

A running Kubernetes cluster is not required for submission. The Deployment and Service configuration files are the required deliverables.

## 12. Holdout Predictions

The current champion model was used to generate predictions for all 250 records in:

```text
data/raw/holdout_features.csv
```

The output is saved at:

```text
predictions/holdout_predictions.csv
```

The output contains exactly two columns:

```csv
record_id,prediction
```

There is one prediction for every holdout record.

## 13. Repository Structure

The main project structure is:

```text
G099_MP215/
│
├── README.md
├── PROBLEM.md
├── STUDENT_HANDBOOK.md
├── GROUP.md
├── requirements.txt
├── params.yaml
├── mlflow.db
│
├── data/
│   ├── raw/
│   │   ├── train.csv.dvc
│   │   ├── later.csv.dvc
│   │   └── holdout_features.csv
│   │
│   └── processed/
│       └── train_clean.csv
│
├── src/
│   ├── config.py
│   ├── cleaning/
│   │   ├── __init__.py
│   │   └── data_cleaning.py
│   └── monitoring/
│       ├── drift.py
│       └── evaluate.py
│
├── tests/
│   └── test_api.py
│
├── app/
│   └── main.py
│
├── models/
│   └── model.joblib
│
├── reports/
│   ├── findings.yaml
│   └── data_quality_report.json
│
├── predictions/
│   └── holdout_predictions.csv
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── k8s/
│   ├── deployment.yaml
│   └── service.yaml
│
├── Dockerfile
├── .dockerignore
├── .gitignore
│
└── .dvc/
    └── config
```

The tree shows the important project files; generated caches and local environments are not included.

## 14. Local Setup and Execution

### Requirements

- Python 3.12
- Git
- Docker Desktop for container execution
- Dependencies listed in `requirements.txt`

### Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

All project dependencies are pinned in `requirements.txt`.

### Run the API locally

From the repository root:

```powershell
uvicorn app.main:app --reload
```

The API is available at:

```text
http://localhost:8000
```

Interactive documentation:

```text
http://localhost:8000/docs
```

### Run automated tests

```powershell
pytest
```

### Open the MLflow UI

The project uses a local SQLite tracking database:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

The MLflow interface is available at:

```text
http://localhost:5000
```

## 15. Data Versioning and Git Collaboration

DVC is initialized for local data versioning.

The following files are DVC-tracked:

```text
data/raw/train.csv.dvc
data/raw/later.csv.dvc
.dvc/config
```

The actual `train.csv` and `later.csv` files are not committed as ordinary Git files. Their DVC metadata files are committed instead.

`holdout_features.csv` is tracked normally in Git, as specified by the Student Handbook.

The current project uses local DVC storage, with no shared DVC remote configured. Therefore, another team member cannot retrieve the training datasets using `dvc pull` from a shared remote. Each member must have the original datasets available locally through the agreed data-sharing process.

Useful commands:

```bash
dvc status
git status
```

### Synchronize the Git repository

```bash
git pull origin main
```

### Commit and push changes

```bash
git status
git add <files>
git commit -m "Describe the changes"
git push origin main
```

Every member should commit their own contributions using their own GitHub account.

---

**Note:** The README documents the team's current implementation and agreed project structure. `PROBLEM.md` and `STUDENT_HANDBOOK.md` remain the authoritative references for exact client requirements and submission rules.


## 8. Model Lead — Implementation Results

This section records the completed Model Lead work. It supplements the project plan and team progress documented above without replacing the existing sections.

### Model Training

Training used the cleaned dataset:

`data/processed/train_clean.csv`

Three regression models were evaluated using Mean Absolute Error (MAE). A lower MAE indicates better performance.

| Model | MAE |
|---|---:|
| `LinearRegression` | 14.6062 |
| `GradientBoostingRegressor` | 16.1287 |
| `RandomForestRegressor` | 21.0699 |

**Selected model:** `LinearRegression`

**Validation MAE:** `14.6062`

### MLflow Experiment Tracking and Model Registry

MLflow was configured to use a local SQLite tracking database:

```python
mlflow.set_tracking_uri("sqlite:///mlflow.db")
```

**Experiment name:** `warehouse_pick_prediction`

MLflow tracking includes:

- Parameters
- Metrics
- Artifacts
- Training data SHA-256 hash
- Multiple experimental runs

**Best run ID:**

```text
ab07ebe2cced49b9aa2d195e8b5ec9b3
```

**Registered model:** `warehouse_pick_model`

The MLflow Model Registry contains:

- Version 1 registered
- Version 2 registered
- `champion` alias configured

**Current champion:** Version 2

The champion model and its preprocessing pipeline are saved at:

```text
models/model.joblib
```

### Drift Monitoring

Population Stability Index (PSI) was calculated for each numeric feature using 10 bins. The comparison was between the cleaned training dataset (`train_clean.csv`) and `later.csv`.

| Feature | PSI |
|---|---:|
| `items_in_order` | 2.6894 |
| `aisle_distance_m` | 0.0839 |
| `picker_exp_months` | 0.0223 |
| `shelf_height_m` | 0.0821 |
| `shift_hour` | 0.0209 |
| `order_weight_kg` | 0.1151 |

**Most drifted feature:** `items_in_order`

**PSI:** `2.6894`

### Performance Monitoring

Version 1 (v1) was evaluated on `later.csv`. MAE was calculated separately for each shift.

| Shift | MAE |
|---|---:|
| Morning | 22.3737 |
| Evening | 24.2491 |
| Night | 150.0597 |

**Worst-served group:** Night shift

### Retraining and Model Promotion

The later dataset was sorted by date before creating the retraining and evaluation splits.

**Retraining data:**
- All rows from `data/processed/train_clean.csv`
- The first 70% of date-sorted `later.csv`

**Evaluation data:**
- The last 30% of date-sorted `later.csv`

The v1 and v2 models were compared on the same evaluation split.

| Model version | MAE |
|---|---:|
| v1 | 39.6178 |
| v2 | 23.1961 |

**MAE improvement:** `41.45%`

**Promotion rule:** Promote a new model if its MAE improvement is at least 12%.

**Promotion decision:** `PROMOTE V2`

**Current champion:** Version 2

The v2 model met the promotion threshold and was selected as the champion.

### Holdout Prediction

The champion model was used to generate predictions for:

```text
data/raw/holdout_features.csv
```

The predictions were saved to:

```text
predictions/holdout_predictions.csv
```

The output contains exactly two columns:

```csv
record_id,prediction
```

One prediction was generated for every holdout record (250 records).

### Model Lead Deliverables

The following Model Lead tasks have been completed:

- Model training and comparison
- Model evaluation using MAE
- Preprocessing and model pipeline saving
- MLflow experiment tracking
- MLflow parameter, metric and artifact logging
- Training data SHA-256 tracking
- MLflow model registration and versioning
- `champion` alias configuration
- PSI-based drift monitoring
- Shift-wise MAE performance monitoring
- Retraining workflow
- Model promotion decision
- Holdout prediction generation
- Model-related findings and monitoring results

