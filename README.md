# Aurora IoT: Automated Machine Learning Air Quality Prediction Ecosystem

Aurora IoT is an environmental monitoring platform that bridges embedded hardware with an automated machine learning backend. The system captures physical telemetry (Temperature, Humidity, and Hazardous Gas Levels) via an ESP32 micro-controller array and utilizes an automated data pipeline to benchmark, train, and deploy the highest-performing predictive regression model to a live Flask web dashboard.

---

## Key System Features

- **Hardware Telemetry Integration:** Engineered to map physical data streams from a **DHT11** (Temperature/Humidity) and **MQ-135** (Air Quality/Hazardous Gases) sensor matrix.
- **Dynamic AutoML Pipeline (`retrain.py`):** Automatically ingests data, executes data imputation, performs a train/test split, benchmarks 5 distinct regressor architectures, and exports the statistical champion.
- **Hyperparameter Optimization:** Integrates 3-fold Cross-Validated Grid Search (`GridSearchCV`) to fine-tune winning ensemble tree frameworks dynamically.
- **Production-Ready Web Microservice (`app.py`):** A responsive, lightweight Flask web portal utilizing Jinja2 templating to render high-precision AQI forecasts in real-time.
- **Cloud-Ready Infrastructure:** Includes pre-configured structural blueprints (`Procfile`, `requirements.txt`) for immediate cloud container deployment (Render/Heroku).

---

## Experimental Results & Model Benchmarking

Rather than hardcoding a static algorithm, the core machine learning engine relies on an open-ended, data-driven evaluation laboratory. The pipeline validates models on an 80/20 train-test split of unseen sensor logs.

### Performance Leaderboard

| Algorithm Strategy | Mean Absolute Error (MAE) | $R^2$ Score (Predictive Accuracy) | Execution Status |
| :--- | :--- | :--- | :--- |
| **Extra Trees Regressor** | **1.493 AQI Points** | **99.94%** | **Champion (Deployed)** |
| Linear Regression | 2.272 AQI Points | 99.91% | Baseline Competitor |
| Random Forest Regressor | 2.887 AQI Points | 99.80% | Baseline Competitor |
| Decision Tree Regressor | 4.210 AQI Points | 99.57% | Baseline Competitor |
| Support Vector Regressor (SVR) | 56.051 AQI Points | 5.22% | Incompatible Restraints |

### Hyperparameter Tuning Insights
Upon winning the baseline benchmark, the Extra Trees model was subjected to a rigorous grid sweep over its structural parameters, converging on the following optimal production layout:
* `n_estimators`: 100
* `min_samples_split`: 2
* `max_depth`: None

---

## Repository Architecture

```text
├── aurora/
│   ├── Dataset/
│   │   └── aurora_data.csv        # Comprehensive 100-row hardware telemetry log
│   ├── static/
│   │   ├── css/
│   │   │   └── styles.css         # Main web design sheets
│   │   └── images/                # Visual portal assets
│   ├── templates/
│   │   ├── layout.html            # Shared structural Bootstrap skeleton
│   │   ├── home.html              # Core sensor telemetry entry form
│   │   └── result.html            # Single-variable high-precision display canvas
│   ├── app.py                     # Main Flask web application microservice
│   ├── retrain.py                 # Automated AutoML benchmarking & tuning lab
│   ├── aurora_model.pkl           # Frozen binary payload of the champion model
│   ├── requirements.txt           # Explicit Python dependencies declaration
│   └── Procfile                   # Cloud platform production execution schema
└── README.md                      # Comprehensive project documentation