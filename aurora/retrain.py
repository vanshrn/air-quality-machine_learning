import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
# FIX: Imported root_mean_squared_error directly
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# Import Competitor Algorithms
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

# ==========================================
# PHASE 1: DATA INGESTION & SPLITTING
# ==========================================
print("=== PHASE 1: Loading & Preparing Sensor Telemetry ===")
file_path = r'C:\Users\VANSH\Downloads\Air-Quality-Index-prediction_with_deployment\aurora\Dataset\aurora_data.csv'
df = pd.read_csv(file_path).dropna()

X = df[['Temperature', 'Humidity', 'Gas_Level']]
y = df['AQI']

# Systematically split into Train (80%) and Test (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Dataset Split Complete. Training rows: {len(X_train)}, Testing rows: {len(X_test)}\n")


# ==========================================
# PHASE 2: ALGORITHM BENCHMARKING LABORATORY
# ==========================================
print("=== PHASE 2: Benchmarking Competitor Algorithms ===")

models_to_test = {
    "Linear Regression": LinearRegression(),
    "Support Vector Regressor (SVR)": SVR(kernel='rbf'),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(random_state=42),
    "Extra Trees (Baseline)": ExtraTreesRegressor(random_state=42)
}

best_baseline_score = -float('inf')
selected_algorithm_name = ""
selected_model_object = None

for name, model in models_to_test.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    print(f"-> {name:30} | MAE: {mae:6.3f} | R² Score (Accuracy): {r2:6.2%}")
    
    if r2 > best_baseline_score:
        best_baseline_score = r2
        selected_algorithm_name = name
        selected_model_object = model

print(f"\n🏆 Winner of Baseline Benchmark: {selected_algorithm_name} ({best_baseline_score:.2%} Accuracy)\n")


# ==========================================
# PHASE 3: HYPERPARAMETER TUNING
# ==========================================
print(f"=== PHASE 3: Hyperparameter Optimization on {selected_algorithm_name} ===")

if "Trees" in selected_algorithm_name or "Forest" in selected_algorithm_name:
    param_grid = {
        'n_estimators': [50, 100, 150],
        'max_depth': [3, 5, None],
        'min_samples_split': [2, 5]
    }
    print("Running Cross-Validated Grid Search over configuration matrix...")
    grid_search = GridSearchCV(estimator=selected_model_object, param_grid=param_grid, cv=3, scoring='r2')
    grid_search.fit(X_train, y_train)
    
    final_model = grid_search.best_estimator_
    print(f"Optimal Parameters Found: {grid_search.best_params_}")
else:
    final_model = selected_model_object
    print("Static model optimization skipped; using baseline configuration.")


# ==========================================
# PHASE 4: FINAL VALIDATION & DEPLOYMENT EXPORT
# ==========================================
print("\n=== PHASE 4: Final Validation & Persistence ===")
final_predictions = final_model.predict(X_test)

final_mae = mean_absolute_error(y_test, final_predictions)
# FIX: Used the clean, modern root_mean_squared_error function here
final_rmse = root_mean_squared_error(y_test, final_predictions)
final_r2 = r2_score(y_test, final_predictions)

print(f"Final Deployed Model Performance Metrics:")
print(f" - Mean Absolute Error (MAE): {final_mae:.3f} AQI points")
print(f" - Root Mean Squared Error (RMSE): {final_rmse:.3f}")
print(f" - Explained Variance (R² Score): {final_r2:.2%}")

with open('aurora_model.pkl', 'wb') as f:
    pickle.dump(final_model, f)

print("\nPipeline Complete! 'aurora_model.pkl' contains the optimized champion model.")