# Code that I will use for my DS2 Project
import numpy as np
import pandas as pd
import pandas.api.types as tp
import matplotlib.pyplot as plt
import logging
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)   # silences the per-fit chatter
from prophet import Prophet
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer, make_column_selector, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import log_loss, roc_auc_score, classification_report, ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.metrics import r2_score, root_mean_squared_error, mean_squared_error, PredictionErrorDisplay
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer, MinMaxScaler, PowerTransformer, RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBClassifier, XGBRegressor
from flaml import AutoML
import shap
from sklearn.datasets import load_iris
from sklearn import set_config, config_context

set_config(transform_output='pandas')
pd.set_option('display.max_columns', None)
pd.set_option('future.no_silent_downcasting', True)

# Gemini
def extract_date_features(df):
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
    df['DayOfYear'] = df['Date'].dt.dayofyear
    # No need to extract DayOfWeek as it already exists and is numerical
    # You can add more complex date features if needed
    return df.drop(columns=['Date'])

#Gemini
def rmspe(y_true, y_pred):
    """
    Computes Root Mean Square Percentage Error (RMSPE).
    Filters out rows where actual values (y_true) are zero to avoid division by zero.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Prevent division by zero
    mask = y_true != 0
    return np.sqrt(np.mean(((y_true[mask] - y_pred[mask]) / y_true[mask]) ** 2))

# Gemini
def evaluate_rf(feature_list, target_col='Sales', max_depth=20, n_estimators=50, random_state=42):
    """
    Extracts date features, selects input columns, handles encoding, 
    trains Random Forest, and outputs comparison metrics.
    """
    # 1. Start with fresh copies from the chronological splits
    df_train = df_model.copy()
    df_validation = df_hold.copy()
    
    # 2. Extract date features in case they are referenced in feature_list
    df_train = extract_date_features(df_train)
    df_validation = extract_date_features(df_validation)
    
    # 3. Identify categorical columns present in the requested features list to encode
    # For this dataset, 'StoreType', 'Assortment', or 'StateHoliday' might be categorical
    potential_categoricals = ['StoreType', 'Assortment', 'StateHoliday']
    categorical_cols = [col for col in feature_list if col in potential_categoricals]
    
    # 4. Perform One-Hot Encoding and align columns
    X_train = pd.get_dummies(df_train[feature_list], columns=categorical_cols)
    X_val = pd.get_dummies(df_validation[feature_list], columns=categorical_cols)
    
    # Ensure both datasets have the identical dummy-encoded columns
    X_train, X_val = X_train.align(X_val, join='left', axis=1, fill_value=0)
    
    y_train = df_train[target_col]
    y_val = df_validation[target_col]
    
    # 5. Initialize and train model
    rf_model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    
    # 6. Evaluate Random Forest
    y_pred_rf = rf_model.predict(X_val)
    rmse_rf = np.sqrt(mean_squared_error(y_val, y_pred_rf))
    r2_rf = r2_score(y_val, y_pred_rf)
    rmspe_rf = rmspe(y_val, y_pred_rf)

    # Print clean results
    print("=" * 50)
    print(f"Evaluation Metrics using {len(feature_list)} Features:")
    print(f"Features: {feature_list}\n")
    print(f"RandomForestRegressor  -> RMSE: {rmse_rf:.2f} | R²: {r2_rf:.3f} | RMSPE: {rmspe_rf:.4f}")
    print("=" * 50)
    
    # Return Residual Plot
    PredictionErrorDisplay.from_predictions(y_val, y_pred_rf)
    return plt.show()


# Gemini
def evaluate_automl(features, target_col='Sales', time_budget=300, random_state=42):
    """
    Trains a FLAML AutoML model on df_model and evaluates it on df_hold.
    Prints metrics and displays a prediction error/residuals plot.
    """

    # 1. Prepare data splits
    X_train = df_model[features]
    y_train = df_model[target_col]
    X_val = df_hold[features]
    y_val = df_hold[target_col]

    # 2. Initialize and Fit AutoML
    automl = AutoML(
        task='regression',
        metric='rmse',
        time_budget=time_budget,
        estimator_list=['rf', 'lgbm', 'xgboost'],
        verbose=0,
        random_state=random_state
    )
    automl.fit(X_train, y_train)

    # 3. Predict and Score
    y_pred = automl.predict(X_val)
    rmse_ml = np.sqrt(mean_squared_error(y_val, y_pred))
    r2_ml = r2_score(y_val, y_pred)
    rmspe_ml = rmspe(y_val, y_pred)

    # 4. Display Results
    print("\n" + "=" * 50)
    print(f"Best model:  {automl.best_estimator}")
    print(f"Best config: {automl.best_config}")
    print("=" * 50)
    print(f"FLAML Evaluation Metrics using {len(features)} Features:")
    print(f"Features: {features}\n")
    print(f"{automl.best_estimator} -> RMSE: {rmse_ml:.2f} | R²: {r2_ml:.3f} | RMSPE: {rmspe_ml:.4f}")
    print("=" * 50)

    # 5. Display Residuals Plot
    PredictionErrorDisplay.from_predictions(y_val, y_pred)
    plt.title(f'Residuals vs Predicted Values (FLAML: {automl.best_estimator})')
    return plt.show()