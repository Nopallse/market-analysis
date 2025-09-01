"""
Common utilities for prediction analysis modules
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
from app import geocode_place, get_required_columns, check_data_completeness


def encode_features(features_df):
    """Helper to encode categorical features"""
    label_encoders = {}
    encoded_df = features_df.copy()
    for col in features_df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        encoded_df[col] = le.fit_transform(features_df[col].astype(str))
        label_encoders[col] = le
    return encoded_df.fillna(0), label_encoders


def create_model_and_metrics(X, y, problem_type='regression'):
    """Helper to create model and calculate metrics"""
    # Ensure input data is clean
    X = pd.DataFrame(X) if not isinstance(X, pd.DataFrame) else X.copy()
    y = pd.Series(y) if not isinstance(y, pd.Series) else y.copy()
    
    # Clean X data
    X = X.replace([np.inf, -np.inf], np.nan)
    
    # Fill NaN values
    for col in X.columns:
        if X[col].dtype in ['float64', 'float32', 'int64', 'int32']:
            if X[col].isna().all():
                X[col] = 0
            else:
                X[col] = X[col].fillna(X[col].median())
        else:
            X[col] = X[col].fillna('Unknown')
    
    # Clean y data
    if problem_type == 'regression':
        y = pd.to_numeric(y, errors='coerce')
        y = y.replace([np.inf, -np.inf], np.nan)
        if y.isna().all():
            y = pd.Series([1] * len(y))
        else:
            y = y.fillna(y.median())
    
    # Ensure all values are finite
    if not np.all(np.isfinite(X.select_dtypes(include=[np.number]).values)):
        return None, 0, 0
    
    if problem_type == 'regression':
        if not np.all(np.isfinite(y.values)):
            return None, 0, 0
        model = RandomForestRegressor(n_estimators=100, random_state=42)
    else:
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    try:
        model.fit(X, y)
        y_pred = model.predict(X)
        
        if problem_type == 'regression':
            mse = mean_squared_error(y, y_pred)
            r2 = r2_score(y, y_pred)
            rmse = np.sqrt(mse)
            return model, rmse, r2
        else:
            accuracy = accuracy_score(y, y_pred)
            return model, accuracy, None
    except Exception as e:
        print(f"Error in model training: {e}")
        if problem_type == 'regression':
            return None, 0, 0
        else:
            return None, 0, None


def validate_data_completeness(df, analysis_type, target_year=None):
    """Validate required columns and data completeness"""
    required_columns = get_required_columns(analysis_type)
    missing_cols, incomplete_cols, year_error = check_data_completeness(df, required_columns, target_year)
    
    if year_error:
        return False, year_error
    
    if missing_cols or incomplete_cols:
        return False, f"Data tidak lengkap. Kolom yang hilang: {missing_cols}, Kolom tidak lengkap: {incomplete_cols}"
    
    return True, None
