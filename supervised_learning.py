import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, classification_report
)

# 1) Load data
df = pd.read_csv('match_records.csv')

print("--- Data Exploration Summary ---")
print("Missing values per column:")
print(df.isnull().sum())
print("\nNumber of unique values per column:")
print(df.nunique())
print("\nUnique values in result column:")
print(df['result'].unique())
print("\nFrequency of winning teams:")
print(df['winning_team'].value_counts().to_dict())
print("-" * 50)

# 2) Basic cleaning: drop rows with missing winning_team or 1st_score
df_cleanup = df.dropna(subset=['winning_team', '1st_score']).copy()
print(f"Cleaned dataset size: {len(df_cleanup)} rows")

# 3) Convert date to datetime
df_cleanup['date'] = pd.to_datetime(df_cleanup['date'], format='%d-%m-%Y')

# 4) Parse best_bowling_figure into wickets and runs
def parse_bowling(fig):
    if pd.isna(fig):
        return 0, 0
    try:
        parts = str(fig).split('--')
        return int(parts[0]), int(parts[1])
    except:
        return 0, 0

df_cleanup[['best_bowl_wkts', 'best_bowl_runs']] = df_cleanup['best_bowling_figure'].apply(
    lambda x: pd.Series(parse_bowling(x))
)

# 5) Define feature groups based on CSV columns
numeric_features_column = ['wb_runs', 'wb_wickets']

num_scale_only_cols = [
    '1st_score', '1st_wkts', '2nd_score', '2nd_wkts',
    'highscore', 'best_bowl_wkts', 'best_bowl_runs'
]

categorical_cols = ['DLS_involved', 'toss_winner']

encode_cols = [
    'team1', 'team2', 'match_type', 'venue_stadium',
    'venue_city', 'venue_country', 'toss_decision',
    'result', 'winning_team', 'POTM', 'top_scorer', 'best_bowling'
]

# 6) Impute and scale numeric features
imputer_const = SimpleImputer(strategy='constant', fill_value=0)
df_cleanup[numeric_features_column] = imputer_const.fit_transform(df_cleanup[numeric_features_column])

scaler = StandardScaler()
df_cleanup[numeric_features_column] = scaler.fit_transform(df_cleanup[numeric_features_column])

scaler_2 = StandardScaler()
df_cleanup[num_scale_only_cols] = scaler_2.fit_transform(df_cleanup[num_scale_only_cols])

# 7) Impute and encode categorical features
catagory_to_process = categorical_cols + encode_cols

imputer_most_freq = SimpleImputer(strategy='most_frequent')
df_cleanup[catagory_to_process] = imputer_most_freq.fit_transform(df_cleanup[catagory_to_process])

ordinal_encoder = OrdinalEncoder()
df_cleanup[catagory_to_process] = ordinal_encoder.fit_transform(df_cleanup[catagory_to_process])

for col in catagory_to_process:
    df_cleanup[col] = df_cleanup[col].astype(int)

# 8) Final processed dataframe
df_processed = df_cleanup.drop(columns=['best_bowling_figure'])
output_file_name = 'match_records_processed_final.csv'
df_processed.to_csv(output_file_name, index=False)

print("\n--- Final Processed Data ---")
print(df_processed.info())
print("\nFirst 5 rows of processed data:")
print(df_processed.head())
print("\nSuccessfully saved processed data in a file:", output_file_name)

# ===================== SUPERVISED LEARNING =====================

# -------- Regression: predict highscore --------
target_col = "highscore"

X_reg = df_processed.drop(columns=[target_col])
y_reg = df_processed[target_col]

# Drop datetime columns (like 'date') from features for regression
datetime_cols_reg = X_reg.select_dtypes(include=["datetime64"]).columns
X_reg = X_reg.drop(columns=list(datetime_cols_reg))

Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

# Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(Xr_train, yr_train)

yr_pred_lin = lin_reg.predict(Xr_test)

mse_lin = mean_squared_error(yr_test, yr_pred_lin)
rmse_lin = mse_lin ** 0.5
r2_lin = r2_score(yr_test, yr_pred_lin)

print("\n=== Regression: highscore (LinearRegression) ===")
print("Datetime columns dropped (regression):", list(datetime_cols_reg))
print("RMSE (Linear):", rmse_lin)
print("R^2 (Linear):", r2_lin)

# RandomForestRegressor
rf_reg = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)
rf_reg.fit(Xr_train, yr_train)

yr_pred_rf = rf_reg.predict(Xr_test)

mse_rf = mean_squared_error(yr_test, yr_pred_rf)
rmse_rf = mse_rf ** 0.5
r2_rf = r2_score(yr_test, yr_pred_rf)

print("\n=== Regression: highscore (RandomForestRegressor) ===")
print("RMSE (RF):", rmse_rf)
print("R^2 (RF):", r2_rf)

# -------- Classification: predict winning_team --------
class_target = "winning_team"

X_cls = df_processed.drop(columns=["highscore", class_target])
y_cls = df_processed[class_target]

# Drop datetime columns from classification features as well
datetime_cols_cls = X_cls.select_dtypes(include=["datetime64"]).columns
X_cls = X_cls.drop(columns=list(datetime_cols_cls))

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X_cls, y_cls, test_size=0.2, random_state=42
)

# Logistic Regression
clf_log = LogisticRegression(max_iter=1000)
clf_log.fit(Xc_train, yc_train)

yc_pred_log = clf_log.predict(Xc_test)

acc_log = accuracy_score(yc_test, yc_pred_log)
print("\n=== Classification: winning_team (LogisticRegression) ===")
print("Datetime columns dropped (classification):", list(datetime_cols_cls))
print("Accuracy (Logistic):", acc_log)
print("Classification report (Logistic):")
print(classification_report(yc_test, yc_pred_log, zero_division=0))

# RandomForestClassifier
rf_clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42
)
rf_clf.fit(Xc_train, yc_train)

yc_pred_rf = rf_clf.predict(Xc_test)

acc_rf = accuracy_score(yc_test, yc_pred_rf)
print("\n=== Classification: winning_team (RandomForestClassifier) ===")
print("Accuracy (RF):", acc_rf)
print("Classification report (RF):")
print(classification_report(yc_test, yc_pred_rf, zero_division=0))
