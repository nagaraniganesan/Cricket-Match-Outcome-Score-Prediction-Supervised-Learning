Cricket Match Outcome & Score Prediction – Supervised Learning

1. Project Overview
2. 
This project applies supervised learning techniques to women’s international cricket match records to:

Predict the final high score in a match (regression).

Predict the winning team (classification).

The pipeline includes data cleaning, feature engineering, model training, 
and evaluation, implemented in a single Python script.

2. Dataset
Raw data file: match_records.csv

Processed data file: match_records_processed_final.csv (output from preprocessing step).

Each row represents a match with information such as:

Teams (team1, team2, winningteam)

Venue and country (venuestadium, venuecity, venuecountry)

Match context (matchtype, tosswinner, tossdecision, result, DLSinvolved)

Scores and wickets (1stscore, 1stwkts, 2ndscore, 2ndwkts, highscore)

Bowling performance (bestbowlingfigure, parsed into bestbowlwkts, bestbowlruns)

The script first drops rows with missing critical fields like winningteam 
and 1stscore, then converts date to a proper datetime column.

3. Methods

All logic is in supervised_learning.py.

3.1 Preprocessing and Feature Engineering
Handles missing numeric data using SimpleImputer (constant fill for numeric columns).

Scales numeric features (1stscore, 1stwkts, 2ndscore, 2ndwkts, 
highscore, bestbowlwkts, bestbowlruns) with StandardScaler.


Imputes categorical variables with most-frequent values and encodes them using OrdinalEncoder.


Parses bestbowlingfigure (e.g., "4--46") into separate wickets and runs columns.


Drops the original bestbowlingfigure column after parsing and 
saves the final processed dataset as match_records_processed_final.csv.

3.2 Regression Task – Predicting High Score
Target: highscore.


Features: all processed columns except highscore, with datetime columns removed before training.

Models used:

Linear Regression

RandomForestRegressor (200 trees)

Evaluation metrics:

RMSE (root mean squared error)

R² score

The script prints RMSE and R² for both models to compare performance.

3.3 Classification Task – Predicting Winning Team

Target: winningteam.

Features: all processed columns except highscore and winningteam, 
again dropping datetime columns.

Models used:

Logistic Regression (max_iter=1000)

RandomForestClassifier (200 trees)

Evaluation metrics:

Accuracy score

Classification report (precision, recall, F1-score) for each team.

The script prints accuracy and detailed classification reports for both classifiers.

Outputs:

Cleaned and encoded data saved as match_records_processed_final.csv.

Printed summary of missing values, unique values, and key distributions.

Printed regression metrics (RMSE, R²) and classification metrics (accuracy, classification reports).

5. Learning Objectives
This assignment demonstrates:

Handling real-world sports data with missing values and mixed data types.

Building supervised learning pipelines for:

Regression (predicting match high scores).

Classification (predicting winning team).

Comparing linear models vs. ensemble tree-based models for both tasks using standard metrics.

