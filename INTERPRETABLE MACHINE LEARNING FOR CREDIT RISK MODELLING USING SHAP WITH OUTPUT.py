import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import xgboost as xgb

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, roc_auc_score


# ======================================================
# 1. LOAD DATA
# ======================================================
df = pd.read_csv(r"C:\Users\cool\Downloads\credit_risk_dataset.csv")


# ======================================================
# 2. FEATURE ENGINEERING
# ======================================================

# Ensure employment length numeric
df['person_emp_length'] = pd.to_numeric(df['person_emp_length'], errors='coerce')

# New feature: loan to income ratio
df['loan_to_income'] = df['loan_amnt'] / (df['person_income'] + 1)

# Drop missing data in important columns
df = df.dropna(subset=['person_income', 'loan_amnt'])


# ======================================================
# 3. SELECT FEATURES & TARGET
# ======================================================
target = 'loan_status'
X = df.drop(columns=[target])
y = df[target]


# ======================================================
# 4. TRAIN–TEST SPLIT
# ======================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)


# ======================================================
# 5. PREPROCESSING (Categorical + Numeric)
# ======================================================
cat_features = X.select_dtypes(include=['object']).columns.tolist()
num_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

preprocess = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), cat_features),
    ('num', 'passthrough', num_features)
])


# ======================================================
# 6. XGBoost Classifier
# ======================================================
model = xgb.XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=2,  # handle imbalance
    eval_metric="logloss"
)

pipeline = Pipeline([
    ('prep', preprocess),
    ('clf', model)
])

pipeline.fit(X_train, y_train)


# ======================================================
# 7. EVALUATION
# ======================================================
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("AUC ROC:", roc_auc_score(y_test, y_prob))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# ======================================================
# 8. SHAP ANALYSIS
# ======================================================

# TRANSFORM DATA FOR SHAP
X_train_trans = preprocess.transform(X_train)

# GET PROCESSED FEATURE NAMES
feature_names = preprocess.get_feature_names_out()
print("\nFeature Names After Preprocessing:\n", feature_names)

# SHAP EXPLAINER
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_train_trans)


# ======================================================
# 8.1 SHAP SUMMARY PLOT (GLOBAL IMPORTANCE)
# ======================================================
shap.summary_plot(shap_values, X_train_trans, feature_names=feature_names)


# ======================================================
# 8.2 SHAP DEPENDENCE PLOT (Fix for loan_to_income)
# ======================================================
shap.dependence_plot(
    "num__loan_to_income",
    shap_values,
    X_train_trans,
    feature_names=feature_names
)


# ======================================================
# 8.3 LOCAL EXPLANATION (SHAP FORCE PLOT)
# ======================================================
sample_cases = df.sample(3, random_state=42)
X_inst = preprocess.transform(sample_cases.drop(columns=[target], errors='ignore'))

for i in range(len(sample_cases)):
    shap.force_plot(
        explainer.expected_value,
        shap_values[i, :],
        X_inst[i, :],
        feature_names=feature_names,
        matplotlib=True
    )


# ======================================================
# 9. MODEL vs SHAP FEATURE IMPORTANCE
# ======================================================

# XGBoost Feature Importance
model_importance = model.feature_importances_
imp_df = pd.DataFrame({
    "feature": feature_names,
    "model_importance": model_importance
}).sort_values(by="model_importance", ascending=False)

print("\nTop 10 Model Feature Importances:")
print(imp_df.head(10))


# SHAP Importance (mean absolute)
shap_imp = np.abs(shap_values).mean(axis=0)
shap_df = pd.DataFrame({
    "feature": feature_names,
    "shap_importance": shap_imp
}).sort_values(by="shap_importance", ascending=False)

print("\nTop 10 SHAP Feature Importances:")
print(shap_df.head(10))
