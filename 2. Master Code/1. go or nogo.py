import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
df = pd.read_excel("F:/Kuliah/Tugas Akhir/Tugas Akhir/Data/7. Data Master.xlsx")

print(df.shape)
df.head()

print(input('Press Enter'))

well_name = df["Well"]          # simpan dulu
X = df.drop(columns=["status", "Well", "formation"])
y = df["status"]
# numerical_features = [
#     'BS&W_before','BFPD_before','BOPD_before','BWPD_before',
#     'MCFD_before','GOR_before',
#     'Tubing Press Low_before','Tubing Press High_before',
#     'PBHP_before','PBHT_before','FLT_before',
#     'ESP Min_before','ESP Max_before','SBHP_before',
#     'Estimated PI_before','Pump Efficiency_before',
#     'top_interval','bot_interval','max_deviation',
#     'md','tvd','porosity','perm'
# ]

numerical_features = [
    'BS&W_before','BFPD_before','BOPD_before','BWPD_before',
    'MCFD_before','GOR_before',
    'Tubing Press Low_before','Tubing Press High_before',
    'PBHP_before','PBHT_before','FLT_before',
    'ESP Min_before','ESP Max_before','SBHP_before',
    'Estimated PI_before','Pump Efficiency_before',
    'top_interval','bot_interval','max_deviation','md',
    'porosity','perm'
]
binary_features = [
    'area_north','area_central','area_south',
    'prob_sand','prob_corrosive','prob_low_reservoir_pressure',
    'prob_scale','prob_low_influx','prob_gas',
    'drive_swd','drive_sgd','drive_wd','drive_gcd','drive_wwd', 'formation_TA', 'formation_BR'
]
categorical_features = [
    'tubing_id'
]

# cat_features = [
#     'formation',
#     'tubing_id'
# ]
for col in binary_features:
    print(f"\n{col}")
    print(df[col].value_counts(dropna=False))
zero_check = []

for col in numerical_features:
    zero_count = (df[col] == 0).sum()
    nan_count = df[col].isna().sum()
    total = len(df)

    zero_check.append({
        "feature": col,
        "zero_count": zero_count,
        "zero_pct": zero_count / total * 100,
        "nan_count": nan_count,
        "nan_pct": nan_count / total * 100
    })

zero_df = pd.DataFrame(zero_check).sort_values("zero_pct", ascending=False)
zero_df

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("bin", "passthrough", binary_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=8,
    random_state=42,
    class_weight="balanced"
)
clf = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", model)
])
X_train, X_test, y_train, y_test, well_train, well_test = train_test_split(
    X, y, well_name,
    test_size=0.2,
    random_state=42,
    stratify=y
)
for col in X.columns:
    types = X[col].apply(type).unique()
    if len(types) > 1:
        print(col, types)
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:, 1]

result_df = pd.DataFrame({
    "Well": well_test.values,
    "Actual": y_test.values,
    "Prediction": y_pred,
    "Probability": y_prob
})

result_df.head(10)


print("Classification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("ROC AUC:", roc_auc_score(y_test, y_prob))
feature_names = (
    numerical_features +
    binary_features +
    list(
        clf.named_steps["preprocess"]
        .named_transformers_["cat"]
        .named_steps["onehot"]
        .get_feature_names_out(categorical_features)
    )
)

importances = clf.named_steps["model"].feature_importances_

fi = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

fi.head(15)

import joblib
joblib.dump(clf, "ml_screening_stimulation.pkl")
xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42
)
clf_xgb = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", xgb_model)
])

clf_xgb.fit(X_train, y_train)

y_pred_xgb = clf_xgb.predict(X_test)
y_prob_xgb = clf_xgb.predict_proba(X_test)[:, 1]

print("=== XGBOOST RESULTS ===")
print("Classification Report:")
print(classification_report(y_test, y_pred_xgb))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_xgb))

print("ROC AUC:", roc_auc_score(y_test, y_prob_xgb))

importances_xgb = clf_xgb.named_steps["model"].feature_importances_

fi_xgb = pd.DataFrame({
    "feature": feature_names,
    "importance": importances_xgb
}).sort_values(by="importance", ascending=False)

fi_xgb.head(15)

joblib.dump(clf_xgb, "ml_screening_stimulation_xgb.pkl")
gb_model = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)
clf_gb = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", gb_model)
])
clf_gb.fit(X_train, y_train)
y_pred_gb = clf_gb.predict(X_test)
y_prob_gb = clf_gb.predict_proba(X_test)[:, 1]

print("=== GRADIENT BOOSTING RESULTS ===")
print("Classification Report:")
print(classification_report(y_test, y_pred_gb))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_gb))

print("ROC AUC:", roc_auc_score(y_test, y_prob_gb))
importances_gb = clf_gb.named_steps["model"].feature_importances_

fi_gb = pd.DataFrame({
    "feature": feature_names,
    "importance": importances_gb
}).sort_values(by="importance", ascending=False)

fi_gb.head(15)
joblib.dump(clf_gb, "ml_screening_stimulation_gb.pkl")
from sklearn.model_selection import StratifiedKFold, cross_validate

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

cv_results = cross_validate(
    clf, 
    X,
    y,
    cv=cv,
    scoring=scoring,
    return_train_score=False
)

for metric in scoring:
    scores = cv_results[f"test_{metric}"]
    print(f"{metric}: {scores.mean():.3f} ± {scores.std():.3f}")

models = {
    "Random Forest": clf,
    "XGBoost": clf_xgb,
    "Gradient Boosting": clf_gb
}

for name, model in models.items():
    cv_results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring="roc_auc"
    )
    print(f"{name} ROC AUC: {cv_results['test_score'].mean():.3f}")

import shap

xgb_model = clf_xgb.named_steps["model"]
X_transformed = clf_xgb.named_steps["preprocess"].transform(X_train)
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_transformed)
shap.summary_plot(shap_values, X_transformed, feature_names=feature_names)

i = 0  # index sumur
shap.initjs()
shap.force_plot(
    explainer.expected_value,
    shap_values[i],
    X_transformed[i],
    feature_names=feature_names
)

proba_success = clf_xgb.predict_proba(X_test)[:, 1]   # P(status=1)
pred_label = (proba_success >= 0.5).astype(int)       # threshold default 0.5
result = pd.DataFrame({
    "Well": well_test.values,
    "P_success": proba_success,
    "Pred": pred_label,
    "Actual": y_test.values
}).sort_values("P_success", ascending=False)

bins = [0, 0.55, 0.75, 1.0]
labels = ["Low", "Medium", "High"]

# threshold = 0.6
# result["Pred_thr"] = (result["P_success"] >= threshold).astype(int)

result["Confidence"] = pd.cut(result["P_success"], bins=bins, labels=labels, include_lowest=True)

result.head(40)
import pandas as pd
from sklearn.model_selection import cross_validate

models = {
    "Random Forest": clf,
    "XGBoost": clf_xgb,
    "Gradient Boosting": clf_gb
}

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

rows = []
for name, model in models.items():
    cv_res = cross_validate(
        model, X, y,
        cv=cv,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1
    )
    row = {"Model": name}
    for m in scoring.keys():
        scores = cv_res[f"test_{m}"]
        row[m] = f"{scores.mean():.3f} ± {scores.std():.3f}"
    rows.append(row)

df_compare = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
df_compare
