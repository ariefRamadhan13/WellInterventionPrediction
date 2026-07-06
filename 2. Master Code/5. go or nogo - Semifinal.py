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

df_clean = df[
    (df["top_interval"].notna()) &
    (df["bot_interval"].notna()) &
    (df["top_interval"] > 0) &
    (df["bot_interval"] > 0) &
    (df["bot_interval"] > df["top_interval"])]
    # (df['Pump Efficiency_before']) > 0
# ]

df = df_clean.copy()
well_name = df["Well"]    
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
    'porosity','perm','water_cut','oil_cut'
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
for col in binary_features:
    print(f"\n{col}")
    print(df[col].value_counts(dropna=False))
print(df['status'].value_counts(dropna=False))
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
    n_estimators=500,
    max_depth=None,
    random_state=42,
    class_weight="balanced",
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

result_df.head(20)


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
pred_label = (proba_success >= 0.6).astype(int)       # threshold default 0.5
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

from sklearn.linear_model import LogisticRegression

logreg = LogisticRegression(
    penalty="l2",
    C=1.0,
    solver="liblinear",
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

clf_lr = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", logreg)
])

clf_lr.fit(X_train, y_train)

y_prob_lr = clf_lr.predict_proba(X_test)[:, 1]
y_pred_lr = (y_prob_lr >= 0.5).astype(int)

print("=== LOGISTIC REGRESSION ===")
print("ROC AUC:", roc_auc_score(y_test, y_prob_lr))
print(classification_report(y_test, y_pred_lr))

from sklearn.ensemble import ExtraTreesClassifier

et = ExtraTreesClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_leaf=5,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42
)

clf_et = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("model", et)
])

clf_et.fit(X_train, y_train)

y_prob_et = clf_et.predict_proba(X_test)[:, 1]
y_pred_et = (y_prob_et >= 0.5).astype(int)

print("=== EXTRA TREES ===")
print("ROC AUC:", roc_auc_score(y_test, y_prob_et))
print(classification_report(y_test, y_pred_et))

from sklearn.metrics import roc_curve, classification_report

y_prob_et = clf_et.predict_proba(X_test)[:, 1]
fpr, tpr, thr = roc_curve(y_test, y_prob_et)
best_thr = thr[(tpr - fpr).argmax()]
print("Best threshold:", best_thr)

y_pred_et_opt = (y_prob_et >= best_thr).astype(int)
print(classification_report(y_test, y_pred_et_opt))
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_curve, roc_auc_score,
    accuracy_score, precision_score, recall_score, f1_score
)

def evaluate_with_threshold(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }

def find_best_threshold(y_true, y_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    youden_j = tpr - fpr
    best_idx = np.argmax(youden_j)
    return thresholds[best_idx]

models = {
    "Random Forest": clf,
    "XGBoost": clf_xgb,
    "Gradient Boosting": clf_gb,
    "Extra Trees": clf_et,
    "Logistic Regression": clf_lr
}

rows = []

for name, model in models.items():
    # pastikan model sudah di-fit
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]

    # ROC AUC
    auc = roc_auc_score(y_test, y_prob)

    # default threshold 0.5
    m_default = evaluate_with_threshold(y_test, y_prob, 0.5)

    # optimal threshold (Youden J)
    best_thr = find_best_threshold(y_test, y_prob)
    m_opt = evaluate_with_threshold(y_test, y_prob, best_thr)

    rows.append({
        "Model": name,
        "ROC_AUC": round(auc, 3),

        "Acc_0.5": round(m_default["accuracy"], 3),
        "Prec_0.5": round(m_default["precision"], 3),
        "Rec_0.5": round(m_default["recall"], 3),
        "F1_0.5": round(m_default["f1"], 3),

        "Best_Threshold": round(best_thr, 3),

        "Acc_opt": round(m_opt["accuracy"], 3),
        "Prec_opt": round(m_opt["precision"], 3),
        "Rec_opt": round(m_opt["recall"], 3),
        "F1_opt": round(m_opt["f1"], 3),
    })

df_threshold_compare = pd.DataFrame(rows).sort_values(
    by="ROC_AUC", ascending=False
)

df_threshold_compare

import pandas as pd
import numpy as np

models = {
    "Random Forest": clf,
    "Gradient Boosting": clf_gb,
    "Extra Trees": clf_et,
    "XGBoost": clf_xgb,
    "Logistic Regression": clf_lr
}

prob_summary = []

for name, model in models.items():
    y_prob = model.predict_proba(X_test)[:, 1]

    prob_summary.append({
        "Model": name,
        "Min": np.min(y_prob),
        "Q1": np.percentile(y_prob, 25),
        "Median": np.median(y_prob),
        "Q3": np.percentile(y_prob, 75),
        "Max": np.max(y_prob)
    })

df_prob_range = pd.DataFrame(prob_summary)
df_prob_range

import seaborn as sns
import matplotlib.pyplot as plt

def plot_prob_distribution(model, model_name):
    y_prob = model.predict_proba(X_test)[:, 1]
    df_plot = pd.DataFrame({
        "Probability": y_prob,
        "Actual": y_test.values
    })

    plt.figure(figsize=(6,4))
    sns.kdeplot(
        data=df_plot,
        x="Probability",
        hue="Actual",
        fill=True,
        common_norm=False,
        alpha=0.4
    )
    plt.title(f"Probability Distribution – {model_name}")
    plt.show()

for name, model in models.items():
    plot_prob_distribution(model, name)

BEST_THR_GB = 0.086

y_prob = clf_gb.predict_proba(X_test)[:, 1]
df_plot = pd.DataFrame({
    "Probability": y_prob,
    "Actual": y_test.values
})

plt.figure(figsize=(6,4))
sns.kdeplot(
    data=df_plot,
    x="Probability",
    hue="Actual",
    fill=True,
    common_norm=False,
    alpha=0.4
)
plt.axvline(BEST_THR_GB, color="red", linestyle="--", label="Optimal Threshold")
plt.legend()
plt.title("Gradient Boosting – Probability Distribution with Optimal Threshold")
plt.show()

### TEST MODEL
import joblib

clf_rf = joblib.load("ml_screening_stimulation.pkl")
BEST_THRESHOLD_RF = 0.568
import pandas as pd
import numpy as np

dt = pd.read_excel(
    "F:/Kuliah/Tugas Akhir/Tugas Akhir/Code/2. Master Code/1. testblind.xlsx"
)

well_name = dt["Well"]
X_new = dt.drop(columns=["Well", "formation"])


from sklearn.metrics import roc_curve

def threshold_youden(model, X_val, y_val):
    """
    Hitung threshold optimal menggunakan Youden's J statistic
    """
    y_prob = model.predict_proba(X_val)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_val, y_prob)
    youden_j = tpr - fpr
    best_thr = thresholds[np.argmax(youden_j)]
    return best_thr

X_val = X_test
y_val = y_test

def confidence_label(p, thr):
    if p >= max(0.75, thr + 0.15):
        return "High"
    elif p >= thr:
        return "Medium"
    else:
        return "Low"

models = {
    "Random Forest": clf,
    "Gradient Boosting": clf_gb,
    "XGBoost": clf_xgb,
    "Extra Trees": clf_et,
    "Logistic Regression": clf_lr
}

results = pd.DataFrame({
    "Well": well_name.values
})

threshold_record = {}

for name, model in models.items():
    # hitung threshold otomatis dari data validasi
    thr = threshold_youden(model, X_val, y_val)
    threshold_record[name] = thr

    # probabilitas blind test
    prob = model.predict_proba(X_new)[:, 1]

    # keputusan
    decision = np.where(prob >= thr, "GO", "NO-GO")

    # confidence
    conf = [confidence_label(p, thr) for p in prob]

    results[f"P_{name}"] = prob
    results[f"Decision_{name}"] = decision
    results[f"Confidence_{name}"] = conf

decision_cols = [c for c in results.columns if c.startswith("Decision_")]

results["GO_Count"] = (results[decision_cols] == "GO").sum(axis=1)
results["NO_GO_Count"] = (results[decision_cols] == "NO-GO").sum(axis=1)

results["Final_Consensus"] = np.where(
    results["GO_Count"] >= 3, "GO",
    np.where(results["NO_GO_Count"] >= 3, "NO-GO", "REVIEW")
)

results_sorted = results.sort_values(
    by=["GO_Count", "P_Random Forest"],
    ascending=False
)

results_sorted.head(20)
results_sorted.to_excel(
    "blind_test_screening_auto_threshold.xlsx",
    index=False
)


results_sorted.head(10).style.format(
    {col: "{:.3f}" for col in results_sorted.columns if col.startswith("P_")}
)


