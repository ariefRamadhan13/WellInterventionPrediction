import pandas as pd
import numpy as np
import joblib
import os
import shap
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, 
    ExtraTreesClassifier, VotingClassifier, StackingClassifier, AdaBoostClassifier
)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.feature_selection import SelectFromModel

try:
    from lightgbm import LGBMClassifier
except Exception:
    LGBMClassifier = None

try:
    from imblearn.ensemble import EasyEnsembleClassifier
except Exception:
    class EasyEnsembleClassifier(BaseEstimator, ClassifierMixin):
        """Fallback EasyEnsemble-style classifier when imbalanced-learn is unavailable."""

        def __init__(self, n_estimators=10, random_state=42):
            self.n_estimators = n_estimators
            self.random_state = random_state

        def fit(self, X, y):
            X = np.asarray(X)
            y = np.asarray(y)
            classes, counts = np.unique(y, return_counts=True)
            if len(classes) != 2:
                raise ValueError("EasyEnsembleClassifier fallback only supports binary classification.")

            self.classes_ = classes
            minority_class = classes[np.argmin(counts)]
            majority_class = classes[np.argmax(counts)]
            minority_idx = np.where(y == minority_class)[0]
            majority_idx = np.where(y == majority_class)[0]
            minority_size = len(minority_idx)

            self.estimators_ = []
            rng = np.random.RandomState(self.random_state)

            for i in range(self.n_estimators):
                chosen_majority = rng.choice(majority_idx, size=minority_size, replace=False)
                subset_idx = np.concatenate([minority_idx, chosen_majority])
                subset_rng = np.random.RandomState(self.random_state + i)
                subset_rng.shuffle(subset_idx)

                X_subset = X[subset_idx]
                y_subset = y[subset_idx]

                estimator = AdaBoostClassifier(
                    estimator=DecisionTreeClassifier(max_depth=1, random_state=self.random_state + i),
                    n_estimators=50,
                    random_state=self.random_state + i,
                )
                estimator.fit(X_subset, y_subset)
                self.estimators_.append(estimator)

            return self

        def predict_proba(self, X):
            X = np.asarray(X)
            probas = np.mean([est.predict_proba(X) for est in self.estimators_], axis=0)
            return probas

        def predict(self, X):
            proba = self.predict_proba(X)
            return self.classes_[np.argmax(proba, axis=1)]

class WellTrainer:
    """
    Kelas untuk menangani alur kerja Machine Learning:
    EDA, Pelatihan, Validasi Silang (K-Fold), dan Interpretasi (SHAP).
    """
    def __init__(self):
        self.df = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.best_thresholds = {}
        self.selected_features = [] # List fitur yang aktif
        self.preprocessor = None
        
        # Definisi fitur berdasarkan notebook
        self.numerical_features = [
            'BS&W_before','BFPD_before','BOPD_before','BWPD_before',
            'MCFD_before','GOR_before',
            'Tubing Press Low_before','Tubing Press High_before',
            'PBHP_before','PBHT_before','FLT_before',
            'ESP Min_before','ESP Max_before','SBHP_before',
            'Estimated PI_before','Pump Efficiency_before',
            'top_interval','bot_interval','max_deviation','md',
            'porosity','perm','water_cut','oil_cut','deltaPres','rate_PI',
            'rateNorm','net_pay','flow_risk','problem_risk','espcurrent_interval','esp_stress'
        ]
        self.binary_features = [
            'area_north','area_central','area_south',
            'prob_sand','prob_corrosive','prob_low_reservoir_pressure',
            'prob_scale','prob_low_influx','prob_gas',
            'drive_swd','drive_sgd','drive_wd','drive_gcd','drive_wwd', 
            'formation_TA', 'formation_BR'
        ]
        self.categorical_features = ['tubing_id']

    def load_data(self, filepath):
        """Memuat data dari file Excel."""
        self.df = pd.read_excel(filepath)
        return self.df

    def run_eda(self):
        """Menjalankan EDA dasar dan pembersihan data."""
        if self.df is None:
            return None
        
        # Statistik sebelum pembersihan
        initial_rows = len(self.df)
        
        # Logika pembersihan dari notebook
        self.df = self.df[
            (self.df["top_interval"].notna()) &
            (self.df["bot_interval"].notna()) &
            (self.df["top_interval"] > 0) &
            (self.df["bot_interval"] > 0) &
            (self.df["bot_interval"] > self.df["top_interval"]) &
            (self.df['Pump Efficiency_before'] > 0)
        ].copy()
        
        final_rows = len(self.df)
        removed_rows = initial_rows - final_rows
        
        # Deskripsi statistik
        desc_stats = self.df.describe().transpose()
        
        return {
            "initial_rows": initial_rows,
            "final_rows": final_rows,
            "removed_rows": removed_rows,
            "stats": desc_stats
        }

    def prepare_pipeline(self):
        """Menyiapkan preprocessor pipeline dengan RobustScaler untuk menangani outlier."""
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', RobustScaler()) # Mengganti StandardScaler untuk handling outlier lapangan
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        # Filter fitur berdasarkan seleksi user/otomatis
        num_to_use = [f for f in self.numerical_features if f in self.selected_features]
        bin_to_use = [f for f in self.binary_features if f in self.selected_features]
        cat_to_use = [f for f in self.categorical_features if f in self.selected_features]

        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, num_to_use),
                ('bin', 'passthrough', bin_to_use),
                ('cat', categorical_transformer, cat_to_use)
            ]
        )

    def get_auto_features(self, top_n=20):
        """Mendeteksi fitur terbaik menggunakan Random Forest Importance."""
        # Gunakan pipeline sementara
        self.selected_features = self.numerical_features + self.binary_features + self.categorical_features
        self.prepare_pipeline()
        
        X = self.df.drop(columns=[c for c in ["status", "Well", "formation"] if c in self.df.columns])
        y = self.df["status"]
        
        # Fit model cepat untuk melihat importance
        X_proc = self.preprocessor.fit_transform(X, y)
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X_proc, y)
        
        # Mapping back feature names
        try:
            feat_names = self.preprocessor.get_feature_names_out()
        except:
            feat_names = [f"f{i}" for i in range(X_proc.shape[1])]
            
        importances = pd.Series(rf.feature_importances_, index=feat_names).sort_values(ascending=False)
        top_preprocessed = importances.head(top_n).index.tolist()
        
        # Balikkan ke nama fitur asli (raw)
        final_selection = []
        for raw in (self.numerical_features + self.binary_features + self.categorical_features):
            # Cek apakah ada di top_preprocessed (handle one-hot prefix)
            if any(raw in p for p in top_preprocessed):
                final_selection.append(raw)
                
        return final_selection

    def train_all_models(self, test_size=0.2, random_state=42, optimize_threshold=False, use_tuning=False, use_consensus=False):
        """Melatih model dengan opsi Tuning dan Konsensus."""
        if not self.selected_features:
            self.selected_features = self.numerical_features + self.binary_features + self.categorical_features
            
        self.prepare_pipeline()
        self.best_thresholds = {}
        
        # Pastikan semua fitur yang diminta model ada di data, meski sebagian
        # kolom turunan belum tersedia di file master.
        for col in self.selected_features:
            if col not in self.df.columns:
                self.df[col] = 0

        # Hanya gunakan fitur yang dipilih
        X_raw = self.df[self.selected_features]
        y_raw = self.df["status"]
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X_raw, y_raw, test_size=test_size, random_state=random_state, stratify=y_raw
        )
        
        # Definisi model dari notebook (Hasil Tuning)
        lgbm_model = LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1
        ) if LGBMClassifier is not None else GradientBoostingClassifier(
            n_estimators=250, learning_rate=0.05, max_depth=3, random_state=42
        )

        stacking_model = StackingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(
                    n_estimators=200, max_depth=None, min_samples_leaf=2,
                    min_samples_split=4, max_features=0.5463, random_state=42, class_weight="balanced"
                )),
                ("xgb", XGBClassifier(
                    n_estimators=484, max_depth=7, learning_rate=0.06344467571154623,
                    gamma=0.4883518188026934, subsample=0.7683805487625824, min_child_weight=1,
                    colsample_bytree=0.7973035063015821, objective="binary:logistic",
                    eval_metric="logloss", random_state=42
                )),
                ("lgbm", lgbm_model),
            ],
            final_estimator=LogisticRegression(
                penalty="l2", C=0.4, solver="lbfgs", class_weight="balanced",
                max_iter=1000, random_state=42
            ),
            stack_method="predict_proba",
            passthrough=False,
            n_jobs=1
        )

        model_defs = {
            "Random Forest": RandomForestClassifier(
                n_estimators=200, max_depth=None, min_samples_leaf=2, 
                min_samples_split=4, max_features=0.5463, random_state=42, class_weight="balanced"
            ),
            "XGBoost": XGBClassifier(
                n_estimators=484, max_depth=7, learning_rate=0.06344467571154623,
                gamma=0.4883518188026934, subsample=0.7683805487625824, min_child_weight=1,
                colsample_bytree=0.7973035063015821, objective="binary:logistic",
                eval_metric="logloss", random_state=42
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=185, learning_rate=0.09258950763113864, max_depth=6,
                subsample=0.7427697866193096, min_samples_split=2, min_samples_leaf=4, random_state=42
            ),
            "Logistic Regression": LogisticRegression(
                penalty="l2", C=0.4, solver="lbfgs", class_weight="balanced", 
                max_iter=1000, random_state=42
            ),
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=425, max_depth=10, min_samples_split=15, 
                min_samples_leaf=4, max_features=None, bootstrap=False, 
                class_weight="balanced", random_state=42
            ),
            "LightGBM": lgbm_model,
            "Stacking Classifier": stacking_model,
            "Easy Ensemble": EasyEnsembleClassifier(
                n_estimators=10,
                random_state=42
            ),
            "CatBoost": CatBoostClassifier(
                iterations=500, learning_rate=0.05, depth=6, 
                verbose=False, random_state=42, auto_class_weights='Balanced'
            )
        }
        
        results = {}
        
        for name, model in model_defs.items():
            # Terapkan Tuning jika aktif
            final_model = model
            if use_tuning:
                final_model = self.run_tuning(name, model)
                
            clf = Pipeline(steps=[('preprocess', self.preprocessor), ('model', final_model)])
            clf.fit(self.X_train, self.y_train)
            self.models[name] = clf
            
            # (evaluasi seperti sebelumnya...)
            y_prob = clf.predict_proba(self.X_test)[:, 1]
            # ...
            # Baseline evaluation at default threshold 0.5
            default_threshold = 0.5
            y_pred_default = (y_prob >= default_threshold).astype(int)
            report_default = classification_report(self.y_test, y_pred_default, output_dict=True)

            # Optimasi Threshold jika diminta
            current_threshold = 0.5
            if optimize_threshold:
                fpr, tpr, thresholds = roc_curve(self.y_test, y_prob)
                # Cari threshold yang memaksimalkan Youden's J statistic (tpr - fpr)
                idx = np.argmax(tpr - fpr)
                current_threshold = float(thresholds[idx])
            
            self.best_thresholds[name] = current_threshold
            
            y_pred = (y_prob >= current_threshold).astype(int)
            
            report = classification_report(self.y_test, y_pred, output_dict=True)
            auc = roc_auc_score(self.y_test, y_prob)
            
            # Simpan data evaluasi untuk visualisasi tab baru
            cm = confusion_matrix(self.y_test, y_pred)
            fpr, tpr, _ = roc_curve(self.y_test, y_prob)
            # Calibration curve & Brier score
            try:
                prob_true, prob_pred = calibration_curve(self.y_test, y_prob, n_bins=10)
                brier = float(brier_score_loss(self.y_test, y_prob))
            except Exception:
                prob_true, prob_pred, brier = [], [], 0.0

            # Feature importances (if applicable)
            feat_importances = []
            try:
                feature_names = clf.named_steps['preprocess'].get_feature_names_out()
            except Exception:
                feature_names = [f"f{i}" for i in range(self.X_test.shape[1])]

            try:
                mdl = clf.named_steps['model']
                if hasattr(mdl, 'feature_importances_'):
                    imps = mdl.feature_importances_
                    feat_importances = list(zip(feature_names, imps))
                    feat_importances = sorted(feat_importances, key=lambda x: x[1], reverse=True)
                elif hasattr(mdl, 'coef_'):
                    coefs = np.ravel(mdl.coef_)
                    feat_importances = list(zip(feature_names, np.abs(coefs)))
                    feat_importances = sorted(feat_importances, key=lambda x: x[1], reverse=True)
            except Exception:
                feat_importances = []
            
            results[name] = {
                "accuracy": report["accuracy"],
                "precision": report["weighted avg"]["precision"],
                "recall": report["weighted avg"]["recall"],
                "f1-score": report["weighted avg"]["f1-score"],
                "accuracy_default": report_default["accuracy"],
                "precision_default": report_default["weighted avg"]["precision"],
                "recall_default": report_default["weighted avg"]["recall"],
                "f1-score_default": report_default["weighted avg"]["f1-score"],
                "auc": auc,
                "best_threshold": current_threshold,
                "default_threshold": default_threshold,
                "report_text": classification_report(self.y_test, y_pred),
                "confusion_matrix": cm.tolist(), # Convert to list for serialization if needed
                "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
                "calibration": {"prob_true": prob_true.tolist() if hasattr(prob_true, 'tolist') else prob_true, "prob_pred": prob_pred.tolist() if hasattr(prob_pred, 'tolist') else prob_pred, "brier": brier},
                "feature_importances": feat_importances,
                "classification_report": report # dict version
            }
            
        return results

    def run_tuning(self, model_name, model_obj):
        """Menjalankan automated tuning untuk model tertentu."""
        print(f"DEBUG: Tuning {model_name}...")
        
        # Pre-process data untuk tuning agar cepat
        X_train_proc = self.preprocessor.fit_transform(self.X_train, self.y_train)
        
        param_grids = {
            "Random Forest": {
                'n_estimators': [100, 200, 300, 400, 500],
                'max_depth': [None, 10, 15, 20, 25, 30],
                'min_samples_split': [2, 4, 5, 8, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2', 0.5, 0.7]
            },
            "XGBoost": {
                'n_estimators': [100, 300, 500, 700],
                'learning_rate': [0.005, 0.01, 0.05, 0.1, 0.2],
                'max_depth': [3, 4, 5, 6, 7, 8, 9],
                'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
                'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
                'gamma': [0, 0.1, 0.2, 0.5]
            },
            "Gradient Boosting": {
                'n_estimators': [100, 200, 300, 500],
                'learning_rate': [0.01, 0.05, 0.1, 0.2],
                'max_depth': [3, 4, 5, 6, 7],
                'subsample': [0.7, 0.8, 0.9, 1.0]
            },
            "Extra Trees": {
                'n_estimators': [100, 200, 400, 600],
                'max_depth': [10, 15, 20, 30, None],
                'min_samples_split': [2, 5, 10, 15, 20],
                'min_samples_leaf': [1, 2, 4]
            },
            "Logistic Regression": {
                'C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
                'penalty': ['l2']
            },
        }
        
        if model_name not in param_grids:
            return model_obj
            
        grid = param_grids[model_name]
        # Hitung total kombinasi agar n_iter tidak melebihinya
        total_combos = 1
        for v in grid.values():
            total_combos *= len(v)
            
        # Meningkatkan kedalaman pencarian untuk akurasi lebih baik
        n_iter_to_use = min(30, total_combos)
        
        search = RandomizedSearchCV(
            model_obj, param_distributions=grid,
            n_iter=n_iter_to_use, cv=5, random_state=42, n_jobs=-1, scoring='roc_auc'
        )
        search.fit(X_train_proc, self.y_train)
        return search.best_estimator_

    def run_cross_validation(self, n_splits=5):
        """Menjalankan K-Fold Cross Validation menggunakan fitur terpilih."""
        cv_results = {}
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        X_raw = self.df[self.selected_features]
        y_raw = self.df["status"]
        
        scoring = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        
        for name, clf in self.models.items():
            scores = cross_validate(clf, X_raw, y_raw, cv=skf, scoring=scoring)
            cv_results[name] = {
                "accuracy": scores['test_accuracy'].mean(),
                "precision": scores['test_precision'].mean(),
                "recall": scores['test_recall'].mean(),
                "f1": scores['test_f1'].mean(),
                "auc": scores['test_roc_auc'].mean()
            }
        return cv_results

    def get_shap_explainer(self, model_name):
        """Menghasilkan plot SHAP untuk model tertentu."""
        clf = self.models[model_name]
        model = clf.named_steps['model']
        
        # Gunakan sampel data jika terlalu besar untuk SHAP (agar cepat)
        X_test_prepared = self.X_test
        if len(X_test_prepared) > 100:
            X_test_prepared = X_test_prepared.sample(100, random_state=42)
            
        X_encoded = clf.named_steps['preprocess'].transform(X_test_prepared)
        
        # Pastikan format dense
        if hasattr(X_encoded, "toarray"):
            X_encoded = X_encoded.toarray()
            
        # Ambil nama fitur
        try:
            feature_names = clf.named_steps['preprocess'].get_feature_names_out()
        except:
            feature_names = [f"f{i}" for i in range(X_encoded.shape[1])]

        # Explainer
        if model_name in ["Logistic Regression"]:
            explainer = shap.LinearExplainer(model, X_encoded)
            shap_values = explainer.shap_values(X_encoded)
        elif model_name in ["Stacking Classifier", "Easy Ensemble"]:
            background_size = min(20, len(X_encoded))
            background = X_encoded[:background_size]
            explainer = shap.KernelExplainer(model.predict_proba, background)
            shap_values = explainer.shap_values(X_encoded, nsamples=100)
        elif model_name in ["CatBoost"]:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_encoded)
        else:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_encoded)
            
        # Handling binary classification output format
        if isinstance(shap_values, list) and len(shap_values) == 2:
            shap_values = shap_values[1]
        elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
            shap_values = shap_values[:, :, 1]
            
        return shap_values, X_encoded, feature_names

class WellPredictor:
    """Kelas untuk melakukan prediksi pada data baru (Blind Test)."""
    def __init__(self, models_dict=None, thresholds_dict=None, selected_features=None):
        self.models = models_dict or {}
        self.thresholds = thresholds_dict or {}
        self.selected_features = selected_features or []

    def _required_input_columns(self, clf):
        """Ambil kolom raw yang dibutuhkan preprocessor pipeline."""
        preprocessor = clf.named_steps.get("preprocess")
        if preprocessor is None:
            return []

        required_cols = []
        for _, _, cols in preprocessor.transformers:
            if cols is None or cols == "drop":
                continue
            if isinstance(cols, str):
                required_cols.append(cols)
            else:
                required_cols.extend(list(cols))
        return required_cols

    def _prepare_input_frame(self, df, clf):
        """Pastikan input punya semua kolom yang dibutuhkan pipeline model."""
        X = df.copy()
        required_cols = self._required_input_columns(clf)

        for col in required_cols:
            if col not in X.columns:
                X[col] = "" if col == "tubing_id" else 0

        if required_cols:
            return X[required_cols]
        return X

    def predict_consensus_matrix(self, df, selected_models=None, majority_threshold=None):
        """Menghasilkan Matriks Konsensus dengan probabilitas dan voting."""
        well_names = df["Well"].tolist() if "Well" in df.columns else [f"Well_{i}" for i in range(len(df))]
        
        # Bersihkan data (tetap pakai fitur terpilih)
        if self.selected_features:
            X = df[self.selected_features]
        else:
            X = df.drop(columns=[c for c in ["status", "Well", "formation"] if c in df.columns])
            
        # Determine which models to include: prefer selected_models if provided
        available_models = [n for n in self.models.keys()]
        if selected_models:
            model_names = [m for m in selected_models if m in available_models]
        else:
            model_names = available_models

        res_dict = {"Well": well_names}
        go_counts = np.zeros(len(df))

        for name in model_names:
            clf = self.models.get(name)
            if clf is None:
                continue
            X = self._prepare_input_frame(df, clf)
            thr = self.thresholds.get(name, 0.5)
            probs = clf.predict_proba(X)[:, 1].round(3)
            res_dict[name] = probs
            is_go = (probs >= thr)
            go_counts += is_go.astype(int)

        # Majority threshold default: more than half
        if majority_threshold is None:
            majority_threshold = max(1, int(np.floor(len(model_names) / 2.0) + 1))

        res_dict["Consensus"] = ["GO" if g >= majority_threshold else "NO-GO" for g in go_counts]
        return pd.DataFrame(res_dict)

    def predict_blind(self, df, model_name):
        """Prediksi data baru menggunakan model tunggal."""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} tidak ditemukan.")
            
        clf = self.models[model_name]
        threshold = self.thresholds.get(model_name, 0.5)
        well_names = df["Well"].tolist() if "Well" in df.columns else [f"Well_{i}" for i in range(len(df))]

        X = self._prepare_input_frame(df, clf)
        
        probs = clf.predict_proba(X)[:, 1]
        preds = (probs >= threshold).astype(int)
        
        results = pd.DataFrame({
            "Well": well_names,
            "Prediksi": ["GO" if p == 1 else "NO-GO" for p in preds],
            "Probabilitas (%)": (probs * 100).round(2),
            "Threshold": [round(threshold, 4)] * len(preds)
        })
        
        return results
