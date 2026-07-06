import sys
from pathlib import Path
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_pdf import PdfPages
import seaborn as sns
from PyQt6.QtGui import QPixmap, QGuiApplication
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QPushButton, QFileDialog, QLabel, QTableWidget, QTableWidgetItem, 
    QTabWidget, QGroupBox, QSpinBox, QDoubleSpinBox, QProgressBar, 
    QComboBox, QTextEdit, QHeaderView, QSplitter, QRadioButton,
    QStackedWidget, QScrollArea, QFormLayout, QCheckBox, 
    QListWidget, QListWidgetItem, QMenu
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from predictor import WellTrainer, WellPredictor
import styles


class PlotCanvas(FigureCanvas):
    """Matplotlib canvas with right-click actions for copy and save."""

    def __init__(self, figure, parent=None):
        super().__init__(figure)
        if parent is not None:
            self.setParent(parent)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.DefaultContextMenu)

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        copy_action = menu.addAction("Copy Image")
        save_action = menu.addAction("Save Image As...")
        action = menu.exec(event.globalPos())

        if action == copy_action:
            self.copy_image_to_clipboard()
        elif action == save_action:
            self.save_image_as()

    def copy_image_to_clipboard(self):
        pixmap = self.grab()
        QGuiApplication.clipboard().setPixmap(pixmap)

    def save_image_as(self):
        default_name = "plot.png"
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Image",
            default_name,
            "PNG Files (*.png);;PDF Files (*.pdf);;SVG Files (*.svg)",
        )
        if save_path:
            self.figure.savefig(save_path, dpi=300, bbox_inches="tight")

class TrainingWorker(QThread):
    """Thread latar belakang untuk melatih model agar UI tidak membeku."""
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, trainer, test_size, optimize_threshold=False, use_tuning=False, use_consensus=False):
        super().__init__()
        self.trainer = trainer
        self.test_size = test_size
        self.optimize_threshold = optimize_threshold
        self.use_tuning = use_tuning
        self.use_consensus = use_consensus

    def run(self):
        try:
            results = self.trainer.train_all_models(
                test_size=self.test_size, 
                optimize_threshold=self.optimize_threshold,
                use_tuning=self.use_tuning,
                use_consensus=self.use_consensus
            )
            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))

class ValidasiWorker(QThread):
    """Thread latar belakang untuk K-Fold Validation."""
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, trainer, n_splits):
        super().__init__()
        self.trainer = trainer
        self.n_splits = n_splits

    def run(self):
        try:
            results = self.trainer.run_cross_validation(n_splits=self.n_splits)
            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Well Intervention Prediction System (Tugas Akhir)")
        self.resize(1200, 850)
        self.setStyleSheet(styles.get_stylesheet())
        
        self.trainer = WellTrainer()
        self.training_results = None
        self.kfold_results = None
        # Mode user: 'engineer' or 'datascientist'
        self.user_mode = "engineer"
        self.base_dir = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
        self.assets_dir = self.base_dir / "assets"
        
        self.init_ui()

    def load_logo(self, filename: str, size: tuple[int, int]) -> QLabel:
        """Load logo dari folder assets dan beri fallback jika file belum ada."""
        label = QLabel()
        label.setFixedSize(*size)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet("background: transparent;")

        # Support both the dedicated assets folder and the same directory as main_gui.py.
        candidate_paths = [
            self.assets_dir / filename,
            self.base_dir / filename,
        ]
        for logo_path in candidate_paths:
            if not logo_path.exists():
                continue
            pixmap = QPixmap(str(logo_path))
            if pixmap.isNull():
                continue
            label.setPixmap(
                pixmap.scaled(
                    size[0],
                    size[1],
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
            return label

        label.setText(filename)
        label.setObjectName("logo_placeholder")
        return label

    def init_ui(self):
        central_widget = QWidget()
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(2)
        
        top_panel = QWidget()
        top_layout = QVBoxLayout(top_panel)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(0)

        # Header Aplikasi
        header_row = QHBoxLayout()
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(0)

        header = QLabel("Dashboard Machine Learning - Penentuan Go / No-Go")
        header.setObjectName("header")
        header_row.addWidget(header)

        header_row.addStretch()

        logo_wrapper = QHBoxLayout()
        logo_wrapper.setSpacing(4)

        identity_box = QLabel("Arief Ramadhan | 12222122")
        identity_box.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        identity_box.setStyleSheet("font-weight: bold; color: #303133; font-size: 11px;")
        logo_wrapper.addWidget(identity_box)
        logo_wrapper.addWidget(self.load_logo("itb_logo.png", (48, 48)))
        logo_wrapper.addWidget(self.load_logo("oses.png", (48, 48)))
        header_row.addLayout(logo_wrapper)

        top_layout.addLayout(header_row)
        # Metadata bar: best model on the left, mode selector on the right.
        meta_bar = QHBoxLayout()
        meta_bar.setContentsMargins(0, 0, 0, 0)
        meta_bar.setSpacing(4)
        self.lbl_kpi_best_model = QLabel("   Best Model: -")
        self.lbl_kpi_best_auc = QLabel("Best AUC: -")
        self.lbl_kpi_last_run = QLabel("Last Run: -")
        meta_left = QHBoxLayout()
        meta_left.setSpacing(8)
        meta_left.addWidget(self.lbl_kpi_best_model)
        meta_left.addWidget(self.lbl_kpi_best_auc)
        meta_left.addWidget(self.lbl_kpi_last_run)
        meta_left.addStretch()
        meta_bar.addLayout(meta_left, 1)

        mode_bar = QHBoxLayout()
        mode_bar.addStretch()
        mode_bar.addWidget(QLabel("Mode Pengguna:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["Engineer", "Data Scientist"])
        self.combo_mode.setCurrentText("Engineer")
        self.combo_mode.currentTextChanged.connect(self.on_mode_changed)
        mode_bar.addWidget(self.combo_mode)
        meta_bar.addLayout(mode_bar)
        top_layout.addLayout(meta_bar)
        
        self.tabs = QTabWidget()
        
        # Integrasi Tab
        self.init_eda_tab()
        # Tab khusus untuk Data Scientist: statistik & distribusi per-parameter
        self.init_param_stats_tab()
        self.init_train_tab()
        self.init_eval_tab()
        self.init_compare_tab()
        self.init_insight_tab()
        self.init_predict_tab()
        
        top_splitter = QSplitter(Qt.Orientation.Vertical)
        top_splitter.setChildrenCollapsible(False)
        top_splitter.setHandleWidth(6)
        top_splitter.addWidget(top_panel)
        top_splitter.addWidget(self.tabs)
        top_splitter.setStretchFactor(0, 0)
        top_splitter.setStretchFactor(1, 1)
        top_splitter.setSizes([78, 772])

        main_layout.addWidget(top_splitter)
        self.setCentralWidget(central_widget)
        # Apply initial mode visibility
        self.update_mode_view()
        
        # Progress Bar Global (Sembunyi by default)
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        main_layout.addWidget(self.progress_bar)

    # ------------- Feature name prettify helpers -------------
    def prettify_feature_name(self, name: str) -> str:
        """Return a shorter, user-friendly feature label from an encoded name.

        Heuristic rules:
        - remove common prefixes like 'num', 'str', 'is'
        - remove common suffixes like 'before', 'after', 'max', 'min'
        - replace underscores with spaces and Title-case tokens (keep ALL-CAPS tokens)
        """
        if not isinstance(name, str):
            return str(name)
        s = name.replace('__', '_')
        tokens = [t for t in s.split('_') if t]
        # tokens to ignore
        ignore = {'num', 'str', 'is', 'flag', 'val', 'value', 'before', 'after', 'max', 'min', 'pct'}
        filtered = [t for t in tokens if t.lower() not in ignore]
        if not filtered:
            filtered = tokens

        def fmt(tok):
            # preserve acronyms (all uppercase)
            if tok.isupper():
                return tok
            return tok.replace('-', ' ').title()

        pretty = ' '.join(fmt(t) for t in filtered)
        # small cleanup: remove repeated spaces
        pretty = ' '.join(pretty.split())
        return pretty

    def prettify_feature_names(self, names):
        try:
            return [self.prettify_feature_name(n) for n in names]
        except Exception:
            return list(names)

    # ================= TAB 1: DATA & EDA =================
    def init_eda_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Input Section
        input_group = QGroupBox("Input Data Master")
        input_layout = QHBoxLayout(input_group)
        
        self.btn_load_master = QPushButton("Pilih File Excel Master")
        self.btn_load_master.clicked.connect(self.load_master_data)
        
        self.lbl_file_path = QLabel("Belum ada file terpilih.")
        
        input_layout.addWidget(self.btn_load_master)
        input_layout.addWidget(self.lbl_file_path, 1)
        layout.addWidget(input_group)
        
        # EDA Stats Section
        stats_group = QGroupBox("Hasil Pembersihan Data (EDA)")
        stats_layout = QHBoxLayout(stats_group)
        
        self.lbl_initial = QLabel("Total Baris: -")
        self.lbl_final = QLabel("Baris Setelah Filter: -")
        self.lbl_removed = QLabel("Baris Dibuang: -")
        
        stats_layout.addWidget(self.lbl_initial)
        stats_layout.addWidget(self.lbl_final)
        stats_layout.addWidget(self.lbl_removed)
        layout.addWidget(stats_group)
        
        # Statistics Table
        self.table_stats = QTableWidget()
        layout.addWidget(QLabel("Deskripsi Statistik Fitur (Numerical):"))
        layout.addWidget(self.table_stats)

        # Feature Selection Group
        feat_group = QGroupBox("Seleksi Fitur (Advanced)")
        feat_layout = QVBoxLayout(feat_group)
        
        mode_layout = QHBoxLayout()
        self.radio_feat_all = QRadioButton("Semua Fitur")
        self.radio_feat_auto = QRadioButton("Otomatis (Top 20)")
        self.radio_feat_manual = QRadioButton("Seleksi Manual")
        self.radio_feat_all.setChecked(True)
        
        mode_layout.addWidget(self.radio_feat_all)
        mode_layout.addWidget(self.radio_feat_auto)
        mode_layout.addWidget(self.radio_feat_manual)
        feat_layout.addLayout(mode_layout)
        
        self.list_features = QListWidget()
        self.list_features.setVisible(False)
        self.radio_feat_manual.toggled.connect(lambda checked: self.list_features.setVisible(checked))
        feat_layout.addWidget(self.list_features)
        
        layout.addWidget(feat_group)
        
        self.tabs.addTab(tab, "Data dan EDA")
        # keep reference for tab visibility control
        self.tab_eda = tab

    def load_master_data(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Buka File Excel Master", "", "Excel Files (*.xlsx *.xls)")
        if file_path:
            self.lbl_file_path.setText(file_path)
            self.trainer.load_data(file_path)
            eda_info = self.trainer.run_eda()
            
            self.lbl_initial.setText(f"Total Baris: {eda_info['initial_rows']}")
            self.lbl_final.setText(f"Baris Setelah Filter: {eda_info['final_rows']}")
            self.lbl_removed.setText(f"Baris Dibuang: {eda_info['removed_rows']}")
            
            # Isi Tabel Stats
            stats_df = eda_info['stats']
            self.display_df_in_table(stats_df, self.table_stats)
            
            # Populate Feature List
            self.list_features.clear()
            all_feats = self.trainer.numerical_features + self.trainer.binary_features + self.trainer.categorical_features
            for f in all_feats:
                item = QListWidgetItem(f)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked)
                self.list_features.addItem(item)
            # Populate parameter selector for stats tab (Data Scientist)
            try:
                self.combo_param_select.clear()
                # prefer numerical features for distribution
                self.combo_param_select.addItems(self.trainer.numerical_features)
            except Exception:
                pass

    # ================= TAB 2: PELATIHAN & VALIDASI =================
    def init_train_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Konfigurasi Section
        config_group = QGroupBox("Konfigurasi Model")
        config_layout = QHBoxLayout(config_group)
        
        config_layout.addWidget(QLabel("Test Size (fraction):"))
        self.spin_test_size = QDoubleSpinBox()
        self.spin_test_size.setRange(0.1, 0.5)
        self.spin_test_size.setValue(0.15)
        self.spin_test_size.setSingleStep(0.05)
        config_layout.addWidget(self.spin_test_size)
        
        config_layout.addWidget(QLabel("K-Fold Splits:"))
        self.spin_kfold = QSpinBox()
        self.spin_kfold.setRange(2, 10)
        self.spin_kfold.setValue(5)
        config_layout.addWidget(self.spin_kfold)
        
        self.btn_run_train = QPushButton("Jalankan Pelatihan")
        self.btn_run_train.setObjectName("success")
        self.btn_run_train.clicked.connect(self.start_training)
        
        self.chk_optimize = QCheckBox("Optimasi Threshold")
        self.chk_optimize.setToolTip("Pencarian threshold terbaik untuk meningkatkan Akurasi/F1-Score")
        
        self.chk_tuning = QCheckBox("Automated Tuning (Lama)")
        self.chk_consensus = QCheckBox("Aktifkan Konsensus (Voting)")
        
        config_layout.addWidget(self.btn_run_train)
        config_layout.addWidget(self.chk_optimize)
        config_layout.addWidget(self.chk_tuning)
        config_layout.addWidget(self.chk_consensus)
        
        layout.addWidget(config_group)
        
        # Results Section
        self.table_metrics = QTableWidget()
        self.table_metrics.setColumnCount(7)
        self.table_metrics.setHorizontalHeaderLabels(["Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC AUC", "Best Thr"])
        self.table_metrics.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(QLabel("Perbandingan Performa Model:"))
        layout.addWidget(self.table_metrics)
        
        # Text Area for Full Report
        self.txt_report = QTextEdit()
        self.txt_report.setReadOnly(True)
        self.txt_report.setPlaceholderText("Classification Report mendalam akan muncul di sini...")
        layout.addWidget(self.txt_report)
        
        # K-Fold Results Toggle
        self.btn_run_kfold = QPushButton("Jalankan K-Fold Cross Validation")
        self.btn_run_kfold.setEnabled(False)
        self.btn_run_kfold.clicked.connect(self.start_kfold)
        layout.addWidget(self.btn_run_kfold)
        # Table for K-Fold results
        self.table_kfold = QTableWidget()
        self.table_kfold.setColumnCount(6)
        self.table_kfold.setHorizontalHeaderLabels(["Model", "Accuracy", "Precision", "Recall", "F1", "ROC AUC"])
        self.table_kfold.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(QLabel("K-Fold Cross Validation (Mean):"))
        layout.addWidget(self.table_kfold)
        # Export report button
        self.btn_export_report = QPushButton("Export Report (PDF)")
        self.btn_export_report.setEnabled(False)
        self.btn_export_report.clicked.connect(self.export_report)
        layout.addWidget(self.btn_export_report)
        
        self.tabs.addTab(tab, "Pelatihan dan Validasi")
        self.tab_train = tab

    def start_training(self):
        if self.trainer.df is None:
            return
        
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0) # Pulsing
        self.btn_run_train.setEnabled(False)
        
        # Prep Fitur sebelum tuning
        if self.radio_feat_auto.isChecked():
            self.trainer.selected_features = self.trainer.get_auto_features(top_n=20)
        elif self.radio_feat_manual.isChecked():
            selected = []
            for i in range(self.list_features.count()):
                item = self.list_features.item(i)
                if item.checkState() == Qt.CheckState.Checked:
                    selected.append(item.text())
            self.trainer.selected_features = selected
        else:
            self.trainer.selected_features = [] # Will default to all
            
        self.worker = TrainingWorker(
            self.trainer, 
            self.spin_test_size.value(),
            self.chk_optimize.isChecked(),
            self.chk_tuning.isChecked(),
            self.chk_consensus.isChecked()
        )
        self.worker.finished.connect(self.on_training_finished)
        self.worker.error.connect(self.on_worker_error)
        self.worker.start()

    def on_training_finished(self, results):
        self.training_results = results
        self.progress_bar.setVisible(False)
        self.btn_run_train.setEnabled(True)
        self.btn_run_kfold.setEnabled(True)
        
        # Update Table
        self.table_metrics.setRowCount(0)
        full_report_text = "=== CLASSIFICATION REPORTS ===\n\n"
        
        for name, metrics in results.items():
            row = self.table_metrics.rowCount()
            self.table_metrics.insertRow(row)
            self.table_metrics.setItem(row, 0, QTableWidgetItem(name))
            self.table_metrics.setItem(row, 1, QTableWidgetItem(f"{metrics['accuracy']:.4f}"))
            self.table_metrics.setItem(row, 2, QTableWidgetItem(f"{metrics['precision']:.4f}"))
            self.table_metrics.setItem(row, 3, QTableWidgetItem(f"{metrics['recall']:.4f}"))
            self.table_metrics.setItem(row, 4, QTableWidgetItem(f"{metrics['f1-score']:.4f}"))
            self.table_metrics.setItem(row, 5, QTableWidgetItem(f"{metrics['auc']:.4f}"))
            self.table_metrics.setItem(row, 6, QTableWidgetItem(f"{metrics['best_threshold']:.4f}"))
            
            full_report_text += f"\n--- {name} (Threshold: {metrics['best_threshold']:.4f}) ---\n{metrics['report_text']}\n"
        
        self.txt_report.setText(full_report_text)
        
        # Update dropdown di tab evaluasi
        self.combo_eval_model.clear()
        self.combo_eval_model.addItems(list(results.keys()))
        # Update KPI summary
        try:
            best_name = max(results.keys(), key=lambda n: results[n]['auc'])
            best_auc = results[best_name]['auc']
            self.lbl_kpi_best_model.setText(f"   Best Model: {best_name}")
            self.lbl_kpi_best_auc.setText(f"Best AUC: {best_auc:.3f}")
            import datetime
            self.lbl_kpi_last_run.setText(f"Last Run: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        except Exception:
            pass
        # Enable export report button
        try:
            self.btn_export_report.setEnabled(True)
        except Exception:
            pass
        # SHAP feature selector removed; no population needed
        # populate decision tab model selector
        try:
            self.combo_decision_model.clear()
            self.combo_decision_model.addItems(
                [name for name in results.keys() if name not in {"Random Forest", "Logistic Regression", "Extra Trees"}]
            )
            # enable SHAP per-sample button
            self.btn_shap_sample.setEnabled(True)
            # populate consensus model checkboxes
            try:
                # clear placeholder
                for i in reversed(range(self.consensus_chk_group.layout().count())):
                    w = self.consensus_chk_group.layout().itemAt(i).widget()
                    if w:
                        w.setParent(None)
                self.consensus_checkboxes = {}
                for name in results.keys():
                    chk = QCheckBox(name)
                    chk.setChecked(True)
                    self.consensus_chk_group.layout().addWidget(chk)
                    self.consensus_checkboxes[name] = chk
            except Exception:
                pass
        except Exception:
            pass
        try:
            self.display_model_comparison()
        except Exception:
            pass

    def start_kfold(self):
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        
        self.kf_worker = ValidasiWorker(self.trainer, self.spin_kfold.value())
        self.kf_worker.finished.connect(self.on_kfold_finished)
        self.kf_worker.start()

    def on_kfold_finished(self, cv_results):
        self.progress_bar.setVisible(False)
        self.kfold_results = cv_results
        # Populate K-Fold results table
        try:
            self.table_kfold.setRowCount(0)
            names = list(cv_results.keys())
            for name in names:
                row = self.table_kfold.rowCount()
                self.table_kfold.insertRow(row)
                self.table_kfold.setItem(row, 0, QTableWidgetItem(name))
                scores = cv_results[name]
                self.table_kfold.setItem(row, 1, QTableWidgetItem(f"{scores['accuracy']:.4f}"))
                self.table_kfold.setItem(row, 2, QTableWidgetItem(f"{scores['precision']:.4f}"))
                self.table_kfold.setItem(row, 3, QTableWidgetItem(f"{scores['recall']:.4f}"))
                self.table_kfold.setItem(row, 4, QTableWidgetItem(f"{scores['f1']:.4f}"))
                self.table_kfold.setItem(row, 5, QTableWidgetItem(f"{scores['auc']:.4f}"))
        except Exception as e:
            self.on_worker_error(f"Gagal menampilkan K-Fold results: {e}")
        try:
            self.display_model_comparison()
        except Exception:
            pass
        
    # ================= TAB 3: EVALUASI MODEL (VISUAL) =================
    def init_eval_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        selection_layout = QHBoxLayout()
        selection_layout.addWidget(QLabel("Pilih Model untuk Evaluasi Visual:"))
        self.combo_eval_model = QComboBox()
        self.btn_show_eval = QPushButton("Tampilkan Grafik Evaluasi")
        self.btn_show_eval.clicked.connect(self.display_evaluation)
        
        selection_layout.addWidget(self.combo_eval_model, 1)
        selection_layout.addWidget(self.btn_show_eval)
        layout.addLayout(selection_layout)
        
        # Create SHAP canvas here and use a horizontal splitter: left=eval plots, right=SHAP
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: evaluation plots
        self.figure_eval = plt.figure(figsize=(10, 8))
        self.canvas_eval = PlotCanvas(self.figure_eval)
        splitter.addWidget(self.canvas_eval)

        # Right: SHAP summary
        self.figure_shap = plt.figure(figsize=(6, 8))
        self.canvas_shap = PlotCanvas(self.figure_shap)
        splitter.addWidget(self.canvas_shap)

        # Make eval area wider than SHAP
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        layout.addWidget(splitter)
        self.tabs.addTab(tab, "Evaluasi Model")
        self.tab_eval = tab

    def display_evaluation(self):
        model_name = self.combo_eval_model.currentText()
        if not model_name or not self.training_results: return
        
        res = self.training_results.get(model_name)
        if not res: return
        
        try:
            self.figure_eval.clear()

            # Layout: 2x2 (confusion, ROC, calibration, feature imp)
            ax1 = self.figure_eval.add_subplot(221)
            cm = np.array(res["confusion_matrix"])
            im = ax1.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            ax1.set_title(f"Confusion Matrix\n{model_name}")
            self.figure_eval.colorbar(im, ax=ax1)
            
            classes = ["NO-GO", "GO"]
            tick_marks = np.arange(len(classes))
            ax1.set_xticks(tick_marks)
            ax1.set_xticklabels(classes)
            ax1.set_yticks(tick_marks)
            ax1.set_yticklabels(classes)
            
            # Tambahkan angka di dalam kotak
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax1.text(j, i, format(cm[i, j], 'd'),
                            ha="center", va="center",
                            color="white" if cm[i, j] > cm.max()/2. else "black")
            
            ax1.set_ylabel('True Label')
            ax1.set_xlabel('Predicted Label')
            
            # Subplot 2: ROC Curve
            ax2 = self.figure_eval.add_subplot(222)
            roc_data = res["roc_curve"]
            ax2.plot(roc_data["fpr"], roc_data["tpr"], color='darkorange', lw=2, label=f'ROC curve (AUC = {res["auc"]:.2f})')
            ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            ax2.set_xlim([0.0, 1.0])
            ax2.set_ylim([0.0, 1.05])
            ax2.set_xlabel('False Positive Rate')
            ax2.set_ylabel('True Positive Rate')
            ax2.set_title(f'ROC Curve\n{model_name}')
            ax2.legend(loc="lower right")
            
            # Subplot 3: Calibration
            ax3 = self.figure_eval.add_subplot(223)
            cal = res.get('calibration', {})
            prob_true = cal.get('prob_true', [])
            prob_pred = cal.get('prob_pred', [])
            if len(prob_true) and len(prob_pred):
                ax3.plot(prob_pred, prob_true, marker='o', label=f'Brier={cal.get("brier",0):.3f}')
                ax3.plot([0,1],[0,1], linestyle='--', color='gray')
                ax3.set_xlabel('Predicted probability')
                ax3.set_ylabel('Fraction of positives')
                ax3.set_title('Calibration Curve')
                ax3.legend()
            else:
                ax3.text(0.5, 0.5, 'Calibration data not available', ha='center', va='center')

            # Subplot 4: Feature Importances
            ax4 = self.figure_eval.add_subplot(224)
            fis = res.get('feature_importances', [])
            if fis:
                names = [n for n, v in fis[:10]]
                vals = [v for n, v in fis[:10]]
                pretty = self.prettify_feature_names(names)
                ax4.barh(range(len(pretty))[::-1], vals, color='#5b9bd5')
                ax4.set_yticks(range(len(pretty)))
                ax4.set_yticklabels(pretty[::-1])
                ax4.set_title('Top Features')
            else:
                ax4.text(0.5, 0.5, 'Feature importances not available', ha='center', va='center')
            
            self.figure_eval.tight_layout()
            self.canvas_eval.draw()
            # Also render SHAP summary on the right canvas automatically
            try:
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                self.figure_shap.clear()
                shap_values, X_encoded, feature_names = self.trainer.get_shap_explainer(model_name)
                # pass prettified feature names for display
                pretty_names = self.prettify_feature_names(feature_names)
                plt.figure(self.figure_shap.number)
                shap.summary_plot(
                    shap_values,
                    X_encoded,
                    feature_names=pretty_names,
                    show=False
                )
                plt.title(f"SHAP Summary: {model_name}", fontsize=11, pad=8)
                plt.xlabel("SHAP value (impact on model output)", fontsize=10)
                plt.ylabel("Feature value", fontsize=10)
                plt.xticks(fontsize=9)
                plt.yticks(fontsize=9)
                plt.subplots_adjust(left=0.30, right=0.92, top=0.90, bottom=0.08)
                self.canvas_shap.draw()
            except Exception:
                # don't block evaluation display if SHAP fails
                pass
                
        except Exception as e:
            self.on_worker_error(f"Gagal menampilkan evaluasi: {e}")

    def on_mode_changed(self, text):
        # Update internal state and adjust visible UI
        self.user_mode = "engineer" if text == "Engineer" else "datascientist"
        self.update_mode_view()

    def update_mode_view(self):
        # Show/hide tabs based on mode. Use stored tab refs if available.
        is_ds = (self.user_mode == "datascientist")
        
        def set_tab_visible(tab_attr, visible):
            try:
                tab = getattr(self, tab_attr)
                idx = self.tabs.indexOf(tab)
                if idx >= 0:
                    if hasattr(self.tabs, "setTabVisible"):
                        self.tabs.setTabVisible(idx, visible)
                    else:
                        self.tabs.setTabEnabled(idx, visible)
            except Exception:
                pass

        try:
            # Parameter stats tab: only for data scientists
            set_tab_visible('tab_param', is_ds)
        except Exception:
            pass
        try:
            # Evaluation & Insight tabs: hide for engineer
            set_tab_visible('tab_eval', is_ds)
            set_tab_visible('tab_compare', is_ds)
            set_tab_visible('tab_insight', is_ds)
        except Exception:
            pass
        # SHAP button + detailed report
        try:
            self.btn_show_insight.setEnabled(is_ds)
        except Exception:
            pass
        try:
            self.txt_report.setVisible(is_ds)
        except Exception:
            pass

    def display_param_stats(self):
        # Draw histogram for selected parameter with mean & median lines
        if not hasattr(self.trainer, 'df') or self.trainer.df is None:
            self.on_worker_error("Load master data terlebih dahulu untuk melihat statistik parameter.")
            return

        param = self.combo_param_select.currentText()
        if not param:
            return

        try:
            self.figure_param.clear()
            ax = self.figure_param.add_subplot(111)
            series = self.trainer.df[param].dropna()
            if series.empty:
                ax.text(0.5, 0.5, 'Data tidak tersedia', ha='center', va='center')
                self.canvas_param.draw()
                return

            # Histogram
            ax.hist(series, bins=30, color='#4c78a8', edgecolor='black', alpha=0.8)

            mean_v = series.mean()
            median_v = series.median()
            std_v = series.std()

            # Lines
            ax.axvline(mean_v, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_v:.3f}')
            ax.axvline(median_v, color='green', linestyle='-.', linewidth=2, label=f'Median: {median_v:.3f}')

            ax.set_title(f'Distribusi: {param}')
            ax.set_xlabel(param)
            ax.set_ylabel('Frekuensi')
            ax.legend()
            self.figure_param.tight_layout()
            self.canvas_param.draw()

            # Update stats label
            self.lbl_param_stats.setText(f"Mean: {mean_v:.3f}    Median: {median_v:.3f}    Std: {std_v:.3f}")
        except Exception as e:
            self.on_worker_error(f"Gagal menampilkan statistik parameter: {e}")

    def init_compare_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        header = QLabel("Perbandingan Model untuk Data Scientist")
        header.setObjectName("header")
        layout.addWidget(header)

        summary = QLabel(
            "Bandingkan performa model pada holdout test, threshold default vs optimal, "
            "dan K-Fold validation dalam satu tampilan."
        )
        summary.setWordWrap(True)
        layout.addWidget(summary)

        # Summary table
        self.table_compare = QTableWidget()
        self.table_compare.setColumnCount(8)
        self.table_compare.setHorizontalHeaderLabels([
            "Model",
            "Acc @0.5",
            "Acc @Best",
            "AUC Holdout",
            "CV Acc",
            "CV AUC",
            "Best Thr",
            "Delta Acc",
        ])
        self.table_compare.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table_compare)

        # Figures
        splitter = QSplitter(Qt.Orientation.Horizontal)
        self.figure_compare = plt.figure(figsize=(11, 8))
        self.canvas_compare = PlotCanvas(self.figure_compare)
        splitter.addWidget(self.canvas_compare)

        self.figure_compare_detail = plt.figure(figsize=(11, 8))
        self.canvas_compare_detail = PlotCanvas(self.figure_compare_detail)
        splitter.addWidget(self.canvas_compare_detail)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter)

        btn_row = QHBoxLayout()
        self.btn_refresh_compare = QPushButton("Refresh Perbandingan")
        self.btn_refresh_compare.clicked.connect(self.display_model_comparison)
        btn_row.addWidget(self.btn_refresh_compare)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.tabs.addTab(tab, "Perbandingan Model")
        self.tab_compare = tab

    def display_model_comparison(self):
        if not self.training_results:
            return

        model_order = list(self.training_results.keys())
        cv_results = self.kfold_results or {}

        # Table
        self.table_compare.setRowCount(0)
        for name in model_order:
            res = self.training_results[name]
            cv = cv_results.get(name, {})
            row = self.table_compare.rowCount()
            self.table_compare.insertRow(row)
            values = [
                name,
                f"{res.get('accuracy_default', res.get('accuracy', 0)):.4f}",
                f"{res.get('accuracy', 0):.4f}",
                f"{res.get('auc', 0):.4f}",
                f"{cv.get('accuracy', np.nan):.4f}" if 'accuracy' in cv else "-",
                f"{cv.get('auc', np.nan):.4f}" if 'auc' in cv else "-",
                f"{res.get('best_threshold', 0.5):.4f}",
                f"{(res.get('accuracy', 0) - res.get('accuracy_default', res.get('accuracy', 0))):+.4f}",
            ]
            for col, val in enumerate(values):
                self.table_compare.setItem(row, col, QTableWidgetItem(str(val)))

        self.table_compare.resizeColumnsToContents()

        # Prepare arrays
        acc_default = [self.training_results[m].get('accuracy_default', np.nan) for m in model_order]
        acc_best = [self.training_results[m].get('accuracy', np.nan) for m in model_order]
        auc_holdout = [self.training_results[m].get('auc', np.nan) for m in model_order]
        thresholds = [self.training_results[m].get('best_threshold', 0.5) for m in model_order]
        cv_acc = [cv_results.get(m, {}).get('accuracy', np.nan) for m in model_order]
        cv_auc = [cv_results.get(m, {}).get('auc', np.nan) for m in model_order]
        delta_acc = [b - a for a, b in zip(acc_default, acc_best)]

        # Figure 1: accuracy and threshold impact
        self.figure_compare.clear()
        ax1 = self.figure_compare.add_subplot(221)
        x = np.arange(len(model_order))
        width = 0.35
        ax1.bar(x - width/2, acc_default, width, label='Acc @0.5', color='#9ecae1')
        ax1.bar(x + width/2, acc_best, width, label='Acc @Best', color='#3182bd')
        ax1.set_xticks(x)
        ax1.set_xticklabels(model_order, rotation=25, ha='right')
        ax1.set_ylim(0, 1)
        ax1.set_title('Accuracy Before vs After Threshold')
        ax1.legend()

        ax2 = self.figure_compare.add_subplot(222)
        ax2.bar(x, cv_acc, color='#74c476', label='CV Acc')
        ax2.bar(x, auc_holdout, color='#fd8d3c', alpha=0.75, label='Holdout AUC')
        ax2.set_xticks(x)
        ax2.set_xticklabels(model_order, rotation=25, ha='right')
        ax2.set_ylim(0, 1)
        ax2.set_title('Holdout vs K-Fold / AUC')
        ax2.legend()

        ax3 = self.figure_compare.add_subplot(223)
        ax3.bar(x, thresholds, color='#6a51a3')
        ax3.axhline(0.5, linestyle='--', color='gray', linewidth=1, label='Default 0.5')
        ax3.set_xticks(x)
        ax3.set_xticklabels(model_order, rotation=25, ha='right')
        ax3.set_ylim(0, 1)
        ax3.set_title('Best Threshold per Model')
        ax3.legend()

        ax4 = self.figure_compare.add_subplot(224)
        heat_data = np.vstack([
            np.nan_to_num(acc_default, nan=0),
            np.nan_to_num(acc_best, nan=0),
            np.nan_to_num(cv_acc, nan=0),
            np.nan_to_num(auc_holdout, nan=0),
            np.nan_to_num(cv_auc, nan=0),
            np.nan_to_num(delta_acc, nan=0),
        ])
        sns.heatmap(
            heat_data,
            ax=ax4,
            cmap='YlGnBu',
            annot=True,
            fmt='.2f',
            xticklabels=model_order,
            yticklabels=['Acc@0.5', 'Acc@Best', 'CV Acc', 'Holdout AUC', 'CV AUC', 'Delta Acc']
        )
        ax4.set_title('Metric Overview Heatmap')

        self.figure_compare.tight_layout()
        self.canvas_compare.draw()

        # Figure 2: ranking and threshold impact
        self.figure_compare_detail.clear()
        bx1 = self.figure_compare_detail.add_subplot(211)
        bx1.plot(model_order, delta_acc, marker='o', color='#d62728', linewidth=2)
        bx1.axhline(0, color='gray', linestyle='--', linewidth=1)
        bx1.set_title('Accuracy Gain After Threshold Optimization')
        bx1.set_ylabel('Delta Accuracy')
        bx1.tick_params(axis='x', rotation=25)

        bx2 = self.figure_compare_detail.add_subplot(212)
        bx2.bar(x - width/2, cv_auc, width, label='CV AUC', color='#31a354')
        bx2.bar(x + width/2, auc_holdout, width, label='Holdout AUC', color='#756bb1')
        bx2.set_xticks(x)
        bx2.set_xticklabels(model_order, rotation=25, ha='right')
        bx2.set_ylim(0, 1)
        bx2.set_title('AUC: Holdout vs K-Fold')
        bx2.legend()

        self.figure_compare_detail.tight_layout()
        self.canvas_compare_detail.draw()

    def display_shap_for_selected_well(self):
        if not hasattr(self, 'last_pred_input_df') or self.last_pred_input_df is None:
            self.on_worker_error("Tidak ada data prediksi. Jalankan Decision terlebih dahulu.")
            return
        row = self.table_predict.currentRow()
        if row < 0:
            self.on_worker_error("Pilih baris (well) terlebih dahulu dari tabel hasil prediksi.")
            return
        model_name = self.combo_decision_model.currentText()
        if not model_name:
            self.on_worker_error("Pilih model untuk SHAP.")
            return
        try:
            clf = self.trainer.models.get(model_name)
            if clf is None:
                self.on_worker_error(f"Model {model_name} tidak ditemukan.")
                return

            # get original sample as DataFrame row
            sample_df = self.last_pred_input_df.iloc[[row]][:]
            # Ensure the sample matches the raw columns expected by the pipeline.
            preprocessor = clf.named_steps.get("preprocess")
            required_cols = []
            if preprocessor is not None:
                for _, _, cols in preprocessor.transformers:
                    if cols is None or cols == "drop":
                        continue
                    if isinstance(cols, str):
                        required_cols.append(cols)
                    else:
                        required_cols.extend(list(cols))

            X_sample = sample_df.copy()
            for col in required_cols:
                if col not in X_sample.columns:
                    X_sample[col] = "" if col == "tubing_id" else 0
            if required_cols:
                X_sample = X_sample[required_cols]

            # Transform
            X_encoded = clf.named_steps['preprocess'].transform(X_sample)
            if hasattr(X_encoded, 'toarray'):
                X_encoded = X_encoded.toarray()

            model = clf.named_steps['model']
            # Create explainer
            if hasattr(model, 'predict_proba') and (model.__class__.__name__ == 'LogisticRegression' or 'Logistic' in model.__class__.__name__):
                explainer = shap.LinearExplainer(model, X_encoded)
            elif model_name in {"Stacking Classifier", "Easy Ensemble"}:
                background = X_encoded
                if hasattr(self.trainer, "X_train") and self.trainer.X_train is not None:
                    try:
                        bg_raw = self.trainer.X_train.sample(min(20, len(self.trainer.X_train)), random_state=42)
                        bg_encoded = clf.named_steps['preprocess'].transform(bg_raw)
                        if hasattr(bg_encoded, 'toarray'):
                            bg_encoded = bg_encoded.toarray()
                        if len(bg_encoded) > 0:
                            background = bg_encoded
                    except Exception:
                        pass
                explainer = shap.KernelExplainer(model.predict_proba, background)
            else:
                explainer = shap.TreeExplainer(model)

            shap_values = explainer.shap_values(X_encoded)
            if isinstance(shap_values, list) and len(shap_values) == 2:
                shap_values = shap_values[1]

            try:
                feature_names = clf.named_steps['preprocess'].get_feature_names_out()
            except Exception:
                feature_names = [f"f{i}" for i in range(X_encoded.shape[1])]
            try:
                pretty_feature_names = self.prettify_feature_names(feature_names)
            except Exception:
                pretty_feature_names = feature_names

            # Build a stable per-well SHAP bar plot.
            self.figure_predict_shap.clear()
            ax = self.figure_predict_shap.add_subplot(111)
            vals = shap_values[0]
            inds = np.argsort(np.abs(vals))[-10:]
            inds = inds[::-1]
            names = [pretty_feature_names[i] for i in inds]
            colors = ["#d62728" if vals[i] > 0 else "#1f77b4" for i in inds]
            ax.barh(range(len(inds)), vals[inds], color=colors)
            ax.set_yticks(range(len(inds)))
            ax.set_yticklabels(names)
            ax.axvline(0, color="black", linewidth=1)
            ax.set_title("SHAP per Well")
            ax.invert_yaxis()

            self.figure_predict_shap.tight_layout()
            self.canvas_predict_shap.draw()
            try:
                self.btn_download_shap.setEnabled(True)
            except Exception:
                pass
        except Exception as e:
            self.on_worker_error(f"Gagal generate SHAP untuk well terpilih: {e}")

    def download_shap_figure(self):
        if not hasattr(self, "figure_predict_shap"):
            self.on_worker_error("Belum ada figure SHAP untuk disimpan.")
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Simpan Gambar SHAP",
            "shap_per_well.png",
            "PNG Files (*.png);;PDF Files (*.pdf);;SVG Files (*.svg)",
        )
        if not save_path:
            return
        try:
            self.figure_predict_shap.savefig(save_path, dpi=300, bbox_inches="tight")
            self.txt_report.append(f"SHAP image saved: {save_path}")
        except Exception as e:
            self.on_worker_error(f"Gagal menyimpan gambar SHAP: {e}")

    def display_corr_heatmap(self):
        if not hasattr(self.trainer, 'df') or self.trainer.df is None:
            self.on_worker_error("Load master data terlebih dahulu untuk melihat korelasi.")
            return
        try:
            self.figure_param.clear()
            ax = self.figure_param.add_subplot(111)
            num = [f for f in self.trainer.numerical_features if f in self.trainer.df.columns]
            df_num = self.trainer.df[num].dropna()
            if df_num.empty:
                ax.text(0.5, 0.5, 'Data numerik tidak tersedia', ha='center', va='center')
                self.canvas_param.draw()
                return
            corr = df_num.corr()
            sns.heatmap(corr, ax=ax, cmap='coolwarm', annot=False)
            ax.set_title('Correlation Heatmap')
            self.figure_param.tight_layout()
            self.canvas_param.draw()
        except Exception as e:
            self.on_worker_error(f"Gagal generate correlation heatmap: {e}")

    def display_missingness_map(self):
        if not hasattr(self.trainer, 'df') or self.trainer.df is None:
            self.on_worker_error("Load master data terlebih dahulu untuk melihat missingness map.")
            return
        try:
            self.figure_param.clear()
            ax = self.figure_param.add_subplot(111)
            cols = [c for c in (self.trainer.numerical_features + self.trainer.binary_features) if c in self.trainer.df.columns]
            df = self.trainer.df[cols]
            miss = df.isnull().astype(int)
            sns.heatmap(miss.T, ax=ax, cbar=False, cmap=['#ffffff','#d9534f'])
            ax.set_ylabel('Features')
            ax.set_xlabel('Samples')
            ax.set_title('Missingness Map')
            self.figure_param.tight_layout()
            self.canvas_param.draw()
        except Exception as e:
            self.on_worker_error(f"Gagal generate missingness map: {e}")

    # ================= TAB 3: WAWASAN MODEL (XAI) =================
    def init_insight_tab(self):
        # Insight tab intentionally left empty — SHAP canvas is embedded in Evaluasi tab.
        return

    # SHAP dependence functionality removed (feature-level dependence plots were disabled)

    def init_param_stats_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        sel_layout = QHBoxLayout()
        sel_layout.addWidget(QLabel("Pilih Parameter:"))
        self.combo_param_select = QComboBox()
        self.combo_param_select.setEditable(False)
        sel_layout.addWidget(self.combo_param_select, 1)
        self.btn_plot_param = QPushButton("Tampilkan Distribusi")
        self.btn_plot_param.clicked.connect(self.display_param_stats)
        sel_layout.addWidget(self.btn_plot_param)
        layout.addLayout(sel_layout)

        # Figure untuk histogram
        self.figure_param = plt.figure(figsize=(8, 5))
        self.canvas_param = PlotCanvas(self.figure_param)
        layout.addWidget(self.canvas_param)

        # Ringkasan statistik singkat
        self.lbl_param_stats = QLabel("Mean: -    Median: -    Std: -")
        layout.addWidget(self.lbl_param_stats)

        self.tabs.addTab(tab, "Parameter Statistik")
        self.tab_param = tab
        # Buttons for correlation & missingness
        corr_layout = QHBoxLayout()
        self.btn_corr = QPushButton("Correlation Heatmap")
        self.btn_corr.clicked.connect(self.display_corr_heatmap)
        self.btn_missing = QPushButton("Missingness Map")
        self.btn_missing.clicked.connect(self.display_missingness_map)
        corr_layout.addWidget(self.btn_corr)
        corr_layout.addWidget(self.btn_missing)
        layout.addLayout(corr_layout)

    pass

    # ================= TAB 4: PREDIKSI (BLIND TEST) =================
    def init_predict_tab(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        
        # Option: File vs Manual (will be moved to the grid layout later)
        self.radio_excel = QRadioButton("Unggah File Excel")
        self.radio_manual = QRadioButton("Input Parameter Manual")
        self.radio_excel.setChecked(True)
        
        self.stack_predict = QStackedWidget()
        
        # --- Page 1: Excel ---
        page_excel = QWidget()
        excel_layout = QVBoxLayout(page_excel)
        self.btn_load_blind = QPushButton("Pilih File Excel Blind Test")
        self.btn_load_blind.setObjectName("primary")
        self.btn_load_blind.clicked.connect(self.load_blind_data)
        excel_layout.addWidget(self.btn_load_blind)
        self.lbl_blind_file = QLabel("File belum dipilih")
        excel_layout.addWidget(self.lbl_blind_file)
        excel_layout.addStretch()
        self.stack_predict.addWidget(page_excel)
        
        # --- Page 2: Manual ---
        page_manual = QWidget()
        manual_outer_layout = QVBoxLayout(page_manual)
        
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll_content = QWidget()
        self.manual_layout = QVBoxLayout(scroll_content)
        self.manual_inputs = {}

        # 1. GROUP: Produksi Fluid
        prod_group = QGroupBox("1. Parameter Produksi Fluid")
        prod_layout = QFormLayout(prod_group)
        self.create_manual_input("BOPD_before", "Oil Production (BOPD)", prod_layout, "numeric")
        self.create_manual_input("BWPD_before", "Water Production (BWPD)", prod_layout, "numeric")
        self.create_manual_input("BFPD_before", "Total Fluid (BFPD) [Auto]", prod_layout, "numeric", read_only=True)
        self.create_manual_input("BS&W_before", "BS&W (%)", prod_layout, "numeric")
        self.create_manual_input("MCFD_before", "Gas Production (MCFD)", prod_layout, "numeric")
        self.create_manual_input("GOR_before", "GOR (MSCF/STB)", prod_layout, "numeric")
        self.manual_layout.addWidget(prod_group)

        # 2. GROUP: Tekanan & Suhu
        press_group = QGroupBox("2. Parameter Tekanan - Suhu")
        press_layout = QFormLayout(press_group)
        self.create_manual_input("SBHP_before", "Static BHP / SBHP (psi)", press_layout, "numeric")
        self.create_manual_input("PBHP_before", "Flowing BHP / PBHP (psi)", press_layout, "numeric")
        self.create_manual_input("deltaPres", "Delta Pressure (psi) [Auto]", press_layout, "numeric", read_only=True)
        self.create_manual_input("Tubing Press Low_before", "Tubing Press Low (psi)", press_layout, "numeric")
        self.create_manual_input("Tubing Press High_before", "Tubing Press High (psi)", press_layout, "numeric")
        self.create_manual_input("PBHT_before", "PBHT (F)", press_layout, "numeric")
        self.create_manual_input("FLT_before", "FLT (F)", press_layout, "numeric")
        self.manual_layout.addWidget(press_group)

        # 3. GROUP: Reservoir & Geometri
        res_group = QGroupBox("3. Parameter Reservoir - Geometri")
        res_layout = QFormLayout(res_group)
        self.create_manual_input("top_interval", "Top Interval (ft)", res_layout, "numeric")
        self.create_manual_input("bot_interval", "Bottom Interval (ft)", res_layout, "numeric")
        self.create_manual_input("net_pay", "Netpay (ft) [Auto]", res_layout, "numeric", read_only=True)
        self.create_manual_input("md", "Measured Depth / MD (ft)", res_layout, "numeric")
        self.create_manual_input("max_deviation", "Max Deviation (deg)", res_layout, "numeric")
        self.create_manual_input("porosity", "Porosity (%)", res_layout, "numeric")
        self.create_manual_input("perm", "Permeability (mD)", res_layout, "numeric")
        self.manual_layout.addWidget(res_group)

        # 4. GROUP: Performa & Kalkulasi Turunan
        perf_group = QGroupBox("4. Performa - Parameter Turunan (Auto)")
        perf_layout = QFormLayout(perf_group)
        self.create_manual_input("Estimated PI_before", "Productivity Index (PI)", perf_layout, "numeric")
        self.create_manual_input("rate_PI", "Rate PI [Auto]", perf_layout, "numeric", read_only=True)
        self.create_manual_input("rateNorm", "RateNorm [Auto]", perf_layout, "numeric", read_only=True)
        self.create_manual_input("Pump Efficiency_before", "Pump Efficiency (%)", perf_layout, "numeric")
        self.create_manual_input("water_cut", "Watercut [Auto]", perf_layout, "numeric", read_only=True)
        self.create_manual_input("oil_cut", "Oilcut [Auto]", perf_layout, "numeric", read_only=True)
        self.manual_layout.addWidget(perf_group)

        # 5. GROUP: ESP Current
        esp_group = QGroupBox("5. Parameter ESP Current")
        esp_layout = QFormLayout(esp_group)
        self.create_manual_input("ESP Min_before", "ESP Min Current (A)", esp_layout, "numeric")
        self.create_manual_input("ESP Max_before", "ESP Max Current (A)", esp_layout, "numeric")
        self.create_manual_input("espcurrent_interval", "Current Interval (A) [Auto]", esp_layout, "numeric", read_only=True)
        self.create_manual_input("esp_stress", "ESP Stress [Auto]", esp_layout, "numeric", read_only=True)
        self.manual_layout.addWidget(esp_group)

        # 6. GROUP: Resiko & Mekanisme
        risk_group = QGroupBox("6. Resiko - Driving Mechanism")
        risk_layout = QFormLayout(risk_group)
        self.create_manual_input("prob_sand", "Masalah Pasir (Sand)?", risk_layout, "choice")
        self.create_manual_input("prob_corrosive", "Masalah Korosif?", risk_layout, "choice")
        self.create_manual_input("prob_scale", "Masalah Scale?", risk_layout, "choice")
        self.create_manual_input("prob_low_reservoir_pressure", "Low Reservoir Pressure?", risk_layout, "choice")
        self.create_manual_input("prob_low_influx", "Low PI / Influx?", risk_layout, "choice")
        self.create_manual_input("prob_gas", "Masalah Gas?", risk_layout, "choice")
        self.create_manual_input("drive_swd", "Driving: Strong Water Drive?", risk_layout, "choice")
        self.create_manual_input("drive_sgd", "Driving: Strong Gas Drive?", risk_layout, "choice")
        self.create_manual_input("drive_wd", "Driving: Water Drive?", risk_layout, "choice")
        self.create_manual_input("drive_gcd", "Driving: Gas Cap Drive?", risk_layout, "choice")
        self.create_manual_input("drive_wwd", "Driving: Weak Water Drive?", risk_layout, "choice")
        self.manual_layout.addWidget(risk_group)

        # 7. GROUP: Regional & Metadata
        meta_group = QGroupBox("7. Regional - Metadata")
        meta_layout = QFormLayout(meta_group)
        area_combo = QComboBox()
        area_combo.addItems(["North", "Central", "South"])
        self.manual_inputs["area_selection"] = area_combo
        meta_layout.addRow("Pilih Area Operasi:", area_combo)
        tubing_combo = QComboBox()
        tubing_combo.addItems(["3.958", "2.992", "2.441", "4.892"])
        self.manual_inputs["tubing_id"] = tubing_combo
        meta_layout.addRow("Tubing ID (Inches):", tubing_combo)
        form_combo = QComboBox()
        form_combo.addItems(["TA", "BR"])
        self.manual_inputs["formation_selection"] = form_combo
        meta_layout.addRow("Formasi Utama:", form_combo)
        self.manual_layout.addWidget(meta_group)

        scroll.setWidget(scroll_content)
        manual_outer_layout.addWidget(scroll)
        self.stack_predict.addWidget(page_manual)
        layout.addWidget(self.stack_predict)
        
        self.radio_excel.toggled.connect(lambda: self.stack_predict.setCurrentIndex(0))
        self.radio_manual.toggled.connect(lambda: self.stack_predict.setCurrentIndex(1))
        self.setup_auto_calc_logic()
        
        # ============ GRID LAYOUT (2x2) ============
        grid_layout = QHBoxLayout()
        
        # LEFT COLUMN: Model Consensus + Prediction Results
        left_column = QWidget()
        left_column_layout = QVBoxLayout(left_column)
        
        # Top-Left: Pemilihan Model Consensus
        self.consensus_chk_group = QGroupBox("Pemilihan Model Consensus")
        chk_layout = QHBoxLayout(self.consensus_chk_group)
        self.consensus_checkboxes = {}  # name -> QCheckBox
        # placeholder label until populated
        self.consensus_placeholder = QLabel("No models trained yet")
        chk_layout.addWidget(self.consensus_placeholder)
        left_column_layout.addWidget(self.consensus_chk_group)
        
        # Bottom-Left: Hasil Prediksi
        hasil_group = QGroupBox("Hasil Prediksi")
        hasil_layout = QVBoxLayout(hasil_group)
        self.table_predict = QTableWidget()
        hasil_layout.addWidget(self.table_predict)
        # Action buttons for prediction
        btn_layout = QHBoxLayout()
        self.btn_run_predict = QPushButton("Jalankan Prediksi")
        self.btn_run_predict.setObjectName("success")
        self.btn_run_predict.clicked.connect(self.run_blind_prediction)
        self.btn_export = QPushButton("Ekspor Hasil (Excel)")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self.export_results)
        btn_layout.addWidget(self.btn_run_predict)
        btn_layout.addWidget(self.btn_export)
        hasil_layout.addLayout(btn_layout)
        left_column_layout.addWidget(hasil_group)
        
        grid_layout.addWidget(left_column)
        
        # RIGHT COLUMN: Data Input + SHAP
        right_column = QWidget()
        right_column_layout = QVBoxLayout(right_column)
        
        # Top-Right: Untuk input data excel/manual
        input_group = QGroupBox("Untuk input data excel/manual")
        input_layout = QVBoxLayout(input_group)
        choice_layout = QHBoxLayout()
        choice_layout.addWidget(self.radio_excel)
        choice_layout.addWidget(self.radio_manual)
        choice_layout.addStretch()
        input_layout.addLayout(choice_layout)
        input_layout.addWidget(self.stack_predict)
        input_group.setLayout(input_layout)
        right_column_layout.addWidget(input_group)
        
        # Bottom-Right: SHAP Setiap Sumur
        shap_group = QGroupBox("SHAP Setiap Sumur")
        shap_layout = QVBoxLayout(shap_group)
        # Per-well SHAP controls
        shap_ctrl_layout = QHBoxLayout()
        self.combo_decision_model = QComboBox()
        btn_shap_sample = QPushButton("Tampilkan SHAP")
        btn_shap_sample.clicked.connect(self.display_shap_for_selected_well)
        btn_shap_sample.setObjectName("secondary")
        btn_shap_sample.setEnabled(False)
        self.btn_shap_sample = btn_shap_sample
        btn_download_shap = QPushButton("Download SHAP")
        btn_download_shap.clicked.connect(self.download_shap_figure)
        btn_download_shap.setObjectName("secondary")
        btn_download_shap.setEnabled(False)
        self.btn_download_shap = btn_download_shap
        shap_ctrl_layout.addWidget(QLabel("Model:"))
        shap_ctrl_layout.addWidget(self.combo_decision_model, 1)
        shap_ctrl_layout.addWidget(btn_shap_sample)
        shap_ctrl_layout.addWidget(btn_download_shap)
        shap_layout.addLayout(shap_ctrl_layout)
        
        # Canvas untuk SHAP per-well
        self.figure_predict_shap = plt.figure(figsize=(6, 4))
        self.canvas_predict_shap = PlotCanvas(self.figure_predict_shap)
        shap_layout.addWidget(self.canvas_predict_shap)
        shap_group.setLayout(shap_layout)
        right_column_layout.addWidget(shap_group)
        
        grid_layout.addWidget(right_column)
        layout.addLayout(grid_layout)
        
        self.tabs.addTab(tab, "Decision")

    def create_manual_input(self, key, label, layout, type="numeric", read_only=False):
        if type == "numeric":
            w = QDoubleSpinBox()
            w.setRange(-999999, 999999)
            w.setDecimals(3)
            w.setReadOnly(read_only)
            if read_only:
                w.setStyleSheet("background-color: #f0f0f0; color: #555;")
            layout.addRow(label, w)
            self.manual_inputs[key] = w
        elif type == "choice":
            w = QComboBox()
            w.addItems(["Tidak", "Ya"])
            layout.addRow(label, w)
            self.manual_inputs[key] = w

    def setup_auto_calc_logic(self):
        self.manual_inputs["BOPD_before"].valueChanged.connect(self.update_prod_calcs)
        self.manual_inputs["BWPD_before"].valueChanged.connect(self.update_prod_calcs)
        self.manual_inputs["SBHP_before"].valueChanged.connect(self.update_press_calcs)
        self.manual_inputs["PBHP_before"].valueChanged.connect(self.update_press_calcs)
        self.manual_inputs["Estimated PI_before"].valueChanged.connect(self.update_press_calcs)
        self.manual_inputs["top_interval"].valueChanged.connect(self.update_geo_calcs)
        self.manual_inputs["bot_interval"].valueChanged.connect(self.update_geo_calcs)
        self.manual_inputs["ESP Min_before"].valueChanged.connect(self.update_esp_calcs)
        self.manual_inputs["ESP Max_before"].valueChanged.connect(self.update_esp_calcs)

    def update_prod_calcs(self):
        bopd = self.manual_inputs["BOPD_before"].value()
        bwpd = self.manual_inputs["BWPD_before"].value()
        bfpd = bopd + bwpd
        self.manual_inputs["BFPD_before"].setValue(bfpd)
        if bfpd > 0:
            self.manual_inputs["oil_cut"].setValue(bopd / bfpd)
            self.manual_inputs["water_cut"].setValue(bwpd / bfpd)
        else:
            self.manual_inputs["oil_cut"].setValue(0)
            self.manual_inputs["water_cut"].setValue(0)
            
    def update_press_calcs(self):
        sbhp = self.manual_inputs["SBHP_before"].value()
        pbhp = self.manual_inputs["PBHP_before"].value()
        pi = self.manual_inputs["Estimated PI_before"].value()
        bfpd = self.manual_inputs["BFPD_before"].value()
        
        dp = sbhp - pbhp
        self.manual_inputs["deltaPres"].setValue(dp)
        
        rate_pi = pi * dp
        self.manual_inputs["rate_PI"].setValue(rate_pi)
        
        if rate_pi != 0:
            self.manual_inputs["rateNorm"].setValue(bfpd / rate_pi)

    def update_geo_calcs(self):
        top = self.manual_inputs["top_interval"].value()
        bot = self.manual_inputs["bot_interval"].value()
        self.manual_inputs["net_pay"].setValue(max(0, bot - top))
        
    def update_esp_calcs(self):
        emin = self.manual_inputs["ESP Min_before"].value()
        emax = self.manual_inputs["ESP Max_before"].value()
        interval = emax - emin
        self.manual_inputs["espcurrent_interval"].setValue(interval)
        if emax > 0:
            stress = interval / (emax + 0.001)
            self.manual_inputs["esp_stress"].setValue(stress)

    def load_blind_data(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Buka Data Baru", "", "Excel Files (*.xlsx *.xls)")
        if file_path:
            self.lbl_blind_file.setText(file_path)
            self.blind_df = pd.read_excel(file_path)

    def run_blind_prediction(self):
        if not self.training_results:
            self.on_worker_error("Latih model terlebih dahulu di tab Pelatihan.")
            return
            
        predictor = WellPredictor(
            self.trainer.models, 
            self.trainer.best_thresholds,
            self.trainer.selected_features
        )
        
        if self.radio_excel.isChecked():
            if not hasattr(self, 'blind_df'):
                self.on_worker_error("Pilih file excel terlebih dahulu.")
                return
            df_to_predict = self.blind_df
        else:
            # GATHER MANUAL DATA & CALCULATE AGGREGATED RISKS
            data = {}
            
            # 1. Base Numbers and Choices
            for k, w in self.manual_inputs.items():
                if isinstance(w, QDoubleSpinBox):
                    data[k] = [w.value()]
                elif isinstance(w, QComboBox) and k not in ["area_selection", "tubing_id", "formation_selection"]:
                    # binary fields
                    data[k] = [1 if w.currentText() == "Ya" else 0]
            
            # 2. Categorical / Categorized Selection
            area = self.manual_inputs["area_selection"].currentText()
            data["area_north"] = [1 if area == "North" else 0]
            data["area_central"] = [1 if area == "Central" else 0]
            data["area_south"] = [1 if area == "South" else 0]
            
            formation = self.manual_inputs["formation_selection"].currentText()
            data["formation_TA"] = [1 if formation == "TA" else 0]
            data["formation_BR"] = [1 if formation == "BR" else 0]
            
            data["tubing_id"] = [self.manual_inputs["tubing_id"].currentText()]
            
            # 3. Calculate Derived Risks
            # flow_risk = avg(SCALE + Corrosive + Sand)
            flow_sum = data["prob_scale"][0] + data["prob_corrosive"][0] + data["prob_sand"][0]
            data["flow_risk"] = [flow_sum / 3.0]
            
            # problem_risk = avg(All 6 Risks)
            all_risk_sum = (data["prob_sand"][0] + data["prob_corrosive"][0] + data["prob_scale"][0] + 
                            data["prob_low_reservoir_pressure"][0] + data["prob_low_influx"][0] + data["prob_gas"][0])
            data["problem_risk"] = [all_risk_sum / 6.0]

            # Construct DataFrame
            df_to_predict = pd.DataFrame(data)
            df_to_predict["Well"] = ["Manual Input"]
            
            # Final Check: Ensure all features expected by the model are here (using defaults if missing)
            all_expected = (self.trainer.numerical_features + 
                           self.trainer.binary_features + 
                           self.trainer.categorical_features)
            for f in all_expected:
                if f not in df_to_predict.columns:
                    df_to_predict[f] = 0
        
        try:
            # Gunakan matriks konsensus sesuai permintaan user
            # Gather selected models from the checkboxes (if any)
            selected_models = None
            try:
                selected_models = [name for name, chk in self.consensus_checkboxes.items() if chk.isChecked()]
                if not selected_models:
                    selected_models = None
            except Exception:
                selected_models = None

            results = predictor.predict_consensus_matrix(df_to_predict, selected_models=selected_models)
            self.display_df_in_table(results, self.table_predict, is_consensus=True)
            self.predict_results_df = results
            # store original input for per-well SHAP
            self.last_pred_input_df = df_to_predict.copy()
            self.btn_export.setEnabled(True)
        except Exception as e:
            self.on_worker_error(f"Prediksi Gagal: {e}")
            import traceback
            traceback.print_exc()

    def export_results(self):
        if hasattr(self, 'predict_results_df'):
            save_path, _ = QFileDialog.getSaveFileName(self, "Simpan Hasil", "Hasil_Prediksi.xlsx", "Excel Files (*.xlsx)")
            if save_path:
                self.predict_results_df.to_excel(save_path, index=False)

    def export_report(self):
        # Export a PDF report with current figures and classification reports
        save_path, _ = QFileDialog.getSaveFileName(self, "Simpan Report PDF", "report.pdf", "PDF Files (*.pdf)")
        if not save_path:
            return
        try:
            with PdfPages(save_path) as pdf:
                # Eval figure
                try:
                    self.figure_eval.tight_layout()
                    pdf.savefig(self.figure_eval)
                except Exception:
                    pass
                # SHAP figure
                try:
                    self.figure.tight_layout()
                    pdf.savefig(self.figure)
                except Exception:
                    pass
                # Comparison figures
                try:
                    self.figure_compare.tight_layout()
                    pdf.savefig(self.figure_compare)
                except Exception:
                    pass
                try:
                    self.figure_compare_detail.tight_layout()
                    pdf.savefig(self.figure_compare_detail)
                except Exception:
                    pass
                # Param figure
                try:
                    self.figure_param.tight_layout()
                    pdf.savefig(self.figure_param)
                except Exception:
                    pass
                # Add classification report text page
                try:
                    fig_text = plt.figure(figsize=(8.27, 11.69))
                    txt = self.txt_report.toPlainText() if hasattr(self, 'txt_report') else ''
                    fig_text.text(0.01, 0.99, txt, va='top', wrap=True)
                    pdf.savefig(fig_text)
                    plt.close(fig_text)
                except Exception:
                    pass
            self.txt_report.append(f"Report exported: {save_path}")
        except Exception as e:
            self.on_worker_error(f"Gagal export report: {e}")

    # ================= UTILITIES =================
    def display_df_in_table(self, df, table_widget, is_consensus=False):
        """Display a DataFrame in the provided QTableWidget.
        If `is_consensus` is True (Decision table), add a Select button column
        to allow per-row SHAP viewing.
        """
        model_names = [
            "Random Forest",
            "XGBoost",
            "Gradient Boosting",
            "Extra Trees",
            "Logistic Regression",
            "LightGBM",
            "Stacking Classifier",
            "Easy Ensemble",
            "CatBoost",
        ]

        if is_consensus:
            headers = ["Select"] + df.columns.tolist()
            table_widget.setColumnCount(len(headers))
            table_widget.setHorizontalHeaderLabels(headers)
        else:
            table_widget.setColumnCount(df.shape[1])
            table_widget.setHorizontalHeaderLabels(df.columns.tolist())

        table_widget.setRowCount(df.shape[0])

        for i in range(df.shape[0]):
            if is_consensus:
                # Add Select button in column 0
                btn = QPushButton("SHAP")
                btn.setProperty('row', i)
                # capture current row in lambda default
                btn.clicked.connect(lambda checked, r=i: self.display_shap_for_row(r))
                table_widget.setCellWidget(i, 0, btn)

            for j in range(df.shape[1]):
                col_name = df.columns[j]
                val = df.iloc[i, j]

                # Format numbers
                if isinstance(val, (float, np.float64, np.float32)):
                    item = QTableWidgetItem(f"{val:.3f}")
                else:
                    item = QTableWidgetItem(str(val))

                # Special coloring for consensus matrix
                if is_consensus and col_name in model_names:
                    thr = self.trainer.best_thresholds.get(col_name, 0.5)
                    try:
                        if float(val) >= thr:
                            item.setBackground(Qt.GlobalColor.green)
                            item.setForeground(Qt.GlobalColor.white)
                        else:
                            item.setBackground(Qt.GlobalColor.red)
                            item.setForeground(Qt.GlobalColor.white)
                    except Exception:
                        pass

                if is_consensus and col_name == "Consensus":
                    if str(val) == "GO":
                        item.setBackground(Qt.GlobalColor.darkGreen)
                        item.setForeground(Qt.GlobalColor.white)
                    else:
                        item.setBackground(Qt.GlobalColor.darkRed)
                        item.setForeground(Qt.GlobalColor.white)

                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                # Insert at offset when select column present
                col_index = j + 1 if is_consensus else j
                table_widget.setItem(i, col_index, item)

        # Make columns stretch nicely
        table_widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table_widget.resizeColumnsToContents()

    def display_shap_for_row(self, row_index):
        # Helper to programmatically select a row and show SHAP
        try:
            self.table_predict.selectRow(row_index)
            # set current row then call existing handler
            self.display_shap_for_selected_well()
        except Exception as e:
            self.on_worker_error(f"Gagal memproses permintaan SHAP: {e}")

    def on_worker_error(self, error_msg):
        self.progress_bar.setVisible(False)
        self.btn_run_train.setEnabled(True)
        # Sederhanakan penampilan error, misalnya lewat report text
        self.txt_report.append(f"\n[ERROR]: {error_msg}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
