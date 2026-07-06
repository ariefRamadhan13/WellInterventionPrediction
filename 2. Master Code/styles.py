def get_stylesheet():
    """Mengembalikan QSS untuk tema aplikasi yang modern dan profesional."""
    return """
    QMainWindow {
        background-color: #f5f7fa;
    }

    /* Tab Widget Styling */
    QTabWidget::pane {
        border: 1px solid #dcdfe6;
        background: white;
        border-radius: 8px;
        top: -1px;
    }

    QTabBar::tab {
        background: #f0f4f8; /* lighter gray for enabled tabs */
        border: 1px solid #dcdfe6;
        padding: 9px 18px;
        margin-right: 4px;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        font-weight: bold;
        color: #606266;
    }

    /* Disabled tabs - darker gray to indicate not clickable */
    QTabBar::tab:!enabled {
        background: #9ea3a8; /* darker gray */
        color: #f5f7fa; /* light text on dark background */
        border-color: #9ea3a8;
    }

    QTabBar::tab:selected {
        background: white;
        border-bottom-color: white;
        color: #409eff;
    }

    /* GroupBox Styling */
    QGroupBox {
        font-weight: bold;
        border: 2px solid #ebeef5;
        border-radius: 10px;
        margin-top: 20px;
        padding-top: 20px;
        background-color: white;
    }

    QGroupBox::title {
        subcontrol-origin: margin;
        subcontrol-position: top center;
        padding: 5px 15px;
        background-color: #409eff;
        color: white;
        border-radius: 15px;
    }

    /* Button Styling */
    QPushButton {
        background-color: #409eff;
        color: white;
        border-radius: 6px;
        padding: 10px 20px;
        font-weight: bold;
        border: none;
    }

    QPushButton:hover {
        background-color: #66b1ff;
    }

    QPushButton:pressed {
        background-color: #3a8ee6;
    }

    QPushButton#secondary {
        background-color: #909399;
    }

    QPushButton#success {
        background-color: #67c23a;
    }

    /* Table & ScrollArea Styling */
    QTableWidget {
        border: 1px solid #ebeef5;
        gridline-color: #ebeef5;
        background-color: white;
    }

    QHeaderView::section {
        background-color: #f5f7fa;
        padding: 8px;
        border: 1px solid #ebeef5;
        font-weight: bold;
    }

    /* Input & SpinBox */
    QSpinBox, QDoubleSpinBox, QSlider {
        padding: 5px;
        border: 1px solid #dcdfe6;
        border-radius: 4px;
    }

    /* Labels */
    QLabel#header {
        font-size: 20px;
        font-weight: bold;
        color: #303133;
        margin: 4px;
    }

    QLabel#logo_placeholder {
        color: #909399;
        border: 1px dashed #c0c4cc;
        border-radius: 8px;
        padding: 4px;
        font-size: 11px;
    }

    QLabel#stats_value {
        font-size: 18px;
        font-weight: bold;
        color: #409eff;
    }
    """
