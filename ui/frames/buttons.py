from PySide6.QtWidgets import QWidget, QHBoxLayout, QPushButton, QVBoxLayout, QFrame, QLabel, QComboBox
from PySide6.QtCore import Signal

class ButtonFrame(QWidget):
    """Frame containing control buttons for navigation and automation."""
    
    # Define signals
    export_clicked = Signal()
    back_clicked = Signal()
    next_clicked = Signal()
    integrate_clicked = Signal()
    automation_clicked = Signal()  # Changed from automation_toggled
    batch_search_clicked = Signal()
    deconvolve_ms_clicked = Signal()
    detector_selected = Signal(str)  # user picked a channel

    def __init__(self, parent=None):
        super().__init__(parent)
        
        # Create main layout
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(0, 0, 0, 0)
        
        # Create first row frame for main buttons
        self.row1_frame = QFrame()
        self.row1_layout = QHBoxLayout(self.row1_frame)
        self.row1_layout.setContentsMargins(0, 0, 0, 0)
        
        # Create buttons for first row
        self.export_button = QPushButton("Export")
        self.export_button.setEnabled(False)  # Disabled by default
        self.export_button.clicked.connect(self.export_clicked)
        
        self.back_button = QPushButton("Back")
        self.back_button.clicked.connect(self.back_clicked)
        
        self.next_button = QPushButton("Next")
        self.next_button.clicked.connect(self.next_clicked)
        
        self.integrate_button = QPushButton("Integrate")
        self.integrate_button.clicked.connect(self.integrate_clicked)
        
        # Add buttons to first row
        self.row1_layout.addWidget(self.export_button)
        self.row1_layout.addWidget(self.back_button)
        self.row1_layout.addWidget(self.next_button)
        self.row1_layout.addWidget(self.integrate_button)
        self.row1_layout.addStretch(1)  # Add stretch to push buttons to the left

        # Detector channel shown; new samples open on the chosen channel when they have it
        self.detector_label = QLabel("Detector:")
        self.detector_combo = QComboBox()
        self.detector_combo.setAccessibleName("Detector channel")
        self.detector_combo.setMinimumWidth(90)
        self.detector_combo.setToolTip(
            "<p>Detector channel to display. Changing it reloads the current sample.</p>"
            "<p>Samples opened afterwards (folder navigator, Back/Next) open on the same "
            "channel when they have it; otherwise on their default channel.</p>")
        self.detector_combo.setEnabled(False)
        self.detector_combo.textActivated.connect(self.detector_selected)
        self.row1_layout.addWidget(self.detector_label)
        self.row1_layout.addWidget(self.detector_combo)
        
        # Create second row frame for automation controls
        self.row2_frame = QFrame()
        self.row2_layout = QHBoxLayout(self.row2_frame)
        self.row2_layout.setContentsMargins(0, 0, 0, 0)
        
        # Replace checkbox with button (CHANGE HERE)
        self.automation_button = QPushButton("Batch Process All Files")
        self.automation_button.setToolTip("Process and perform MS search on all sample files in the directory")
        self.automation_button.clicked.connect(self.automation_clicked.emit)
        self.row2_layout.addWidget(self.automation_button)
        
        # Add batch search button
        self.batch_search_button = QPushButton("MS Search All")
        self.batch_search_button.setToolTip("Search MS library for all integrated peaks")
        self.batch_search_button.clicked.connect(self.batch_search_clicked.emit)
        self.batch_search_button.setEnabled(False)  # Disabled by default
        self.row2_layout.addWidget(self.batch_search_button)

        self.deconvolve_ms_button = QPushButton("Deconvolve MS")
        self.deconvolve_ms_button.setToolTip(
            "<p>Give each integrated FID peak a cleaner mass spectrum, built from the ions that "
            "elute with it. Settings: MS Options → Spectral Deconvolution.</p>")
        self.deconvolve_ms_button.setEnabled(False)
        self.deconvolve_ms_button.clicked.connect(self.deconvolve_ms_clicked)
        self.row2_layout.addWidget(self.deconvolve_ms_button)

        # Add rows to main layout
        self.layout.addWidget(self.row1_frame)
        self.layout.addWidget(self.row2_frame)
    
    def set_detectors(self, detectors, current=None):
        """List the open file's channels and show `current`. Disabled with fewer than two."""
        self.detector_combo.blockSignals(True)
        self.detector_combo.clear()
        self.detector_combo.addItems([str(d) for d in detectors or []])
        if current in (detectors or []):
            self.detector_combo.setCurrentIndex(list(detectors).index(current))
        self.detector_combo.blockSignals(False)
        self.detector_combo.setEnabled(self.detector_combo.count() > 1)

    def enable_export(self, enabled=True):
        """Enable or disable the export button."""
        self.export_button.setEnabled(enabled)