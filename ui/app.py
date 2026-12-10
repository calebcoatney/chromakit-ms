from PySide6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QStatusBar, QVBoxLayout, 
    QMessageBox, QTableWidget, QTableWidgetItem, QDialog, 
    QPushButton, QFileDialog, QHeaderView, QProgressDialog, 
    QApplication, QCheckBox, QLabel, QComboBox, QDialogButtonBox,
    QTabWidget  # Add QTabWidget to imports
)
from PySide6.QtCore import Qt, Slot, QThreadPool, QTimer, QSettings, QThread, Signal
from PySide6.QtGui import QIcon, QBrush, QColor
from ui.frames.tree import FileTreeFrame
from ui.frames.plot import PlotFrame
from ui.frames.parameters import ParametersFrame
from ui.frames.ms import MSFrame
from ui.frames.rt_table import RTTableFrame
from ui.frames.quantitation import QuantitationFrame
from ui.frames.rf_table import RFTableFrame
from ui.frames.buttons import ButtonFrame
from ui.dialogs.automation_dialog import AutomationDialog
from ui.dialogs.export_settings_dialog import ExportSettingsDialog
from ui.dialogs.scaling_factors_dialog import ScalingFactorsDialog
from ui.dialogs.update_dialog import UpdateDialog
from logic.automation_worker import AutomationWorker
from logic.processor import ChromatogramProcessor
from logic.batch_search import BatchSearchWorker
from logic.ms_weighting import DEFAULT_WEIGHTING
import numpy as np
import pandas as pd
import rainbow as rb
import sys
import os
import json
import logging
import datetime
import time
import traceback
import matplotlib

# Import the data handler directly as a required dependency
from logic.data_handler import DataHandler
from logic.segments import baseline_break_times, breaks_inside_peaks_timed, segments_view

logger = logging.getLogger(__name__)

# Resolved from this file, not the working directory: in a frozen onedir build ui/app.py sits in
# _internal/ui/, so this is _internal/resources/file.ico (bundled by packaging/windows/chromakit.spec).
ICON_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resources", "file.ico")


def _quality_text(peak):
    """Peak-table quality text and colour: saturated, then check, then skim, then OK.

    A skim whose other side is outside every window still shows: a rider without a reported parent,
    a parent whose riders are all unreported.
    """
    if getattr(peak, 'is_saturated', False):
        return "⚠️ SATURATED", QColor(128, 0, 128)
    if getattr(peak, 'is_convoluted', False):
        return "⚠️ Check", QColor(255, 0, 0)
    skim_parent = getattr(peak, 'skim_parent', None)
    skim_children = getattr(peak, 'skim_children', None)
    decision = getattr(peak, 'skim_decision', None)
    text = None
    if decision is not None and decision.get('decision') == 'split':
        text = "Split (rule)"
    elif skim_parent is not None:
        text = f"Skimmed from #{skim_parent}"
    elif getattr(peak, 'skim_model', None) is not None:
        text = "Skimmed (parent not reported)"
    elif skim_children:
        text = "Riders: " + ", ".join(f"#{n}" for n in skim_children)
    elif getattr(peak, 'area_before_skim', None) is not None:
        text = "Riders: not reported"
    if text is None:
        return "OK", QColor(0, 128, 0)
    if getattr(peak, 'skim_near_threshold', False):
        text += " · near threshold"
    return text, QColor(0, 90, 160)


def _d_folder_channels(d_path):
    """Detector channels (*.ch names) in an Agilent .D folder, without reading the data."""
    try:
        return sorted(f[:-3] for f in os.listdir(d_path) if f.lower().endswith('.ch'))
    except OSError:
        return []


class _UpdateCheckThread(QThread):
    """Asks GitHub for the latest release once; emits only when there is a usable answer."""
    found = Signal(str, str)

    def run(self):
        from logic.update_check import latest_release
        result = latest_release()
        if result:
            self.found.emit(*result)


class ChromaKitApp(QMainWindow):
    """Main application window for ChromaKit."""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ChromaKit")
        self.resize(1600, 800)
        self.setWindowIcon(QIcon(ICON_PATH))
        
        # Batch state (set per job by start_batch_processing)
        self._gc12_records = {}
        self._batch_cancelled = False

        # Initialize processor
        self.processor = ChromatogramProcessor()

        # Interactive processing and integration run off the UI thread. Each request bumps
        # its generation; a result whose generation is no longer current is dropped.
        self._compute_runner = self._make_compute_runner()
        self._processing_generation = 0
        self._integration_generation = 0
        self._processing_pending = False
        self._integrate_after_processing = False
        
        # Add flag to track if real data is loaded
        self.real_data_loaded = False
        
        # Current signal profile (set on file load for both .C and .D paths)
        self.current_profile = None
        
        # Initialize data handler
        self.data_handler = DataHandler()
        
        # GCxGC mode flags
        self._gcxgc_mode: bool = False
        self._has_ms_data: bool = True          # set per load by _apply_ms_visibility
        self._ui_mode: str = "chromatography"   # set per load by set_mode
        self._gcxgc_metadata: dict = {}
        self._gcxgc_proc = None
        self._gcxgc_peaks: list = []
        self._gcxgc_run = None
        # Provenance of the current peak set, for the JSON record: the parameters that produced
        # the peaks, and the library search (if any) that annotated them.
        self._gcxgc_export_settings: dict = {}
        self._gcxgc_search_info: dict = {"library": None, "search_method": None, "complete": None}
        
        # Load scaling factors from settings
        # self.signal_factor / self.area_factor are numeric mirrors (never None) of
        # the method's scaling, kept in sync with current_method. data_handler and
        # export_manager (logic/export_manager.py) require guaranteed-numeric values,
        # so 'no scaling' is represented here as 1.0 (and as None on the method).
        _settings = QSettings("CalebCoatney", "ChromaKit")
        self.signal_factor = _settings.value("scaling/signal_factor", 1.0, type=float)
        self.area_factor = _settings.value("scaling/area_factor", 1.0, type=float)
        self.data_handler.signal_factor = self.signal_factor
        
        # Initialize export manager
        from logic.export_manager import ExportManager
        self.export_manager = ExportManager(self)
        
        # Create central widget and main layout
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QHBoxLayout(self.central_widget)
        
        # Create and add file tree frame to the left side
        self.file_tree = FileTreeFrame()
        self.main_layout.addWidget(self.file_tree)
        
        # Create a container for plot and buttons
        self.plot_container = QWidget()
        self.plot_layout = QVBoxLayout(self.plot_container)
        self.plot_layout.setContentsMargins(0, 0, 0, 0)
        
        # Create and add plot frame to the container
        self.plot_frame = PlotFrame()
        self.plot_layout.addWidget(self.plot_frame)
        
        # Create and add button frame below the plot
        self.button_frame = ButtonFrame()
        self.plot_layout.addWidget(self.button_frame)
        
        # Add the plot container to the main layout
        self.main_layout.addWidget(self.plot_container, 1)  # stretch factor = 1
        
        # Create and add parameters frame to the right side
        self.parameters_frame = ParametersFrame()
        
        # Create and add MS frame to the far right
        self.ms_frame = MSFrame()

        # Create RT Table frame
        self.rt_table_frame = RTTableFrame()
        
        # Create RF Table frame
        self.rf_table_frame = RFTableFrame()
        
        # Create Quantitation frame
        self.quantitation_frame = QuantitationFrame()
        
        # Create a tab widget for the right-side panels
        self.right_tabs = QTabWidget()
        self.right_tabs.addTab(self.parameters_frame, "Parameters")
        self.right_tabs.addTab(self.ms_frame, "Mass Spectrometry")
        self.right_tabs.addTab(self.rt_table_frame, "RT Table")
        self.right_tabs.addTab(self.rf_table_frame, "RF Table")
        self.right_tabs.addTab(self.quantitation_frame, "Quantitation")
        self.right_tabs.setMinimumWidth(350) # Ensure the tab widget has a reasonable minimum width
        
        # Add the tab widget to the main layout
        self.main_layout.addWidget(self.right_tabs)
        
        # Create status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        # Permanent indicator of the applied method (kept in sync by _update_window_title).
        self.method_label = QLabel()
        self.method_label.setAccessibleName("Current method")
        self.status_bar.addPermanentWidget(self.method_label)

        # No trace until a file loads; parameter edits before then must not process anything.
        self.current_x = None
        self.current_y = None
        self._last_ms_peak_index = None
        self._deconvolve_ms_run = False
        self._deconv_inspector = None

        # ── Document model: current_method is the always-present atom ──────────
        from logic.method import ChromaMethod, RiderParams
        # rider passed explicitly: a dict without 'rider' migrates to split (old files),
        # but a new session defaults to automatic tail skim.
        self.current_method = ChromaMethod(name="Untitled", signal_type="gc", rider=RiderParams())
        # Seed the freshly-created method's scaling from session defaults (QSettings)
        # so the method is the single source of truth from the start. Store 1.0 as
        # None ("no scaling").
        self.current_method.signal_factor = None if self.signal_factor == 1.0 else self.signal_factor
        self.current_method.area_factor = None if self.area_factor == 1.0 else self.area_factor
        self.current_method_path = None
        self._method_dirty = False
        self._loading_method = False
        # ──────────────────────────────────────────────────────────────────────

        # Connect signals - only connecting those signals that currently exist
        self.file_tree.file_selected.connect(self.on_file_selected)
        self.file_tree.d_folder_opened.connect(self.on_file_selected)
        self.file_tree.directory_opened.connect(self.on_directory_opened)
        self.plot_frame.point_selected.connect(self.on_point_selected)
        self.plot_frame.peak_selected.connect(self._on_gcxgc_peak_selected)
        self.parameters_frame.parameters_changed.connect(self.on_parameters_changed)
        self.parameters_frame.parameters_changed.connect(self._on_params_writeback)
        self.parameters_frame.rt_guided_detection_changed.connect(self._on_rt_guided_detection_changed)
        self.parameters_frame.save_method_requested.connect(self.save_method)
        self.parameters_frame.load_method_requested.connect(self.load_method)
        self.parameters_frame.gcxgc_display_changed.connect(self._on_gcxgc_display_changed)
        self._open_segment_state = None   # the open segment's draft, as segment_state_changed last sent it
        # Segment warnings as (time, message): the last processing's baseline notes, and the
        # breaks inside peaks of the last Integrate (stale once processing reruns)
        self._baseline_warnings = []
        self._peak_warnings = []
        self._baseline_ms_range = None    # the MS range the last processing used
        self.parameters_frame.segment_state_changed.connect(self._on_segment_state_changed)
        # Segment editing on the plot (shift-drag, right-click, edge drag, Esc)
        self.plot_frame.segment_span_requested.connect(self._on_segment_span_requested)
        self.plot_frame.baseline_change_requested.connect(self.parameters_frame.segment_add_partway)
        self.plot_frame.segment_edge_moved.connect(self.parameters_frame.segment_set_edge)
        self.plot_frame.segment_escape.connect(self.parameters_frame.cancel_open_segment)
        
        # Connect button frame signals
        self.button_frame.export_clicked.connect(self.on_export)
        self.button_frame.back_clicked.connect(self.on_previous_sample)
        self.button_frame.next_clicked.connect(self.on_next_sample)
        self.button_frame.integrate_clicked.connect(self.on_integrate)
        self.button_frame.automation_clicked.connect(self.on_automation_clicked)
        self.button_frame.batch_search_clicked.connect(self.run_batch_ms_search)
        self.button_frame.deconvolve_ms_clicked.connect(self._on_deconvolve_ms_clicked)
        # Channel the user last chose; interactive loads open on it when the file has it
        self._preferred_detector = QSettings("CalebCoatney", "ChromaKit").value("view/detector_channel", "") or None
        self.button_frame.detector_selected.connect(self._on_detector_selected)

        # Connect RT table signals
        self.rt_table_frame.rt_table_changed.connect(self.on_rt_table_changed)
        self.rt_table_frame.rt_table_changed.connect(self._on_rt_writeback)
        
        # Connect RF table signals
        self.rf_table_frame.rf_table_changed.connect(self._on_rf_writeback)
        
        # Connect quantitation signals
        self.quantitation_frame.quantitation_changed.connect(self.on_quantitation_changed)
        self.quantitation_frame.quantitation_changed.connect(self._on_quant_writeback)
        self.quantitation_frame.requantitate_requested.connect(self.run_quantitation_for_current_strategy)
        
        # Add this new connection for MS spectrum viewing
        self.plot_frame.ms_spectrum_requested.connect(self.on_ms_spectrum_requested)

        # Add this connection for peak-specific spectrum extraction
        self.plot_frame.peak_spectrum_requested.connect(self.on_peak_spectrum_requested)
        
        # Add connection for MS search completion (NEW)
        if hasattr(self.ms_frame, 'search_completed'):
            self.ms_frame.search_completed.connect(self.on_ms_search_completed)
        self.ms_frame.inspect_requested.connect(self._on_inspect_requested)
        
        # Add this new connection for MS search request
        self.plot_frame.ms_search_requested.connect(self.on_ms_search_requested)
        
        # Add this new connection for edit assignment requests
        self.plot_frame.edit_assignment_requested.connect(self.on_edit_assignment_requested)
        
        # Add connection for RT assignment requests
        self.plot_frame.rt_assignment_requested.connect(self.on_rt_assignment_requested)
        
        # Connect add to RT table signal
        self.plot_frame.add_to_rt_table_requested.connect(self.on_add_to_rt_table_requested)

        # Connect MS baseline correction button
        self.parameters_frame.ms_baseline_clicked.connect(self.perform_ms_baseline_correction)

        # Process menu
        process_menu = self.menuBar().addMenu("Process")

        # Add batch processing option
        batch_action = process_menu.addAction("Batch Process Directories...")
        batch_action.triggered.connect(self.show_batch_queue_dialog)
        
        # Show a simple welcome message instead of generating dummy data
        self.status_bar.showMessage("Welcome to ChromaKit. Please load a data file to begin.")
        
        # Add a Settings menu after Process menu
        settings_menu = self.menuBar().addMenu("Settings")
        
        # Add export settings option
        export_settings_action = settings_menu.addAction("Export Settings...")
        export_settings_action.triggered.connect(self.show_export_settings_dialog)
        
        # Add scaling factors option
        scaling_action = settings_menu.addAction("Scaling Factors...")
        scaling_action.triggered.connect(self.show_scaling_factors_dialog)

        # Add parameter visibility option
        param_vis_action = settings_menu.addAction("Configure Visible Parameters...")
        param_vis_action.triggered.connect(self.show_parameter_visibility_dialog)

        # Apply saved parameter visibility on startup
        from ui.dialogs.parameter_visibility_dialog import load_visibility_settings
        self.parameters_frame.set_section_visibility(load_visibility_settings())
        
        # Add a Tools menu
        tools_menu = self.menuBar().addMenu("Tools")
        
        # Add JSON ↔ Excel Converter
        self.converter_action = tools_menu.addAction("JSON ↔ Excel Converter...")
        self.converter_action.triggered.connect(self.show_json_excel_converter)
        
        # Batch .C conversion tools
        tools_menu.addSeparator()
        self.batch_convert_action = tools_menu.addAction("Batch Convert to .C…")
        self.batch_convert_action.triggered.connect(self.show_batch_convert_dialog)
        self.batch_extract_action = tools_menu.addAction("Extract from .C…")
        self.batch_extract_action.triggered.connect(self.show_batch_extract_dialog)
        
        # Theme state
        self.current_theme = 'light'
        self.matplotlib_theme_colors = None
        self.apply_stylesheet(self.current_theme)

        # Add theme toggle to Settings menu
        self.theme_action = settings_menu.addAction("Toggle Dark/Light Mode")
        self.theme_action.triggered.connect(self.toggle_theme)

        self.update_check_action = settings_menu.addAction("Check for Updates at Startup")
        self.update_check_action.setCheckable(True)
        self.update_check_action.setChecked(self._update_check_enabled_setting())
        self.update_check_action.toggled.connect(
            lambda on: QSettings("CalebCoatney", "ChromaKit").setValue("updates/check_at_startup", on))

        # Integrate on sample load and parameter change, so Integrate needn't be clicked each time
        self.auto_integrate_action = settings_menu.addAction("Integrate Automatically")
        self.auto_integrate_action.setCheckable(True)
        auto = QSettings("CalebCoatney", "ChromaKit").value("integration/auto_integrate", True)
        self.auto_integrate_action.setChecked(auto in (True, "true", "True", 1, "1"))
        self.auto_integrate_action.toggled.connect(self._on_auto_integrate_toggled)
        # Coalesces a burst of parameter edits into one integration
        self._auto_integrate_timer = QTimer(self)
        self._auto_integrate_timer.setSingleShot(True)
        self._auto_integrate_timer.setInterval(250)
        self._auto_integrate_timer.timeout.connect(self._auto_integrate)

        # Push the (Untitled) document into every frame and set the title.
        self._apply_method_to_frames()
        self._update_window_title()

        # Update notice: one background check at startup; failures are silent.
        self.update_button = None
        self._update_thread = None
        if self._update_check_enabled_setting() and not os.environ.get("CHROMAKIT_NO_UPDATE_CHECK"):
            self._update_thread = _UpdateCheckThread(self)
            self._update_thread.found.connect(self._on_update_found)
            self._update_thread.start()

    def _update_check_enabled_setting(self) -> bool:
        value = QSettings("CalebCoatney", "ChromaKit").value("updates/check_at_startup", True)
        return value in (True, "true", "True", 1, "1")

    def _on_auto_integrate_toggled(self, on):
        QSettings("CalebCoatney", "ChromaKit").setValue("integration/auto_integrate", on)
        if on:
            self._schedule_auto_integrate()

    def _make_compute_runner(self):
        from ui.background_compute import SerialComputeRunner
        return SerialComputeRunner(self)

    def _invalidate_background_work(self):
        """Drop every in-flight processing and integration result (the sample changed)."""
        self._processing_generation += 1
        self._integration_generation += 1
        self._processing_pending = False
        self._integrate_after_processing = False

    def _request_processing(self, new_file=False, done_message=None):
        """Process the current sample off the UI thread; only the newest request is drawn.

        Integrates afterwards when Integrate was clicked meanwhile, or (debounced) when
        Integrate Automatically is on."""
        if self.current_x is None or self.current_y is None:
            return
        if getattr(self, 'current_batch_directory', None):
            # A batch shares this sample state with its worker: keep the synchronous path.
            self.process_and_display(self.current_x, self.current_y, new_file=new_file,
                                     profile=self.current_profile)
            if done_message:
                self.status_bar.showMessage(done_message)
            return
        if len(self.current_x) != len(self.current_y):
            print(f"Data length mismatch: x={len(self.current_x)}, y={len(self.current_y)}")
            return
        inputs = self._processing_inputs(self.current_x, self.current_y, self.current_profile)
        self._invalidate_background_work()
        self._processing_pending = True
        generation = self._processing_generation

        def is_current():
            return generation == self._processing_generation

        def done(processed):
            self._processing_pending = False
            self._commit_processing(processed, inputs, new_file=new_file)
            if done_message:
                self.status_bar.showMessage(done_message)
            if self._integrate_after_processing:
                self._integrate_after_processing = False
                self.on_integrate()
            else:
                self._schedule_auto_integrate()

        def failed(error):
            self._processing_pending = False
            self._integrate_after_processing = False
            self.status_bar.showMessage(f"Processing failed: {error}")

        self._compute_runner.submit(lambda: self._compute_processing(inputs), done, failed,
                                    is_current=is_current)

    def _schedule_auto_integrate(self):
        """Integrate shortly, if Integrate Automatically is on (restarts on each call)."""
        action = getattr(self, 'auto_integrate_action', None)
        if action is not None and action.isChecked():
            self._auto_integrate_timer.start()

    def _auto_integrate(self):
        """Run Integrate as if clicked, when there is a 1D sample and peak detection is on."""
        if self._gcxgc_mode or getattr(self, 'current_processed', None) is None:
            return
        if getattr(self, 'current_batch_directory', None):
            return      # a batch run integrates each sample itself
        peaks = self.parameters_frame.get_parameters()
        if not (peaks['peaks'].get('enabled') or peaks.get('negative_peaks', {}).get('enabled')):
            return
        self.on_integrate()

    def _on_update_found(self, version: str, url: str) -> None:
        from chromakit_version import __version__
        from logic.update_check import is_newer
        if not is_newer(version, __version__):
            return
        self._update_url, self._update_version = url, version
        if self.update_button is None:
            self.update_button = QPushButton()
            self.update_button.clicked.connect(self._show_update_dialog)
            self.statusBar().addPermanentWidget(self.update_button)
        self.update_button.setText(f"Update available: v{version}")
        self.update_button.setToolTip(f"How to update to ChromaKit {version}")
        self.update_button.setVisible(True)

    def _show_update_dialog(self) -> None:
        from logic.update_check import detect_install
        kind, source_dir = detect_install()
        UpdateDialog(self._update_version, self._update_url, kind, source_dir, self).exec()

    def _apply_method_to_frames(self):
        """Push current_method into each frame, guarded so frame change
        signals (wired to write-back slots) do not feed back during a load."""
        self._loading_method = True
        try:
            self.parameters_frame.apply_method(self.current_method)
            self._clear_segment_warnings()   # they described the previous method's processing
            if self._gcxgc_mode and self._gcxgc_run is not None:
                # apply_method rebuilt the widgets: give them the run's file values back
                self.parameters_frame.set_gcxgc_run_info(self._gcxgc_run)
            self.rt_table_frame.apply_method(self.current_method)
            if self.rf_table_frame is not None:
                self.rf_table_frame.apply_method(self.current_method)
            self.quantitation_frame.apply_method(self.current_method)
            # apply_method rebuilt the MS-only widgets visible: gate them for the open file
            self._apply_ms_visibility(self._has_ms_data)
        finally:
            self._loading_method = False

    def _mark_dirty(self, dirty=True):
        """Set the document dirty flag and refresh the window title."""
        self._method_dirty = dirty
        self._update_window_title()

    def _update_window_title(self):
        """Title is document-driven: 'Name* — ChromaKit [— Profile]'."""
        name = self.current_method.name if self.current_method else "Untitled"
        star = "*" if self._method_dirty else ""
        title = f"{name}{star}  \u2014  ChromaKit"
        if getattr(self, "current_profile", None) is not None:
            title += f"  \u2014  {self.current_profile.display_name}"
        self.setWindowTitle(title)
        if getattr(self, "method_label", None) is not None:
            self.method_label.setText(f"Method: {name}{star}")
            path = getattr(self, "current_method_path", None)
            self.method_label.setToolTip(str(path) if path else "Not saved")

    def _open_channel(self):
        """The open file's detector channel, or None when no file is open or it is unknown."""
        detector = getattr(self.data_handler, "current_detector", None)
        return detector if detector and detector != "Unknown" else None

    def _on_detector_selected(self, detector):
        """The user picked a channel: remember it for new samples and reload the shown one on it."""
        self._preferred_detector = detector
        QSettings("CalebCoatney", "ChromaKit").setValue("view/detector_channel", detector)
        folder = getattr(self, 'current_directory_path', None)
        if folder and detector != self._open_channel():
            self.on_file_selected(folder, detector=detector)
            self.status_bar.showMessage(f"Changed detector to {detector}")

    def _stamped_method_copy(self):
        """A copy of the current method recording the open channel, for saving.

        Batch runs prefill the channel from it. Read from data_handler at save time
        (not from a batch-swapped method). Keeps the method's detector when no file
        is open or the channel is unknown. The caller adopts the copy as
        current_method only after it is written, so a failed save changes nothing.
        """
        method = self.current_method.model_copy(deep=True)
        detector = self._open_channel()
        if detector:
            method.detector = detector
        return method

    def save_method(self):
        """Always ask where to save, starting from the loaded file.

        A loaded method is often a shared one (e.g. the rapids-bridge methods
        the C1 controller runs), so Save never writes over it without the file
        dialog; the dialog itself confirms replacing an existing file.
        """
        from pathlib import Path
        # An open segment is saved first; its write-back reaches current_method via parameters_changed
        if not self.parameters_frame.commit_open_segment():
            self.status_bar.showMessage(
                "Method not saved: the open segment has an error (see the segment editor); fix it or Cancel it")
            return
        start = (str(self.current_method_path) if self.current_method_path
                 else f"{self.current_method.name}.chromethod")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Method", start,
            "ChromaKit Method (*.chromethod)",
        )
        if not path:
            return
        try:
            method = self._stamped_method_copy()
            method.name = Path(path).stem
            method.to_file(path)
            self.current_method = method
            self.current_method_path = Path(path)
            self._mark_dirty(False)
            self._update_window_title()
            self.status_bar.showMessage(f"Saved method '{self.current_method.name}'; it is now the current method")
        except Exception as e:
            QMessageBox.critical(self, "Save Method Failed", str(e))

    def load_method(self):
        from pathlib import Path
        from logic.method import ChromaMethod
        if not self._maybe_prompt_save():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Method", "", "ChromaKit Method (*.chromethod)",
        )
        if not path:
            return
        try:
            method = ChromaMethod.from_file(path)
        except Exception as e:
            QMessageBox.critical(self, "Load Method Failed", str(e))
            return
        previous_signal_factor = self.signal_factor
        self.current_method = method
        self._sync_scaling_from_method()
        self.current_method_path = Path(path)
        self._apply_method_to_frames()
        self._mark_dirty(False)
        self._update_window_title()
        self._reapply_method_to_open_file(previous_signal_factor)

    def _reapply_method_to_open_file(self, previous_signal_factor):
        """After a user-driven method load, bring the open file in line with the method.

        Reloads when the signal factor (applied at load time) changed or the method names
        another detector present in the file; otherwise reprocesses the loaded data the way
        a parameter edit does. No-op without an open file. Not used by the batch swaps.
        """
        folder = getattr(self, 'current_directory_path', None)
        if not folder:
            return
        method = self.current_method
        sample = os.path.basename(folder)
        note = ""
        detector = None
        wanted = method.detector
        if wanted and wanted != self.data_handler.current_detector:
            available = (self.current_cf.get_available_detectors() if getattr(self, 'current_cf', None) is not None
                         else self.data_handler.get_available_detectors())
            if wanted in available:
                detector = wanted
            else:
                note = f"Method detector {wanted} not in this file; showing {self.data_handler.current_detector}. "
        load_message = ""
        if detector is not None or self.signal_factor != previous_signal_factor:
            # A .C load with no detector auto-detects the default channel: name the open one.
            self.on_file_selected(folder, detector=detector or self._open_channel())   # reloads and reprocesses once
            if self.current_x is None and not self._gcxgc_mode:
                return      # the reload failed or was cancelled; keep its message in the status bar
            # keep the load's own warnings (MS offset active, GCxGC layout ignored)
            load_message = self.status_bar.currentMessage() + "; "
        elif self._gcxgc_mode:
            if self._gcxgc_run is not None:
                try:
                    self._apply_gcxgc_layout_from_ui()
                except ValueError as e:
                    note += f"GCxGC layout from the method ignored: {e}. "
                self._render_gcxgc_frames()
        elif self.current_x is not None and self.current_y is not None:
            self._request_processing()
        self.status_bar.showMessage(f"{load_message}{note}Applied method '{method.name}' to {sample}")

    def apply_batch_method(self, method):
        """Make *method* the active method for one batch detector run.

        Main thread only. Applies the method's scaling and parameters without
        touching the method file path or the unsaved-changes flag; the user's
        own method is restored when the batch ends. ``None`` (a run with no
        method file) means the user's own method, not the previous run's.
        """
        if method is None:
            state = getattr(self, '_batch_saved_method_state', None)
            if state is None:
                raise RuntimeError("apply_batch_method(None) outside a per-detector batch")
            method = state[0]
        self.current_method = method.model_copy(deep=True)
        self._sync_scaling_from_method()
        self._apply_method_to_frames()

    def _save_method_state_for_batch(self):
        self._batch_saved_method_state = (
            self.current_method,
            self.current_method_path,
            self._method_dirty,
            getattr(self.data_handler, 'current_detector', None),
        )

    def _restore_method_state_after_batch(self):
        state = getattr(self, '_batch_saved_method_state', None)
        if state is None:
            return
        self._batch_saved_method_state = None
        method, path, dirty, detector = state
        self.current_method = method
        self.current_method_path = path
        self._sync_scaling_from_method()
        self._apply_method_to_frames()
        if detector is not None:
            self.data_handler.current_detector = detector
        self._mark_dirty(dirty)

    def _sync_scaling_from_method(self):
        """Pull scaling from current_method into session state (self.* and the
        data handler). None/0 on the method => x1 in the session. Called after a
        method is loaded so the loaded method reproduces its processing context
        with no separate scaling-dialog step."""
        self.signal_factor = self.current_method.signal_factor or 1.0
        self.area_factor = self.current_method.area_factor or 1.0
        self.data_handler.signal_factor = self.signal_factor

    def _maybe_prompt_save(self) -> bool:
        if not self._method_dirty:
            return True
        resp = QMessageBox.question(
            self, "Unsaved Changes",
            f"Save changes to '{self.current_method.name}'?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )
        if resp == QMessageBox.Cancel:
            return False
        if resp == QMessageBox.Save:
            self.save_method()
            return not self._method_dirty  # False if save was cancelled at the file dialog
        return True  # Discard

    def closeEvent(self, event):
        if not self._maybe_prompt_save():
            event.ignore()
            return
        # The request times out at 5 s; never let Qt destroy a running thread.
        thread = getattr(self, "_update_thread", None)
        if thread is not None:
            thread.wait(6000)
        # Never let Qt destroy a running MS-library load thread either.
        load_thread = getattr(getattr(self, "ms_frame", None), "load_thread", None)
        if load_thread is not None and load_thread.isRunning():
            load_thread.wait()
        self._invalidate_background_work()
        self._compute_runner.shutdown()
        super().closeEvent(event)

    def _on_params_writeback(self, params):
        """Pull the processing-params slice back into current_method when the
        user edits parameters. Guarded during programmatic loads."""
        if self._loading_method:
            return
        from logic.method import ChromaMethod
        # Rebuild the processing-params slice into current_method, preserving identity fields.
        try:
            updated = ChromaMethod.from_gui_params(
                params,
                name=self.current_method.name,
                signal_type=self.current_method.signal_type,
            )
        except ValueError as exc:  # pydantic's ValidationError is a ValueError
            # current_method keeps its last valid state, so Save Method would not write these
            # parameters: say so instead of leaving only a traceback in the console
            logger.exception("Parameters not written to the method: %s", exc)
            if hasattr(exc, 'errors'):
                err = exc.errors()[0]
                reason = f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
            else:
                reason = str(exc)
            self.status_bar.showMessage(f"Method not updated: invalid parameters ({reason}); "
                                        "Save Method would not include this change")
            return
        updated.rt_table = self.current_method.rt_table
        updated.rf_table = self.current_method.rf_table
        updated.rt_matching = self.current_method.rt_matching
        updated.quant_strategy = self.current_method.quant_strategy
        updated.rf_unit = self.current_method.rf_unit
        updated.rf_normalize = self.current_method.rf_normalize
        # Preserve provenance/metadata that from_gui_params would otherwise reset
        updated.created_at = self.current_method.created_at
        updated.version = self.current_method.version
        updated.signal_factor = self.current_method.signal_factor
        updated.area_factor = self.current_method.area_factor
        updated.detector = self.current_method.detector
        self.current_method = updated
        self._mark_dirty(True)

    def _on_rt_writeback(self, *args):
        """Pull the RT table + matching params back into current_method when the
        user edits the RT grid or matching settings. Guarded during loads."""
        if self._loading_method:
            return
        was_guided = self.current_method.rt_matching.guided_detection
        self.current_method.rt_table = self.rt_table_frame.get_rt_entries()
        self.current_method.rt_matching = self.rt_table_frame.get_matching_params()
        self.current_method.rt_matching.guided_detection = was_guided
        self._mark_dirty(True)
        if (was_guided and self.current_x is not None and self.current_y is not None
                and not self._gcxgc_mode):
            self._request_processing()

    def _on_rt_guided_detection_changed(self, enabled):
        if self._loading_method:
            return
        self.current_method.rt_matching.guided_detection = enabled
        self._mark_dirty(True)
        if (self.current_x is not None and self.current_y is not None
                and not self._gcxgc_mode):
            self._request_processing()

    def _on_rf_writeback(self, *args):
        """Pull the RF table back into current_method on any RF-grid edit.
        Guarded during programmatic loads."""
        if self._loading_method:
            return
        self.current_method.rf_table = self.rf_table_frame.get_rf_entries()
        self.current_method.rf_unit = self.rf_table_frame.get_rf_unit()
        self._mark_dirty(True)

    def _on_quant_writeback(self, *args):
        """Pull the selected quant strategy back into current_method and reflect
        it on the RF frame's active badge. Guarded during loads."""
        if self._loading_method:
            return
        strat = self.quantitation_frame.current_strategy()
        self.current_method.quant_strategy = strat
        if self.rf_table_frame is not None:
            self.rf_table_frame.set_active(strat == "rf_table")
        self._mark_dirty(True)

    def apply_stylesheet(self, theme):
        """Apply the QSS stylesheet with the selected theme."""
        qss_path = os.path.join(os.path.dirname(__file__), "style.qss")
        if os.path.exists(qss_path):
            with open(qss_path, "r", encoding="utf-8") as f:
                qss = f.read()
            icons_dir = os.path.join(os.path.dirname(__file__), "icons").replace("\\", "/")
            qss = qss.replace("@ICONS@", icons_dir)
            
            # Set the theme property on the main window first
            self.setProperty("theme", theme)
            
            # Apply stylesheet to application
            self.setStyleSheet(qss)
            
            # Process special widgets first (QTreeView, etc.)
            self._apply_theme_to_special_widgets(theme)
            
            # Now update all regular widgets
            self._apply_theme_to_regular_widgets(theme)
            
            # Apply matplotlib theme and update any existing plots
            self.set_matplotlib_theme(theme)
            
            # Update the main window
            self.style().unpolish(self)
            self.style().polish(self)
            self.update()
        else:
            self.setStyleSheet("")

    def _apply_theme_to_special_widgets(self, theme):
        """Apply theme to special widget types that need custom handling."""
        from PySide6.QtWidgets import QTreeView, QTreeWidget, QHeaderView, QAbstractItemView, QTableView

        # Process tree views and similar widgets separately with special handling
        special_widgets = []
        for widget_type in (QTreeView, QTreeWidget, QHeaderView, QAbstractItemView, QTableView):
            special_widgets.extend(self.findChildren(widget_type))

        for widget in special_widgets:
            try:
                # Set theme property explicitly
                widget.setProperty("theme", theme)

                # Force style refresh - this is critical for these widget types
                widget.style().unpolish(widget)
                widget.style().polish(widget)

                # Use repaint instead of update to avoid argument errors
                widget.repaint()
                # For views, also update the viewport
                if hasattr(widget, "viewport"):
                    widget.viewport().update()
            except Exception as e:
                print(f"Error updating special widget {widget.__class__.__name__}: {e}")

    def _apply_theme_to_regular_widgets(self, theme):
        """Apply theme to all other regular widgets."""
        from PySide6.QtWidgets import QWidget, QTreeView, QTreeWidget, QHeaderView, QAbstractItemView, QTableView
        
        # Skip special widget types which were handled separately
        special_types = (QTreeView, QTreeWidget, QHeaderView, QAbstractItemView, QTableView)
        
        # Get all widgets
        all_widgets = self.findChildren(QWidget)
        
        for widget in all_widgets:
            # Skip special widgets that were already processed
            if any(isinstance(widget, special_type) for special_type in special_types):
                continue
                
            try:
                # Set theme property
                widget.setProperty("theme", theme)
                
                # Force style refresh
                widget.style().unpolish(widget)
                widget.style().polish(widget)
                widget.update()
            except Exception as e:
                print(f"Error updating widget {widget.__class__.__name__}: {e}")

    def _apply_theme_to_regular_widgets(self, theme):
        """Apply theme to all other regular widgets."""
        from PySide6.QtWidgets import QWidget, QTreeView, QTreeWidget, QHeaderView, QAbstractItemView, QTableView
        
        # Skip special widget types which were handled separately
        special_types = (QTreeView, QTreeWidget, QHeaderView, QAbstractItemView, QTableView)
        
        # Get all widgets
        all_widgets = self.findChildren(QWidget)
        
        for widget in all_widgets:
            # Skip special widgets that were already processed
            if any(isinstance(widget, special_type) for special_type in special_types):
                continue
                
            try:
                # Set theme property
                widget.setProperty("theme", theme)
                
                # Force style refresh
                widget.style().unpolish(widget)
                widget.style().polish(widget)
                widget.update()
            except Exception as e:
                print(f"Error updating widget {widget.__class__.__name__}: {e}")

    def set_matplotlib_theme(self, theme):
        """Set matplotlib rcParams based on the current theme."""
        if theme == "dark":
            colors = {
                'background': '#23272e',
                'axes': '#23272e',
                'edge': '#f3f3f3',
                'label': '#f3f3f3',
                'grid': '#555555',
                'ticks': '#f3f3f3',
                'line1': '#4cc2ff',
                'line2': '#ff7f50',
                'line3': '#7fff7f',
                'text': '#f3f3f3'
            }
        else:
            colors = {
                'background': '#f6f7fa',
                'axes': '#f6f7fa', 
                'edge': '#2E2E2E',
                'label': '#2E2E2E',
                'grid': '#888888',
                'ticks': '#2E2E2E',
                'line1': '#2B6A99',
                'line2': '#8B3C41',
                'line3': '#3C6E47',
                'text': '#2E2E2E'
            }
        
        # Store current theme colors for reference in plot creation
        self.matplotlib_theme_colors = colors
        
        # Update matplotlib rcParams - more comprehensive settings
        matplotlib.rcParams.update({
            'axes.facecolor': colors['axes'],
            'figure.facecolor': colors['background'],
            'axes.edgecolor': colors['edge'],
            'axes.labelcolor': colors['label'],
            'xtick.color': colors['ticks'],
            'ytick.color': colors['ticks'],
            'grid.color': colors['grid'],
            'text.color': colors['text'],
            'axes.titlecolor': colors['text'],  # Add this explicitly
            'figure.titlesize': 14,
            'axes.titlesize': 12,
            'axes.labelsize': 10,
            'xtick.labelsize': 9,   # Add explicit tick label sizes
            'ytick.labelsize': 9,
            'legend.fontsize': 9,
            'legend.frameon': True,
            'legend.framealpha': 0.8,
            'legend.loc': 'best',
            'legend.edgecolor': colors['edge'],
            'legend.facecolor': colors['background'],
            'legend.labelcolor': colors['label'],
            'figure.autolayout': True,
            'figure.dpi': 100,
            'savefig.dpi': 600,
            'savefig.transparent': False,
            'axes.spines.top': True,    # Ensure spines are visible
            'axes.spines.right': True,
            'axes.spines.bottom': True,
            'axes.spines.left': True,
        })
        
        # Update existing plots
        self._update_existing_plots(colors)

    def _update_existing_plots(self, colors):
        """Update any existing matplotlib plots with the new theme."""
        # This method now simply calls the apply_theme method on each plot frame.
        if hasattr(self, 'plot_frame') and hasattr(self.plot_frame, 'apply_theme'):
            self.plot_frame.apply_theme()
        
        if hasattr(self, 'ms_frame') and hasattr(self.ms_frame, 'apply_theme'):
            self.ms_frame.apply_theme()
    
    def refresh_matplotlib_theme(self):
        """Force refresh of matplotlib theme on all plot elements."""
        # This method is now simpler and just calls _update_existing_plots
        if hasattr(self, 'matplotlib_theme_colors'):
            self._update_existing_plots(self.matplotlib_theme_colors)
    
    def toggle_theme(self):
        """Toggle between dark and light mode."""
        self.current_theme = "dark" if self.current_theme == "light" else "light"
        self.apply_stylesheet(self.current_theme)
        
        # Special handling for file tree after theme switch
        if hasattr(self, 'file_tree'):
            self._refresh_tree_view(self.file_tree)
        
        # Add explicit matplotlib theme refresh
        self.refresh_matplotlib_theme()
    
        self.status_bar.showMessage(f"Switched to {self.current_theme.capitalize()} Mode")

    def _refresh_tree_view(self, tree_widget):
        """Special refresh for tree views after theme change."""
        if hasattr(tree_widget, 'tree'):
            tree = tree_widget.tree
            tree.setProperty("theme", self.current_theme)
            tree.style().unpolish(tree)
            tree.style().polish(tree)
            tree.viewport().update()
            
            # Sometimes a full reset helps
            current_model = tree.model()
            tree.setModel(None)
            tree.setModel(current_model)

    def generate_sample_data(self):
        """Generate sample chromatogram data for testing."""
        # Skip if real data is already loaded
        if self.real_data_loaded:
            return
            
        # Create sample x and y data
        raw_x = np.linspace(0, 10, 1000)
        raw_y = np.sin(raw_x) * np.exp(-raw_x/5) * 100 + np.random.normal(0, 0.1, size=len(raw_x))
        
        # Add baseline
        baseline = 10 * np.sin(raw_x/3) + 5 * np.exp(-raw_x/10) + 2
        raw_y = raw_y + baseline
        
        # Interpolate to standard length for consistency with real data
        from logic.interpolation import interpolate_arrays
        interp_x, interp_y = interpolate_arrays(raw_x, raw_y, target_length=10000)
        
        # Store both original and interpolated data
        self.original_x = raw_x
        self.original_y = raw_y
        self.current_x = interp_x
        self.current_y = interp_y
        
        # Process and display with current parameters
        self.process_and_display(self.current_x, self.current_y)
        
        # Add sample MS data
        sample_results = [
            ("Compound A", 0.95),
            ("Compound B", 0.82),
            ("Compound C", 0.78)
        ]
        self.ms_frame.update_ms_results(sample_results)
        
        self.status_bar.showMessage("Generated sample data")
        
    def set_mode(self, profile: "SignalProfile") -> None:
        """Switch UI mode based on the active signal profile."""
        ui_mode = profile.ui_mode  # "chromatography" or "spectroscopy"
        
        # 1. Update Plot labels
        self.plot_frame.set_axis_labels(profile.x_label, profile.y_label, invert_x=profile.invert_x)
        
        # 2. Update RT Table column headers
        pos_label = "RT" if ui_mode == "chromatography" else profile.x_label.split(" (")[0]
        self.rt_table_frame.set_column_labels(pos_label)
        
        # 3. Toggle panel visibility
        is_chrom = (ui_mode == "chromatography")
        is_gcxgc = (ui_mode == "gcxgc")
        ms_idx = self.right_tabs.indexOf(self.ms_frame)
        quant_idx = self.right_tabs.indexOf(self.quantitation_frame)
        rt_idx = self.right_tabs.indexOf(self.rt_table_frame)
        rf_idx = self.right_tabs.indexOf(self.rf_table_frame)

        self._ui_mode = ui_mode
        self.right_tabs.setTabVisible(quant_idx, is_chrom)
        self.right_tabs.setTabVisible(rt_idx, is_chrom)
        self.right_tabs.setTabVisible(rf_idx, is_chrom)

        if is_gcxgc:
            self.right_tabs.setCurrentIndex(ms_idx)

        # MS tab and MS buttons: one gate decides (GCxGC rules included)
        self._apply_ms_visibility(self._has_ms_data)

        # Hide GCxGC-irrelevant buttons
        if hasattr(self.ms_frame, 'inspect_btn'):
            self.ms_frame.inspect_btn.setVisible(not is_gcxgc)
        if hasattr(self.ms_frame, 'spectrum_toggle_btn'):
            self.ms_frame.spectrum_toggle_btn.setVisible(not is_gcxgc)
        
        # 4. Sync signal_type while untitled; refresh document-driven title
        if self.current_method_path is None:
            self.current_method.signal_type = profile.name
        self._update_window_title()
        
        # 5. Forward ui_mode to ParametersFrame for widget visibility
        if hasattr(self.parameters_frame, 'set_mode'):
            self.parameters_frame.set_mode(profile.ui_mode)

    def _apply_ms_visibility(self, has_ms_data: bool) -> None:
        """The single gate for MS-only UI: hidden (not just disabled) when the file has no MS data.

        GCxGC always has MS, so it keeps the MS tab and MS Search All, but not Deconvolve MS.
        Enable/disable state (e.g. waiting for integrated peaks) is managed elsewhere.
        """
        self._has_ms_data = has_ms_data
        is_gcxgc = self._ui_mode == "gcxgc"
        ms_ui = (self._ui_mode in ("chromatography", "gcxgc")) and (has_ms_data or is_gcxgc)

        self.right_tabs.setTabVisible(self.right_tabs.indexOf(self.ms_frame), ms_ui)
        self.button_frame.batch_search_button.setVisible(ms_ui)
        self.button_frame.deconvolve_ms_button.setVisible(ms_ui and not is_gcxgc)
        self.parameters_frame.ms_baseline_button.setVisible(has_ms_data)
        # created lazily after the first MS baseline correction, which needs MS data.
        # Never show an unparented checkbox: setVisible(True) would open it as its own window.
        corrected_check = getattr(self.parameters_frame, 'use_corrected_ms_data_check', None)
        if corrected_check is not None:
            try:
                parented = corrected_check.parent() is not None
            except RuntimeError:      # its C++ object is already deleted
                parented = False
            if parented:
                corrected_check.setVisible(has_ms_data)
            else:
                print("WARNING: MS gate skipped the corrected-MS checkbox: it is deleted or unparented")

    @Slot(str)
    def on_directory_opened(self, dir_path):
        """Check for bare .D folders when a directory is opened and offer migration."""
        if getattr(self, '_suppressing_migration', False):
            return

        import glob as glob_mod
        d_paths = sorted(glob_mod.glob(os.path.join(dir_path, "*.D")))
        if not d_paths:
            return

        # Filter to only .D folders that don't already have a .C counterpart
        bare_d = [
            p for p in d_paths
            if os.path.isdir(p) and not os.path.isdir(
                os.path.join(os.path.dirname(p),
                             os.path.splitext(os.path.basename(p))[0] + ".C")
            )
        ]
        if not bare_d:
            return

        from ui.dialogs.c_folder_migration_dialog import CFolderMigrationDialog
        dialog = CFolderMigrationDialog(bare_d, parent=self)
        if dialog.exec():
            # Refresh tree without re-triggering migration
            self._suppressing_migration = True
            self.file_tree.set_root_path(dir_path)
            self._suppressing_migration = False

    @Slot(str)
    def on_file_selected(self, folder_path, batch_mode=False, detector=None):
        """Handle .C or .D folder selection from the tree view.

        Args:
            folder_path: Path to the .C or .D folder to load
            batch_mode: If True, suppress error dialogs (for batch processing)
            detector: Specific detector channel to use (for Agilent data)
        """
        from logic.c_folder import CFolder
        data = None
        try:
            # Clear stored peak data to prevent ghost peaks
            self.plot_frame.clear_peak_data()
            
            # Clear any stored peak data in the app
            self._clear_segment_warnings()
            if hasattr(self, 'integrated_peaks'):
                delattr(self, 'integrated_peaks')
            if hasattr(self, 'integration_results'):
                delattr(self, 'integration_results')

            # Clear stale quantitation status when a new file is loaded
            # (spec §3e — without this, the panel keeps showing the prior file's
            # RF / counts even though peaks have been cleared).
            if hasattr(self, 'quantitation_frame'):
                self.quantitation_frame.clear_status()
                self.quantitation_frame.set_response_factor(None)
                self.quantitation_frame.set_carbon_balance(None)
            
            # Disable batch search button until new peaks are integrated
            self.button_frame.batch_search_button.setEnabled(False)
            self.button_frame.deconvolve_ms_button.setEnabled(False)
            
            # Reset current data to prevent length mismatches
            self.current_x = None
            self.current_y = None
            self.current_processed = None
            self._invalidate_background_work()
            
            # Normalize path
            folder_path = os.path.normpath(os.path.abspath(folder_path))
            # Interactive loads open on the channel the user chose, when this file has it
            preferred = (self._preferred_detector
                         if detector is None and not batch_mode else None)
            
            # Branch on folder type: .C (new format) vs .D (legacy Agilent)
            if folder_path.endswith('.C'):
                self.current_cf = CFolder.open(folder_path)
                self.current_profile = self.current_cf.profile
                if preferred and preferred in self.current_cf.get_available_detectors():
                    detector = preferred
                from logic.gcxgc_run import MissingModulationPeriod
                try:
                    data = self.current_cf.load_signal(signal_factor=self.signal_factor, detector=detector)
                except MissingModulationPeriod:
                    if batch_mode:
                        raise
                    data = self._load_gcxgc_with_prompted_period(folder_path)
                    if data is None:
                        self._drop_gcxgc_run()       # the previous run must not stand in for this one
                        self.status_bar.showMessage("Load cancelled: no modulation period entered")
                        return
                # Sync the auto-detected detector back to data_handler so exports see the real name
                detected = data.get('metadata', {}).get('detector', '')
                if detected and detected != 'Unknown':
                    self.data_handler.current_detector = detected
            elif folder_path.endswith('.D'):
                # Legacy .D path — load directly via DataHandler
                from logic.signal_profiles import SignalProfileRegistry
                self.current_cf = None
                if preferred and preferred in _d_folder_channels(folder_path):
                    detector = preferred
                result = self.data_handler.load_data_directory(folder_path, detector=detector)
                chrom = result['chromatogram']
                tic = result.get('tic', {})
                has_ms = self.data_handler.has_ms_data
                # Detect gc vs gcms based on MS data presence
                profile_name = 'gcms' if has_ms else 'gc'
                self.current_profile = SignalProfileRegistry.get(profile_name)
                data = {
                    'x': chrom['x'],
                    'y': chrom['y'],
                    'metadata': {
                        'has_ms_data': has_ms,
                        'tic_x': tic.get('x') if has_ms else None,
                        'tic_y': tic.get('y') if has_ms else None,
                        'detector': getattr(self.data_handler, 'current_detector', ''),
                        'sample_id': result.get('metadata', {}).get('filename', ''),
                        'filename': result.get('metadata', {}).get('filename', ''),
                        'd_path': folder_path,
                    }
                }
            else:
                self.status_bar.showMessage(f"Not a valid data directory: {folder_path}")
                return
            
            self.set_mode(self.current_profile)
            
            # Set current directory path (for legacy compatibility)
            self.current_directory_path = folder_path
            available = (self.current_cf.get_available_detectors() if self.current_cf is not None
                         else _d_folder_channels(folder_path))
            self.button_frame.set_detectors(available, self._open_channel())
            
            # Sync data_handler state so downstream code that checks
            # data_handler.current_directory_path / has_ms_data keeps working
            has_ms_data = data.get('metadata', {}).get('has_ms_data', False)
            self.data_handler.current_directory_path = folder_path
            self.data_handler.has_ms_data = has_ms_data
            self._apply_ms_visibility(has_ms_data)
            if not has_ms_data:
                # The previous file's TIC outlives clear_tic(); process_and_display and the
                # automation fast path would read it as this file's MS range.
                self.plot_frame.tic_data = None
            # Load any previously-saved MS time offset from the per-file sidecar.
            # (For .D paths this was already done inside load_data_directory; for
            # .C paths this is the only place it happens. Call is idempotent.)
            if hasattr(self.data_handler, 'apply_offset_from_sidecar'):
                self.data_handler.apply_offset_from_sidecar(folder_path)
            if hasattr(self, 'ms_frame'):
                self.ms_frame.set_data_path(self._get_ms_data_path())
            if hasattr(self.plot_frame, 'set_ms_time_offset'):
                self.plot_frame.set_ms_time_offset(getattr(self.data_handler, 'ms_time_offset', 0.0))
            
            # Build navigation list for prev/next sample buttons.
            # For .D paths this is already done inside load_data_directory().
            # For .C paths we scan the parent for sibling .C and .D folders.
            if folder_path.endswith('.C'):
                parent_dir = os.path.dirname(folder_path)
                siblings = sorted(
                    os.path.join(parent_dir, d) for d in os.listdir(parent_dir)
                    if os.path.isdir(os.path.join(parent_dir, d))
                    and (d.endswith('.C') or d.endswith('.D'))
                )
                self.data_handler.available_directories = siblings
                try:
                    self.data_handler.current_index = siblings.index(folder_path)
                except ValueError:
                    self.data_handler.current_index = -1
            
            # Show loading message
            self.status_bar.showMessage(f"Loading: {folder_path}")
            
            # Detect GCxGC data
            is_gcxgc = data.get('metadata', {}).get('is_gcxgc', False)
            previous_run = self._gcxgc_run
            if not is_gcxgc and previous_run is not None:
                self._drop_gcxgc_run()     # close its files and take its heatmaps off the plot, before the 1D render
            self._gcxgc_mode = is_gcxgc
            
            gcxgc_layout_note = ""
            if is_gcxgc:
                self._gcxgc_metadata = data['metadata']
                self._gcxgc_run = data['metadata']['gcxgc_run']
                if previous_run is not None and previous_run is not self._gcxgc_run:
                    previous_run.close()
                self._clear_gcxgc_results()      # the previous run's peaks, overlay and View Peak Results
                run = self._gcxgc_run
                try:
                    self._apply_gcxgc_layout_from_ui()
                except ValueError as e:      # set_layout leaves the file layout in place
                    gcxgc_layout_note = f" — GCxGC layout from the method ignored: {e}"
                self.parameters_frame.set_gcxgc_run_info(run)
                self._render_gcxgc_frames()
                self.real_data_loaded = True
            else:
                # Process signal data if available
                if 'x' in data and len(data['x']) > 0:
                    # Get raw data
                    raw_x = np.array(data['x'])
                    raw_y = np.array(data['y'])
                    
                    # Interpolate to standard length at load time
                    from logic.interpolation import interpolate_arrays
                    interp_x, interp_y = interpolate_arrays(raw_x, raw_y, target_length=10000)
                    
                    # Store both original and interpolated data
                    self.original_x = raw_x
                    self.original_y = raw_y
                    self.current_x = interp_x
                    self.current_y = interp_y
                    
                    # Set flag that real data is loaded
                    self.real_data_loaded = True
            
            # Check if MS data is available from metadata
            has_ms_data = data.get('metadata', {}).get('has_ms_data', False)

            if not self._gcxgc_mode:
                # Show or hide TIC plot based on MS data availability
                self.plot_frame.set_tic_visible(has_ms_data)

                # Plot TIC only if MS data is available
                metadata = data.get('metadata', {})
                if has_ms_data and metadata.get('tic_x') is not None:
                    self.plot_frame.plot_tic(metadata['tic_x'], metadata['tic_y'], new_file=True)
                else:
                    if hasattr(self.plot_frame, 'clear_tic'):
                        self.plot_frame.clear_tic()
            
            # Update status bar with success message
            sample_name = os.path.basename(folder_path)
            ms_status = "with" if has_ms_data else "without"
            offset_min = getattr(self.data_handler, 'ms_time_offset', 0.0)
            if offset_min != 0.0:
                self.status_bar.showMessage(
                    f"Loaded: {sample_name} - {ms_status} MS data; MS offset active: {offset_min:+.4f} min"
                )
            else:
                self.status_bar.showMessage(f"Loaded: {sample_name} - {ms_status} MS data")
            if gcxgc_layout_note:
                self.status_bar.showMessage(self.status_bar.currentMessage() + gcxgc_layout_note)
            
            # Enable export button
            self.button_frame.enable_export(True)

            # Final display update (skip for GCxGC mode)
            if not self._gcxgc_mode and not batch_mode:
                self._request_processing(new_file=True)
        except Exception as e:
            # Handle any errors during loading
            new_run = data.get('metadata', {}).get('gcxgc_run') if isinstance(data, dict) else None
            self._clear_1d_sample_state()      # no valid sample is loaded; Integrate must not reuse the last one
            if self._gcxgc_mode or self._gcxgc_run is not None or new_run is not None:
                # current_cf may already name the new folder: never let the previous GCxGC run's
                # peaks be exported or re-integrated in its place. A run read before the failure
                # is closed too.
                try:
                    self._drop_gcxgc_run()
                    if new_run is not None:
                        new_run.close()
                except Exception as drop_error:
                    print(f"Error dropping the previous GCxGC run: {drop_error}")
            # Debug: print type and details of the exception
            print(f"DEBUG: Exception type: {type(e)}")
            print(f"DEBUG: Exception repr: {repr(e)}")
            print(f"DEBUG: Exception str: {str(e)}")
            
            # Check if this is actually an exception or something else
            if not isinstance(e, BaseException):
                print(f"WARNING: Caught object that is not an exception: {type(e)}")
                error_msg = f"Error loading file: Unexpected object caught: {str(e)}"
            else:
                error_msg = f"Error loading file: {str(e)}"
            
            self.status_bar.showMessage(error_msg)
            
            # Only show error dialog if not in batch mode
            if not batch_mode:
                QMessageBox.critical(self, "Error", f"Error loading file:\n{str(e)}")
            else:
                # In batch mode, just log the error without showing dialog
                print(f"Batch processing error: {error_msg}")
    
    @Slot(float)
    def on_point_selected(self, x_value):
        """Handle point selection from the plot."""
        self.status_bar.showMessage(f"Selected point at x={x_value}")
        # Update the RT entry in the MS frame
        self.ms_frame.rt_entry.setText(str(x_value))
    
    def _on_gcxgc_peak_selected(self, peak) -> None:
        """Handle peak click on GCxGC heatmap — display MS spectrum."""
        if self._gcxgc_proc is None:
            return
        spectrum = self._gcxgc_proc.extract_spectrum(peak)
        if spectrum:
            import numpy as np
            mz_arr = np.array([m for m, _ in spectrum])
            int_arr = np.array([i for _, i in spectrum])
            self.ms_frame.plot_mass_spectrum(
                mz_arr, int_arr,
                title=f"rt1={peak.rt1:.3f} min, rt2={peak.rt2:.3f} s"
            )
            # Switch to MS tab
            ms_idx = self.right_tabs.indexOf(self.ms_frame)
            self.right_tabs.setCurrentIndex(ms_idx)
        # MS Search All's hits for this peak (an empty list clears the previous peak's table)
        self.ms_frame.update_ms_results([(name, score) for name, score, _cas in peak.top_hits])
        message = f"Peak {peak.peak_number}: rt1={peak.rt1:.3f} min, rt2={peak.rt2:.3f} s, vol={peak.volume:.0f}"
        if peak.compound_name:
            score = f" ({peak.match_score:.3f})" if peak.match_score is not None else ""
            message += f" — {peak.compound_name}{score}"
        self.status_bar.showMessage(message)
        
    @Slot(float, float, float)
    def on_view_spectrum(self, rt, subtract_rt, mz_shift):
        """Handle view spectrum request."""
        self.status_bar.showMessage(f"Viewing spectrum at RT={rt}")
        
        # Generate example mass spectrum for demo purposes
        mz = np.arange(10, 150, 1)
        intensity = np.zeros_like(mz)
        
        # Create some random peaks for demonstration
        for i in range(10):
            peak_pos = np.random.randint(20, 140)
            intensity[peak_pos-10:peak_pos+10] = np.random.random() * np.exp(-(mz[peak_pos-10:peak_pos+10]-peak_pos)**2/10)
        
        # Plot the spectrum
        self.ms_frame.plot_mass_spectrum(mz, intensity, f"Sample Spectrum at RT: {rt}")
    
    @Slot(float)
    def on_ms_spectrum_requested(self, retention_time):
        """Handle request to view MS spectrum at specified retention time."""
        # First check if MS data is available
        if not hasattr(self.data_handler, 'has_ms_data') or not self.data_handler.has_ms_data:
            self.status_bar.showMessage("No MS data available for this file")
            return
        
        self.status_bar.showMessage(f"Viewing MS spectrum at RT={retention_time:.3f}")
        
        # Check if we have MS data available
        if hasattr(self, 'data_handler'):
            try:
                spectrum = self.data_handler.extract_spectrum_at_rt(retention_time)
                if spectrum and 'mz' in spectrum and 'intensities' in spectrum:
                    self.ms_frame.plot_mass_spectrum(
                        spectrum['mz'], 
                        spectrum['intensities'],
                        f"RT: {retention_time:.3f} min"
                    )
                else:
                    self.status_bar.showMessage(f"Could not extract spectrum at RT={retention_time:.3f}")
            except Exception as e:
                self.status_bar.showMessage(f"Error extracting spectrum: {str(e)}")
        else:
            # No real data available, display simulated spectrum
            self.ms_frame.set_extract_spectrum_function(None)  # Ensure no function is set
            self.ms_frame.view_spectrum_at_rt(retention_time)
    
    def on_peak_spectrum_requested(self, peak_index):
        """Handle request to extract MS spectrum for a specific peak."""
        self._last_ms_peak_index = peak_index
        # Check if MS data exists for this sample
        if not hasattr(self.data_handler, 'has_ms_data') or not self.data_handler.has_ms_data:
            self.status_bar.showMessage("No MS data available for this file")
            return
        # Check if we have integrated peaks
        if not hasattr(self, 'integrated_peaks') or peak_index >= len(self.integrated_peaks):
            self.status_bar.showMessage("No peak data available at that position")
            return
        
        # Get the peak
        peak = self.integrated_peaks[peak_index]
        
        # Show info in status bar
        self.status_bar.showMessage(f"Extracting mass spectrum for peak {peak.peak_number} at RT={peak.retention_time:.3f}")
        
        # Route through display_peak_spectrum() — handles toggle, deconvolved vs raw,
        # and calls set_current_spectrum() internally.
        ms_path = self._get_ms_data_path()
        self.ms_frame.display_peak_spectrum(peak, data_directory=ms_path)

        # Update RT entry (display_peak_spectrum does not have access to rt_entry)
        self.ms_frame.rt_entry.setText(f"{peak.retention_time:.3f}")

        # Update status bar — note if deconvolved spectrum is available
        has_deconv = getattr(peak, 'deconvolved_spectrum', None) is not None
        deconv_note = " (deconvolved spectrum available — use Search All to apply)" if has_deconv else ""
        self.status_bar.showMessage(
            f"Extracted mass spectrum for peak {peak.peak_number} at RT={peak.retention_time:.3f}{deconv_note}"
        )
    
    @Slot(int)
    def on_ms_search_requested(self, peak_index):
        """Handle request to search library for specific peak."""
        # First, make sure the peak spectrum is displayed
        self.on_peak_spectrum_requested(peak_index)
        
        # Then trigger the search
        self.ms_frame._search_current_spectrum()
    
    @Slot()
    def on_ms_search_completed(self):
        """Handle MS search completion."""
        self.status_bar.showMessage("MS library search complete")
        
        # Also set the ms_toolkit reference in the quantitation frame
        if hasattr(self, 'quantitation_frame') and hasattr(self.ms_frame, 'ms_toolkit'):
            self.quantitation_frame.ms_toolkit = self.ms_frame.ms_toolkit
            print("MS toolkit reference set in quantitation frame")

        # Push library names to the RT table so it can flag compounds that are
        # not in the loaded library and therefore cannot be quantitated.
        if hasattr(self, 'rt_table_frame') and hasattr(self.ms_frame, 'ms_toolkit'):
            tk = self.ms_frame.ms_toolkit
            if tk and hasattr(tk, 'library') and tk.library:
                self.rt_table_frame.set_library_compounds(list(tk.library.keys()))
    
    def on_edit_assignment_requested(self, peak_index):
        """Handle request to edit peak compound assignment."""
        # Check if we have the required components
        if not hasattr(self, 'integrated_peaks') or peak_index >= len(self.integrated_peaks):
            self.status_bar.showMessage("No peak available at this position")
            return
        
        # Get the peak
        peak = self.integrated_peaks[peak_index]
        
        # Get library compounds if available
        library_compounds = []
        if hasattr(self.ms_frame, 'ms_toolkit') and self.ms_frame.ms_toolkit:
            if hasattr(self.ms_frame.ms_toolkit, 'library') and self.ms_frame.ms_toolkit.library:
                library_compounds = list(self.ms_frame.ms_toolkit.library.keys())
        
        # Get the spectrum for the peak if available
        spectrum = None
        if hasattr(self, 'data_handler'):
            try:
                # Get current MS search options
                if hasattr(self.ms_frame, 'search_options'):
                    options = self.ms_frame.search_options
                else:
                    options = {}
                        
                spectrum = self.data_handler.extract_spectrum_for_peak(peak, options)
            except Exception as e:
                print(f"Error extracting peak spectrum for assignment: {e}")
        
        # Get list of processed files in the directory
        all_files = []
        if hasattr(self.data_handler, 'get_processed_files'):
            try:
                all_files = self.data_handler.get_processed_files()
            except Exception as e:
                print(f"Error getting processed files: {e}")
        
        # Import the dialog
        from ui.dialogs.edit_assignment_dialog import EditAssignmentDialog
        
        # Create and show the dialog
        dialog = EditAssignmentDialog(
            self, 
            peak, 
            library_compounds, 
            self.data_handler.current_directory_path if hasattr(self.data_handler, 'current_directory_path') else None,
            spectrum,
            all_files
        )
        
        # Store reference to the dialog for later use
        self.edit_assignment_dialog = dialog
        
        # Connect the cross-file application signal
        dialog.apply_to_files_requested.connect(self.apply_assignment_to_files)
        
        result = dialog.exec()
        
        # If accepted, update the peak assignment
        if result == QDialog.Accepted:
            new_compound = dialog.get_selected_compound()
            if new_compound:
                # Update peak with new assignment
                old_compound = peak.compound_id if hasattr(peak, 'compound_id') else "Unknown"
                
                # Update all relevant fields
                peak.compound_id = new_compound
                if hasattr(peak, 'Compound_ID'):  # Update notebook-style field if present
                    peak.Compound_ID = new_compound
                    
                # Try to get CAS number if available
                casno = None
                if hasattr(self.ms_frame, 'ms_toolkit') and self.ms_frame.ms_toolkit:
                    if hasattr(self.ms_frame.ms_toolkit, 'library') and new_compound in self.ms_frame.ms_toolkit.library:
                        compound = self.ms_frame.ms_toolkit.library[new_compound]
                        if hasattr(compound, 'casno'):
                            from logic.batch_search import format_casno
                            casno = format_casno(compound.casno)
                            
                # Update CAS number if available
                if casno:
                    peak.casno = casno
                
                # Manual assignments don't have a match score
                peak.Qual = None
                
                # Update the plot to show the new assignment
                self.plot_frame.update_annotations()
                
                # Update status bar
                self.status_bar.showMessage(f"Updated assignment from '{old_compound}' to '{new_compound}'")
                
                # Update any results views
                self.update_results_view()
                
                # Update integration results file
                if hasattr(self, 'integration_results'):
                    self._auto_update_json_with_assignment(peak)
                    
                # Add to the override database
                self._add_to_override_database(peak.retention_time, new_compound, spectrum)

    def on_rt_assignment_requested(self, peak_index):
        """Handle request to assign peak from RT table."""
        # Check if we have the required components
        if not hasattr(self, 'integrated_peaks') or peak_index >= len(self.integrated_peaks):
            self.status_bar.showMessage("No peak available at this position")
            return
        
        # Check if RT table is available and enabled.
        # Use the frame's runtime on/off toggle (checkbox + data present) — the
        # same robust check the batch path uses (_apply_rt_matching_to_peaks) —
        # rather than the fragile rt_settings dict, which is only populated when
        # the rt_table_changed signal last fired and may be stale on restart.
        if not self.rt_table_frame.is_enabled():
            self.status_bar.showMessage("RT Table is not enabled. Please load an RT table first.")
            return
        
        # Get the peak
        peak = self.integrated_peaks[peak_index]
        
        # Look up compound from RT table
        import logic.rt_matching as rt_matching
        rt_compound = rt_matching.lookup_compound_by_rt(
            peak.retention_time,
            self.current_method.rt_table_as_dataframe(),
            self.current_method.rt_matching,
        )
        
        if not rt_compound:
            self.status_bar.showMessage(f"No compound found in RT table for retention time {peak.retention_time:.3f} min")
            return
        
        # Show confirmation dialog
        from PySide6.QtWidgets import QMessageBox
        msg = QMessageBox(self)
        msg.setWindowTitle("RT Table Assignment")
        msg.setText(f"Assign peak at {peak.retention_time:.3f} min to:")
        mode_names = {0: "Simple Window", 1: "Closest Apex", 2: "Weighted Distance"}
        mode_label = mode_names.get(self.current_method.rt_matching.matching_mode, "RT")
        msg.setInformativeText(f"Compound: {rt_compound}\n(from RT table using {mode_label} matching)")
        msg.setStandardButtons(QMessageBox.Ok | QMessageBox.Cancel)
        msg.setDefaultButton(QMessageBox.Ok)
        
        if msg.exec() == QMessageBox.Ok:
            # Store old assignment for status message
            old_compound = getattr(peak, 'compound_id', 'Unknown')

            # Apply RT assignment
            peak.compound_id = rt_compound
            if hasattr(peak, 'Compound_ID'):
                peak.Compound_ID = rt_compound

            # Mark as RT assignment
            peak.rt_assignment = True
            peak.rt_assignment_source = "RT (manual)"

            # Clear MS search fields since this is an RT assignment
            peak.Qual = None
            if hasattr(peak, 'casno'):
                peak.casno = None
            if hasattr(peak, 'CAS_Number'):
                peak.CAS_Number = None

            # Update the plot to show the new assignment
            self.plot_frame.update_annotations()

            # Update status bar
            self.status_bar.showMessage(f"RT assignment: Peak {peak.peak_number} assigned to '{rt_compound}'")

            # Update any results views
            self.update_results_view()

            # Update integration results file
            if hasattr(self, 'integration_results'):
                self._auto_update_json_with_assignment(peak)

    def on_add_to_rt_table_requested(self, peak_index):
        """Handle request to add peak to RT table."""
        # Check if we have the required components
        if not hasattr(self, 'integrated_peaks') or peak_index >= len(self.integrated_peaks):
            self.status_bar.showMessage("No peak available at this position")
            return
        
        # Get the peak
        peak = self.integrated_peaks[peak_index]
        
        # Create peak data dictionary for the RT table
        peak_data = {
            'retention_time': peak.retention_time,
            'start_time': getattr(peak, 'start_time', peak.retention_time - 0.05),
            'end_time': getattr(peak, 'end_time', peak.retention_time + 0.05),
            'peak_number': peak.peak_number
        }
        
        # Call the RT table frame's add_peak_to_rt_table method
        success = self.rt_table_frame.add_peak_to_rt_table(peak_data)
        
        if success:
            self.status_bar.showMessage(f"Peak {peak.peak_number} successfully added to RT table")
        else:
            self.status_bar.showMessage(f"Failed to add Peak {peak.peak_number} to RT table")

    @Slot(str, float, float, object)
    def apply_assignment_to_files(self, compound_name, retention_time, tolerance, spectrum):
        """Apply a compound assignment to peaks in other files based on RT and spectral similarity."""
        if not hasattr(self.data_handler, 'get_processed_files'):
            self.status_bar.showMessage("Cannot apply to other files - data handler not available")
            return
        
        # Get list of processed files
        try:
            files = self.data_handler.get_processed_files()
        except Exception as e:
            self.status_bar.showMessage(f"Error getting file list: {str(e)}")
            return
        
        # Exclude current file
        current_dir = self.data_handler.current_directory_path
        files = [f for f in files if f != current_dir]
        
        # If no other files, show message and return
        if not files:
            self.status_bar.showMessage("No other processed files available")
            QMessageBox.information(self, "No Other Files", "No other processed files were found in the directory.")
            return
        
        # Import similarity function
        try:
            from ms_toolkit.similarity import dot_product_similarity
        except ImportError:
            # Fallback implementation if ms_toolkit not available
            def dot_product_similarity(spectrum1, spectrum2, max_mz=1000, unmatched_method="keep_all"):
                """Simple cosine similarity implementation."""
                # Convert spectra to vectors
                max_mz = int(max(max(m for m, i in spectrum1), max(m for m, i in spectrum2))) + 1
                vec1 = np.zeros(max_mz)
                vec2 = np.zeros(max_mz)
                
                for m, i in spectrum1:
                    if m < max_mz:
                        vec1[int(m)] = i
                
                for m, i in spectrum2:
                    if m < max_mz:
                        vec2[int(m)] = i
                
                # Calculate cosine similarity
                dot_product = np.dot(vec1, vec2)
                norm1 = np.linalg.norm(vec1)
                norm2 = np.linalg.norm(vec2)
                
                if norm1 == 0 or norm2 == 0:
                    return 0
                
                return dot_product / (norm1 * norm2)
        
        # Create a progress dialog
        progress = QProgressDialog("Applying assignment to other files...", "Cancel", 0, len(files), self)
        progress.setWindowTitle("Cross-File Assignment")
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(0)
        progress.setValue(0)
        
        # Process each file
        matches_found = 0
        files_processed = 0
        
        for i, file_path in enumerate(files):
            # Check for cancellation
            if progress.wasCanceled():
                break
            
            # Update progress
            progress.setValue(i)
            progress.setLabelText(f"Processing file {i+1}/{len(files)}: {os.path.basename(file_path)}")
            QApplication.processEvents()
            
            try:
                # Load integration results from the file
                integration_json_path = os.path.join(file_path, "integration_results.json")
                if not os.path.exists(integration_json_path):
                    continue
                
                # Load the integration results
                with open(integration_json_path, 'r') as f:
                    import json
                    integration_data = json.load(f)
                
                peaks = integration_data.get('peaks', [])
                if not peaks:
                    continue
                
                # Convert to Peak objects if necessary
                from logic.integration import Peak
                peak_objects = []
                for p in peaks:
                    # Create peak object from dict
                    peak = Peak(
                        p.get('compound_id', "Unknown"),
                        p.get('peak_number', 0),
                        p.get('retention_time', 0),
                        p.get('integrator', 'py'),
                        p.get('width', 0),
                        p.get('area', 0),
                        p.get('start_time', 0),
                        p.get('end_time', 0)
                    )
                    peak_objects.append(peak)
                
                # Find peaks within RT tolerance
                matching_peaks = []
                for peak in peak_objects:
                    if abs(peak.retention_time - retention_time) <= tolerance:
                        matching_peaks.append(peak)
                
                if not matching_peaks:
                    continue
                
                # Extract spectra for potential matches and check similarity
                confirmed_matches = []
                for peak in matching_peaks:
                    try:
                        # Extract spectrum
                        spectrum = self.data_handler.extract_spectrum_for_peak(
                            peak,
                            {'extraction_method': 'apex', 'debug': False}
                        )
                        
                        if not spectrum or 'mz' not in spectrum or 'intensities' not in spectrum:
                            continue
                        
                        # Convert to tuples for similarity function
                        spectrum1 = [(m, i) for m, i in zip(spectrum['mz'], spectrum['intensities'])]
                        spectrum2 = [(m, i) for m, i in zip(spectrum['mz'], spectrum['intensities'])]
                        
                        # Calculate similarity
                        similarity = dot_product_similarity(spectrum1, spectrum2)
                        
                        # If above threshold, add to confirmed matches
                        similarity_threshold = 0.7  # Default value
                        if hasattr(self, 'edit_assignment_dialog') and hasattr(self.edit_assignment_dialog, 'get_similarity_threshold'):
                            similarity_threshold = self.edit_assignment_dialog.get_similarity_threshold()
                        
                        if similarity >= similarity_threshold:
                            confirmed_matches.append((peak, similarity))
                    except Exception as e:
                        print(f"Error processing peak in {file_path}: {e}")
                
                # Update confirmed matches
                for peak, similarity in confirmed_matches:
                    # Update peak with new assignment
                    old_compound = peak.compound_id if hasattr(peak, 'compound_id') else "Unknown"
                    
                    # Update relevant fields
                    peak.compound_id = compound_name
                    if hasattr(peak, 'Compound_ID'):
                        peak.Compound_ID = compound_name
                        
                    # Try to get CAS number if available
                    casno = None
                    if hasattr(self.ms_frame, 'ms_toolkit') and self.ms_frame.ms_toolkit:
                        if hasattr(self.ms_frame.ms_toolkit, 'library') and compound_name in self.ms_frame.ms_toolkit.library:
                            compound = self.ms_frame.ms_toolkit.library[compound_name]
                            if hasattr(compound, 'casno'):
                                from logic.batch_search import format_casno
                                casno = format_casno(compound.casno)
                                
                    # Update CAS number if available
                    if casno:
                        peak.casno = casno
                    
                    # Manual assignments don't have a match score
                    peak.Qual = None
                    
                    matches_found += 1
                
                # If matches found, save the updated integration results
                if confirmed_matches:
                    # Update the original peaks data with changes
                    for i, p in enumerate(peaks):
                        for peak, _ in confirmed_matches:
                            if p.get('peak_number') == peak.peak_number:
                                p['compound_id'] = peak.compound_id
                                if hasattr(peak, 'Compound_ID'):
                                    p['Compound ID'] = peak.compound_id
                                if hasattr(peak, 'casno') and peak.casno:
                                    p['casno'] = peak.casno
                    
                    # Save back to file
                    with open(integration_json_path, 'w') as f:
                        json.dump(integration_data, f, indent=2)
                
                files_processed += 1
                    
            except Exception as e:
                print(f"Error processing file {file_path}: {e}")
        
        # Close progress dialog
        progress.setValue(len(files))
        
        # Show summary
        message = f"Assignment applied to {matches_found} peaks in {files_processed} files."
        self.status_bar.showMessage(message)
        QMessageBox.information(self, "Cross-File Assignment Complete", message)

    def _add_to_override_database(self, retention_time, compound_name, spectrum=None):
        """Add a manual assignment to the override database for future automatic applications."""
        # Create the overrides directory if it doesn't exist
        import os
        import time
        import json
        
        from util.app_paths import writable_dir
        overrides_dir = writable_dir("overrides")
        
        # Create or load the overrides database
        overrides_file = os.path.join(overrides_dir, 'manual_assignments.json')
        overrides = {}
        
        if os.path.exists(overrides_file):
            try:
                with open(overrides_file, 'r') as f:
                    overrides = json.load(f)
            except Exception as e:
                print(f"Error loading override database: {e}")
        
        # Format RT as string for use as key
        rt_key = f"{retention_time:.3f}"
        
        # Add or update the entry
        overrides[rt_key] = {
            'compound_name': compound_name,
            'retention_time': retention_time,
            'timestamp': time.time()  # When the override was created
        }
        
        # Add spectrum data if available
        if spectrum and 'mz' in spectrum and 'intensities' in spectrum:
            # Store only top N peaks to keep file size reasonable
            N = 20
            pairs = list(zip(spectrum['mz'], spectrum['intensities']))
            pairs.sort(key=lambda x: x[1], reverse=True)  # Sort by intensity
            
            top_mz = [float(m) for m, _ in pairs[:N]]
            top_intensities = [float(i) for _, i in pairs[:N]]
            
            overrides[rt_key]['spectrum'] = {
                'mz': top_mz,
                'intensities': top_intensities
            }
        
        # Save the updated database
        try:
            with open(overrides_file, 'w') as f:
                json.dump(overrides, f, indent=2)
            print(f"Added manual assignment override for RT={retention_time:.3f}: {compound_name}")
        except Exception as e:
            print(f"Error saving override database: {e}")

    def _auto_update_json_with_assignment(self, peak):
        """Update JSON file when a peak assignment is manually changed."""
        try:
            from logic.json_exporter import update_json_with_ms_search_results
            
            # Get current data directory
            if not hasattr(self, 'data_handler') or not hasattr(self.data_handler, 'current_directory_path'):
                return
                
            d_path = self.data_handler.current_directory_path
            if not d_path:
                return
                
            # Get detector name
            detector = self.data_handler.current_detector if hasattr(self.data_handler, 'current_detector') else 'Unknown'
            
            # Use export manager for assignment updates
            export_result = self.export_manager.export_after_assignment(
                self.integrated_peaks, 
                d_path, 
                detector
            )
            
            # Show appropriate status message
            success_messages = [msg for msg in export_result['messages'] if 'successfully' in msg or 'exported' in msg]
            if success_messages:
                self.status_bar.showMessage("Assignment updated. " + "; ".join(success_messages))
            elif export_result['json']:
                self.status_bar.showMessage("JSON file updated with assignment change")
            else:
                # Fallback to old method
                self._save_integration_json(self.integration_results)
                
        except Exception as e:
            print(f"Error updating JSON with assignment: {e}")
            # Fallback to old method
            try:
                self._save_integration_json(self.integration_results)
            except:
                pass

    # Button handlers - now with navigation functionality
    def on_export(self):
        """Handle export button click."""
        if self._gcxgc_mode:
            self._export_gcxgc(interactive=True)
            return
        self.status_bar.showMessage("Export clicked")
        
    def on_previous_sample(self):
        """Handle back button click to navigate to previous sample."""
        if not hasattr(self, 'data_handler'):
            self.status_bar.showMessage("Navigation not available")
            return
            
        prev_path = self.data_handler.navigate_to_previous()
        
        if prev_path:
            self.status_bar.showMessage(f"Navigating to previous sample: {os.path.basename(prev_path)}")
            self.on_file_selected(prev_path)
        else:
            # Show current position information
            if self.data_handler.current_index == 0:
                self.status_bar.showMessage("Already at first sample")
            else:
                self.status_bar.showMessage("No previous sample available")
        
    def on_next_sample(self):
        """Handle next button click to navigate to next sample."""
        if not hasattr(self, 'data_handler'):
            self.status_bar.showMessage("Navigation not available")
            return
            
        next_path = self.data_handler.navigate_to_next()
        
        if next_path:
            self.status_bar.showMessage(f"Navigating to next sample: {os.path.basename(next_path)}")
            self.on_file_selected(next_path)
        else:
            # Show current position information
            if self.data_handler.current_index == len(self.data_handler.available_directories) - 1:
                self.status_bar.showMessage("Already at last sample")
            else:
                self.status_bar.showMessage("No next sample available")
        
    def _on_gcxgc_display_changed(self) -> None:
        """Redraw the heatmaps for a display-only change (TIC source); never re-run processing."""
        if not (self._gcxgc_mode and self._gcxgc_run is not None):
            return
        proc = self._gcxgc_proc
        fid_data = proc.corrected if proc is not None and proc.frame.signal == 'fid' else None
        self._render_gcxgc_frames(fid_data=fid_data)
        if self._gcxgc_peaks:
            self.plot_frame.overlay_gcxgc_peaks(self._gcxgc_peaks)

    def _load_gcxgc_with_prompted_period(self, folder_path):
        """Ask for a modulation period the run's files do not record, then load with it."""
        from PySide6.QtWidgets import QInputDialog
        from logic.loaders.sepsolve_loader import SepSolveLoader
        value, ok = QInputDialog.getDouble(
            self, "Modulation period",
            "This run's files do not record a modulation period.\nEnter it in seconds:",
            4.0, 0.1, 60.0, 3)
        if not ok:
            return None
        return SepSolveLoader().load(folder_path, modulation_period_s=value)

    def _gcxgc_tic_signal(self) -> str:
        run = self._gcxgc_run
        if self.parameters_frame.get_gcxgc_params().get('tic_source') == 'dbc' and run.dbc_tic is not None:
            return 'dbc_tic'
        return 'tic' if run.tic is not None else 'dbc_tic'

    def _apply_gcxgc_layout_from_ui(self) -> None:
        run = self._gcxgc_run
        params = self.parameters_frame.get_gcxgc_params()
        pm = params['pm']
        if pm is None and run.file_layout['modulation_period_s'][0] is None:
            pm = run.modulation_period_s          # entered at load; the files have none
        run.set_layout(modulation_period_s=pm, phase_shift_s=params['phase_shift'])

    def _gcxgc_signal_for_display(self) -> str:
        """The signal the shown peaks were detected on, else the one Integrate would use now."""
        if self._gcxgc_proc is not None and self._gcxgc_peaks:
            return self._gcxgc_proc.frame.signal
        signal = self.parameters_frame.get_gcxgc_params().get('detection_signal', 'fid')
        return signal if signal in self._gcxgc_run.available_signals else 'fid'

    def _render_gcxgc_frames(self, fid_data=None, signal=None) -> None:
        from dataclasses import replace
        run = self._gcxgc_run
        signal = signal or self._gcxgc_signal_for_display()
        show_fid = signal == 'fid' or self.parameters_frame.gcxgc_show_fid.isChecked()
        fid = run.frame('fid')
        if fid_data is not None and fid_data.shape == fid.data.shape:
            fid = replace(fid, data=fid_data)
        self.plot_frame.render_gcxgc(fid, run.frame(self._gcxgc_tic_signal()), show_fid=show_fid)

    def _run_gcxgc_processing(self) -> None:
        """Apply the layout, optional 2D baseline and peak detection on the run's frames."""
        from logic.gcxgc_processor import GCxGCProcessor
        run = self._gcxgc_run
        params = self.parameters_frame.get_gcxgc_params()
        try:
            self._apply_gcxgc_layout_from_ui()
        except ValueError as e:
            self.status_bar.showMessage(f"GCxGC layout error: {e}")
            QMessageBox.warning(self, "GCxGC layout", str(e))
            return
        run.set_offset(params['offset_mode'], params['offset_scans'])
        signal = params.get('detection_signal', 'fid')
        signal_note = ""
        if signal not in run.available_signals:      # the method's choice, but this run lacks it
            label = {"dbc_tic": "DBC TIC", "tic": "TIC"}.get(signal, signal)
            signal_note = f" — {label} not available for this run; detected on FID"
            signal = 'fid'
        self.parameters_frame.set_gcxgc_run_info(run)
        self._render_gcxgc_frames(signal=signal)
        if not params['baseline_enabled'] and not params['peaks_enabled']:
            self._clear_gcxgc_results()       # the layout just changed under the old peaks
            self.status_bar.showMessage("GCxGC: heatmap updated (baseline and peak detection disabled)")
            return
        apex_window = params.get('apex_window', 10)
        try:
            proc = GCxGCProcessor(run.frame(signal), run, use_dbc=params.get('use_dbc', True),
                                  apex_window=apex_window)
            if params['baseline_enabled']:
                self.status_bar.showMessage("GCxGC: applying 2D baseline correction…")
                proc.apply_baseline(lam=params['lam'], diff_order=params['diff_order'])
                if signal == 'fid':
                    self._render_gcxgc_frames(fid_data=proc.corrected, signal=signal)
            peaks = []
            if params['peaks_enabled']:
                self.status_bar.showMessage("GCxGC: detecting peaks…")
                peaks = proc.detect_peaks(
                    min_height=params['min_height'],
                    min_prominence=params['min_prominence'],
                    rt2_grouping_tolerance=params['rt2_grouping_tolerance'],
                    min_sub_peaks=params['min_sub_peaks'],
                    remove_bands=params['remove_bands'] and signal != 'fid',    # the FID sees no air or bleed
                    solvent_end_min=params['solvent_end_min'],
                )
        except Exception as e:
            self._clear_gcxgc_results()       # the layout was applied; the old peaks no longer match it
            self.status_bar.showMessage(f"GCxGC processing error: {e}")
            import traceback; traceback.print_exc()
            return
        self._gcxgc_proc = proc
        self._gcxgc_peaks = peaks
        self._gcxgc_export_settings = dict(params, pm=run.modulation_period_s, phase_shift=run.phase_shift_s,
                                           detection_signal=signal, apex_window=apex_window)
        self._gcxgc_search_info = {"library": None, "search_method": None, "complete": None}   # no search yet
        self.integrated_peaks = peaks
        self.plot_frame._gcxgc_peaks = peaks
        self.plot_frame.overlay_gcxgc_peaks(peaks)
        if peaks:
            self.button_frame.batch_search_button.setEnabled(True)
            self._show_gcxgc_results_button(peaks)
            self.status_bar.showMessage(f"GCxGC: detected {len(peaks)} peaks — click a peak to view spectrum, or use MS Search All")
        else:
            self.status_bar.showMessage("GCxGC: heatmap updated — no peaks detected")
        if peaks and self.export_manager.should_export_json('integration'):
            self._export_gcxgc(interactive=False)
        if signal_note:
            self.status_bar.showMessage(self.status_bar.currentMessage() + signal_note)
        if peaks and signal == 'fid' and not run.offset().ok:
            self.status_bar.showMessage(self.status_bar.currentMessage()
                                        + " — FID→TOF offset fit failed; assuming 0 (set it under 2D Peak Detection)")

    def _clear_gcxgc_results(self) -> None:
        """Forget the processed peaks: the run's layout changed (or processing failed), so they
        no longer describe it. Export then asks for a fresh Integrate."""
        self._gcxgc_proc = None
        self._gcxgc_peaks = []
        self._gcxgc_export_settings = {}
        self._gcxgc_search_info = {"library": None, "search_method": None, "complete": None}
        self.integrated_peaks = []
        self.plot_frame._gcxgc_peaks = []
        self.plot_frame.overlay_gcxgc_peaks([])
        if hasattr(self, 'view_results_button'):
            self.view_results_button.setVisible(False)

    def _clear_1d_sample_state(self) -> None:
        """Forget the 1D sample's processed data and peaks.

        A load that fails or is cancelled leaves no valid current sample (the load has already
        reset current_x/current_y), so Integrate must report that there is no data instead of
        processing the earlier sample and exporting its peaks into whatever folder
        data_handler.current_directory_path still names."""
        self.current_processed = None
        self._invalidate_background_work()
        self._clear_segment_warnings()
        for name in ('integrated_peaks', 'integration_results'):
            if hasattr(self, name):
                delattr(self, name)

    def _drop_gcxgc_run(self) -> None:
        """Forget the loaded GCxGC run: drop its results, close its files, take its heatmaps off
        the plot and leave GCxGC mode.

        Used when a load fails or is cancelled (and when a 1D file replaces the run), so the old
        run cannot be exported or re-integrated as if it were the newly selected one, and the
        1D sample that was loaded before it cannot stand in for the missing sample either."""
        run, self._gcxgc_run = self._gcxgc_run, None
        self._clear_1d_sample_state()
        self._clear_gcxgc_results()
        self._gcxgc_mode = False
        self._gcxgc_metadata = {}
        if run is not None:
            run.close()
        self.plot_frame.clear_gcxgc()

    def _export_gcxgc(self, interactive: bool) -> None:
        """Write the GCxGC CSV/JSON/MSP/MGF results into the run's results/ folder.

        The JSON describes the processing that produced the current peaks (the parameter
        snapshot taken at Integrate, and the library search recorded by MS Search All),
        not whatever the widgets show now."""
        from logic.gcxgc_export import export_gcxgc_results
        if self._gcxgc_run is None or self._gcxgc_proc is None:
            if interactive:
                self.status_bar.showMessage("Run Integrate before exporting GCxGC results")
            return
        if not self._gcxgc_run.c_path:
            self.status_bar.showMessage("GCxGC export failed: this run has no .C folder to write into")
            return
        results_dir = os.path.join(self._gcxgc_run.c_path, "results")     # the run's own folder
        search = self._gcxgc_search_info
        # The S/N gate is pure post-processing of the spectra, so it follows the spin box as it
        # stands now, not the value at Integrate; the JSON records the value actually used.
        min_snr = float(self.parameters_frame.gcxgc_export_snr_spin.value())
        settings = dict(self._gcxgc_export_settings, export_min_snr=min_snr)
        try:
            paths = export_gcxgc_results(
                self._gcxgc_peaks, self._gcxgc_run, results_dir,
                settings=settings,
                get_spectrum=self._gcxgc_proc.extract_spectrum,
                library=search.get('library'), search_method=search.get('search_method'),
                search_complete=search.get('complete'),
                min_snr=min_snr)
        except Exception as e:
            import traceback; traceback.print_exc()
            self.status_bar.showMessage(f"GCxGC export failed: {e}")
            if interactive:
                QMessageBox.critical(self, "GCxGC export failed", str(e))
            return
        self.status_bar.showMessage(
            f"GCxGC results written to {results_dir}: {paths.csv.name}, {paths.json.name}, "
            f"{paths.msp.name}, {paths.mgf.name}, {paths.gnps_quant.name}")

    def _show_gcxgc_results_button(self, peaks: list) -> None:
        """Show/update the 'View Results' button in the status bar for GCxGC peaks."""
        if hasattr(self, 'view_results_button'):
            self.view_results_button.setVisible(True)
            try:
                self.view_results_button.clicked.disconnect()
            except RuntimeError:
                pass
        else:
            self.view_results_button = QPushButton("View Peak Results")
            self.statusBar().addPermanentWidget(self.view_results_button)
        self.view_results_button.clicked.connect(lambda: self._show_gcxgc_results(peaks))

    def _show_gcxgc_results(self, peaks: list) -> None:
        """Show GCxGC peak results in a dialog table."""
        from PySide6.QtWidgets import QDialog, QVBoxLayout, QTableWidget, QTableWidgetItem, QHeaderView, QDialogButtonBox
        from PySide6.QtGui import QBrush, QColor
        from ui.widgets.numeric_item import NumericItem

        dialog = QDialog(self)
        dialog.setWindowTitle("GCxGC Peak Results")
        dialog.resize(900, 500)
        layout = QVBoxLayout(dialog)

        headers = ["Peak #", "RT1 (min)", "RT2 (s)", "Volume", "Modulations", "Compound", "Match Score"]
        table = QTableWidget(len(peaks), len(headers))
        table.setHorizontalHeaderLabels(headers)

        for i, p in enumerate(peaks):
            table.setItem(i, 0, NumericItem(p.peak_number, str(p.peak_number)))
            table.setItem(i, 1, NumericItem(p.rt1, f"{p.rt1:.3f}"))
            table.setItem(i, 2, NumericItem(p.rt2, f"{p.rt2:.3f}"))
            table.setItem(i, 3, NumericItem(p.volume, f"{p.volume:.0f}"))
            table.setItem(i, 4, NumericItem(p.n_sub_peaks, str(p.n_sub_peaks)))
            table.setItem(i, 5, QTableWidgetItem(p.compound_name or ""))
            score = p.match_score if p.match_score is not None else -1.0
            score_item = NumericItem(score, f"{p.match_score:.3f}" if p.match_score is not None else "")
            if p.match_score is not None:
                color = QColor(0, 180, 0) if p.match_score >= 0.8 else (QColor(200, 130, 0) if p.match_score >= 0.5 else QColor(200, 0, 0))
                score_item.setForeground(QBrush(color))
            table.setItem(i, 6, score_item)

        hdr = table.horizontalHeader()
        for col in range(len(headers)):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.Stretch)
        table.setSortingEnabled(True)
        layout.addWidget(table)

        btns = QDialogButtonBox(QDialogButtonBox.Close)
        export_btn = btns.addButton("Export…", QDialogButtonBox.ActionRole)
        export_btn.clicked.connect(lambda: self._export_gcxgc(interactive=True))
        btns.rejected.connect(dialog.reject)
        layout.addWidget(btns)
        dialog.exec()

    def _run_gcxgc_batch_search(self) -> None:
        """Run MS library search on all GCxGC detected peaks."""
        from PySide6.QtWidgets import QProgressDialog
        from PySide6.QtCore import Qt

        if not hasattr(self.ms_frame, 'ms_toolkit') or not self.ms_frame.ms_toolkit:
            self.status_bar.showMessage("MS toolkit not available")
            return
        if not self.ms_frame.library_loaded:
            self.status_bar.showMessage("MS library not loaded")
            return
        if not self._gcxgc_peaks:
            self.status_bar.showMessage("No GCxGC peaks — run peak detection first")
            return
        if self._gcxgc_proc is None:
            self.status_bar.showMessage("No GCxGC processor — run peak detection first")
            return

        toolkit = self.ms_frame.ms_toolkit
        try:
            mz_shift = int(self.ms_frame.mz_shift_entry.text() or 0)
            toolkit.mz_shift = mz_shift
        except (ValueError, AttributeError):
            pass

        # Read search configuration from the MS frame — same source as manual search.
        options = self.ms_frame.search_options if hasattr(self.ms_frame, 'search_options') else {}
        method = options.get('search_method', 'vector')

        top_n = int(options.get('top_n', 5))
        peaks = self._gcxgc_peaks
        # A new search replaces the last one: no peak may keep an ID this search did not give it.
        for peak in peaks:
            peak.compound_name = peak.match_score = peak.casno = None
            peak.top_hits = []
        self._gcxgc_search_info = {"library": None, "search_method": None, "complete": None}
        progress = QProgressDialog("Searching MS library…", "Cancel", 0, len(peaks), self)
        progress.setWindowModality(Qt.WindowModal)
        progress.show()

        searched = cancelled = False
        for i, peak in enumerate(peaks):
            if progress.wasCanceled():
                cancelled = True
                break
            progress.setValue(i)
            progress.setLabelText(f"Peak {i+1}/{len(peaks)}  rt1={peak.rt1:.2f} min")

            spectrum = self._gcxgc_proc.extract_spectrum(peak)
            if not spectrum:
                continue
            searched = True
            try:
                if method == 'w2v':
                    results = toolkit.search_w2v(
                        spectrum,
                        top_n=top_n,
                        intensity_power=options.get('intensity_power', 0.6),
                        top_k_clusters=options.get('top_k_clusters', 10),
                    )
                elif method == 'hybrid':
                    results = toolkit.search_hybrid(
                        spectrum,
                        method=options.get('hybrid_method', 'auto'),
                        top_n=top_n,
                        intensity_power=options.get('intensity_power', 0.6),
                        weighting_scheme=options.get('weighting', DEFAULT_WEIGHTING),
                        composite=(options.get('similarity') == 'composite'),
                        unmatched_method=options.get('unmatched', 'keep_all'),
                        top_k_clusters=options.get('top_k_clusters', 10),
                    )
                else:  # 'vector' (default)
                    results = toolkit.search_vector(
                        spectrum,
                        top_n=top_n,
                        composite=(options.get('similarity') == 'composite'),
                        weighting_scheme=options.get('weighting', DEFAULT_WEIGHTING),
                        unmatched_method=options.get('unmatched', 'keep_all'),
                        top_k_clusters=options.get('top_k_clusters', 10),
                    )
                from logic.batch_search import format_casno
                hits = []
                for name, score in (results or [])[:top_n]:
                    compound = getattr(toolkit, 'library', {}).get(name)
                    cas = getattr(compound, 'casno', None) if compound is not None else None
                    hits.append((name, float(score), format_casno(cas) if cas else None))
                peak.top_hits = hits
                if hits:
                    peak.compound_name, peak.match_score, peak.casno = hits[0]
            except Exception as e:
                print(f"MS search error for peak {peak.peak_number}: {e}")

        progress.setValue(len(peaks))
        if searched or cancelled:
            library = os.path.basename(self.ms_frame.settings.value("ms/library_path", "") or "") or None
            self._gcxgc_search_info = {"library": library, "search_method": method, "complete": not cancelled}
        self.status_bar.showMessage(
            f"GCxGC MS search {'cancelled' if cancelled else 'complete'} ({method}): "
            f"{sum(1 for p in peaks if p.compound_name)} / {len(peaks)} peaks matched"
        )
        self._show_gcxgc_results_button(peaks)
        self.plot_frame.overlay_gcxgc_peaks(peaks)
        if self.export_manager.should_export_json('ms_search'):
            self._export_gcxgc(interactive=False)

    def on_integrate(self):
        """Handle integrate button click."""
        # GCxGC mode: run 2D processing instead of 1D integration
        if self._gcxgc_mode:
            self._run_gcxgc_processing()
            return

        if self._processing_pending:
            # Integrate the result being processed, not the one it is about to replace
            self._integrate_after_processing = True
            self.status_bar.showMessage("Integrating once processing finishes...")
            return
        
        if not hasattr(self, 'current_processed') or self.current_processed is None:
            self.status_bar.showMessage("No data available for integration")
            return
        
        # Check if peak detection is enabled (positive or negative)
        params = self.parameters_frame.get_parameters()
        peaks_enabled = params['peaks']['enabled']
        neg_peaks_enabled = params.get('negative_peaks', {}).get('enabled', False)
        if not peaks_enabled and not neg_peaks_enabled:
            self.status_bar.showMessage("Enable peak detection first to perform integration")
            QMessageBox.warning(self, "Integration Error",
                               "You must enable peak detection (positive or negative) first to perform integration.")
            return
        
        # Inform user that integration is in progress
        self.status_bar.showMessage("Integrating peaks...")
        
        # Get MS data if available
        ms_data = None
        if self._has_ms_data and hasattr(self.data_handler, 'current_data_dir'):
            try:
                # Use data handler method instead of direct access
                ms_data = self.data_handler.get_ms_data()
                print("Retrieved MS data for peak quality assessment")
            except Exception as e:
                print(f"Could not get MS data for peak quality assessment: {str(e)}")
        
        # Get quality check options from MS frame if available
        quality_options = None
        if hasattr(self.ms_frame, 'search_options'):
            quality_options = {
                'quality_checks_enabled': self.ms_frame.search_options.get('quality_checks_enabled', False),
                'skew_check': self.ms_frame.search_options.get('skew_check', False),
                'coherence_check': self.ms_frame.search_options.get('coherence_check', False),
                'skew_threshold': self.ms_frame.search_options.get('skew_threshold', 0.5),
                'coherence_threshold': self.ms_frame.search_options.get('coherence_threshold', 0.7),
                'high_corr_threshold': self.ms_frame.search_options.get('high_corr_threshold', 0.5)
            }
        
        # Integrate off the UI thread; shade and export on it, unless the data changed meanwhile
        inputs = self._integration_inputs(params, ms_data, quality_options)
        self._integration_generation += 1
        generation = self._integration_generation

        def is_current():
            return (generation == self._integration_generation
                    and self.current_processed is inputs['processed'])

        def done(results):
            self._area_rejected_rts = []
            self._commit_integration(self._finalize_integration(results))

        def failed(error):
            self.status_bar.showMessage(f"Integration failed: {error}")

        self._compute_runner.submit(lambda: self._compute_integration(inputs), done, failed,
                                    is_current=is_current)

    def _commit_integration(self, integration_results):
        """Show and export finished integration results (UI thread)."""
        # Peaks below Area Reject are not results: drop their detection markers too
        self.plot_frame.hide_peak_markers(self._area_rejected_rts)
        
        # Check if integration was successful
        if not integration_results:
            if hasattr(self, 'view_results_button'):
                self.view_results_button.setVisible(False)
            self._peak_warnings = []       # no kept peaks for a break to fall inside
            self._push_segment_warnings()
            self.status_bar.showMessage(self._no_peaks_reason(self.parameters_frame.get_parameters()))
            return
        
        # Shade the areas under the curve
        self.plot_frame.shade_integration_areas(integration_results)
        
        # Automatically save integration results using export manager
        success_messages = []
        if hasattr(self, 'data_handler') and hasattr(self.data_handler, 'current_directory_path') and self.data_handler.current_directory_path:
            try:
                # Get integration results in the right format
                peaks = integration_results.get('peaks', [])
                d_path = self.data_handler.current_directory_path
                detector = self.data_handler.current_detector if hasattr(self.data_handler, 'current_detector') else 'Unknown'
                
                # Use export manager for consistent export behavior
                export_result = self.export_manager.export_after_integration(peaks, d_path, detector)
                
                # Show export status
                success_messages = [msg for msg in export_result['messages'] if 'successfully' in msg or 'exported' in msg]
                if success_messages:
                    self.status_bar.showMessage(f"Integration complete: {len(peaks)} peaks. " + "; ".join(success_messages))
                else:
                    self.status_bar.showMessage(f"Integration complete: {len(peaks)} peaks found.")
                    
            except Exception as e:
                print(f"Warning: Export manager failed: {e}")
                # Fallback to old method
                self._save_integration_json(integration_results)
        
        # Create and show the "View Integration Results" button in the status bar area
        if hasattr(self, 'view_results_button'):
            self.view_results_button.setVisible(True)
        else:
            self.view_results_button = QPushButton("View Integration Results")
            self.view_results_button.clicked.connect(lambda: self._show_integration_results(self.integration_results))
            self.statusBar().addPermanentWidget(self.view_results_button)
        
        # Update status bar
        if not success_messages:
            self.status_bar.showMessage(f"Integration complete: {len(integration_results['peaks'])} peaks found. Click the button to view results.")
        
        # Notify peaks integrated
        self.on_peaks_integrated(integration_results['peaks'])

    def _no_peaks_reason(self, params) -> str:
        """Why the last integration found nothing, for the status bar and the batch log."""
        from logic.no_peaks_message import no_peaks_message
        y = (self.current_processed or {}).get('corrected_y')
        signal_range = float(np.nanmax(y) - np.nanmin(y)) if y is not None and len(y) else 0.0
        return no_peaks_message(
            min_prominence=float(params['peaks'].get('min_prominence', 0.05)),
            signal_range=signal_range,
            method_loaded=self.current_method_path is not None,
        )

    def integrate_peaks_no_ui(self, ms_data=None, quality_options=None, params=None):
        """Thread-safe version of integration without UI updates.

        Args:
            ms_data: Optional MS data dict.
            quality_options: Optional quality assessment options.
            params: Pre-fetched parameters dict. If None, fetches from parameters_frame
                    (requires main thread).
        """
        try:
            # Check for valid data (no UI messaging)
            if not hasattr(self, 'current_processed') or self.current_processed is None:
                return None

            # Check if peak detection is enabled (positive or negative, no UI messaging)
            if params is None:
                params = self.parameters_frame.get_parameters()
            peaks_enabled = params['peaks']['enabled']
            neg_peaks_enabled = params.get('negative_peaks', {}).get('enabled', False)
            if not peaks_enabled and not neg_peaks_enabled:
                return None

            inputs = self._integration_inputs(params, ms_data, quality_options)
            return self._finalize_integration(self._compute_integration(inputs))

        except Exception as e:
            print(f"Error in integrate_peaks_no_ui: {str(e)}")
            traceback.print_exc()
            return None

    def _integration_inputs(self, params, ms_data, quality_options):
        """Snapshot everything integration reads from the app, so it can run on any thread."""
        return {
            'processed': self.current_processed,
            'params': params,
            'ms_data': ms_data,
            'quality_options': quality_options,
            'area_factor': self._method_area_factor(),
            'profile': self.current_profile,
        }

    def _compute_integration(self, inputs):
        """Integrate a snapshot and apply Area Reject. Touches no widgets (runs off the UI thread)."""
        params = inputs['params']
        processed = inputs['processed']
        area_factor = inputs['area_factor']
        peak_mode = params['peaks'].get('mode', 'classical')

        if peak_mode == 'peak_splitting':
            deconv_windows = params.get('peak_splitting', {}).get('windows', [])
            if deconv_windows:
                # Hybrid mode: integrate classical peaks outside windows
                # with the normal integrator, peak splitting components with the
                # peak splitting integrator, then merge.
                integration_results = self._integrate_hybrid(
                    processed, params, inputs['ms_data'], inputs['quality_options'], area_factor,
                )
            else:
                # Full peak splitting — all peaks are peak splitting components
                integration_results = self._integrate_peak_splitting(processed, area_factor)
        else:
            # Extract peak groups from parameters
            peak_groups = params.get('integration', {}).get('peak_groups', [])

            # Pass the active profile for feature class selection
            integration_results = self.processor.integrate_peaks(
                processed_data=processed,
                ms_data=inputs['ms_data'],
                quality_options=inputs['quality_options'],
                area_factor=area_factor,
                peak_groups=peak_groups if peak_groups else None,
                profile=inputs['profile'],
                area_reject=params['peaks'].get('area_reject', 0.0),
                area_reject_events=params['peaks'].get('area_reject_events'),
                area_reject_before_grouping=params['peaks'].get('area_reject_before_grouping', False),
            )

        # Check if integration was successful
        if not integration_results:
            return None

        if peak_mode == 'peak_splitting' and not deconv_windows:
            from logic.area_reject import apply_area_reject
            apply_area_reject(integration_results, params['peaks'].get('area_reject', 0.0),
                              params['peaks'].get('area_reject_events'))
        return integration_results

    def _finalize_integration(self, integration_results):
        """RT-match, quantitate and store computed results (UI thread). None when no peaks remain."""
        if integration_results is None:
            self.integration_results = None
            self.integrated_peaks = []
            return None
        self._area_rejected_rts = list(integration_results.get('area_rejected_rts', []))
        if not integration_results['peaks']:
            self.integration_results = None
            self.integrated_peaks = []
            return None

        # Apply RT matching to peaks if enabled
        self._apply_rt_matching_to_peaks(integration_results['peaks'])

        # RF-table amounts go on the peaks here, before anything exports them:
        # Integrate and the batch worker both write out what this returns.
        if (self.current_method.quant_strategy == "rf_table"
                and self.quantitation_frame.is_enabled()):
            self._quantitate_rf(integration_results['peaks'])

        # Store integration results
        self.integration_results = integration_results

        # Store peaks separately for easier access
        self.integrated_peaks = integration_results['peaks']

        return integration_results

    def _integrate_peak_splitting(self, processed, area_factor):
        """Integrate peaks using cached peak splitting components (EMG or geometric)."""
        from logic.deconvolution import (
            integrate_emg_components, integrate_deconv_components,
            EMGComponent, DeconvComponent,
        )

        visible_components = processed.get('fitted_curves', [])
        if not visible_components:
            return None

        # Dispatch based on component type
        if isinstance(visible_components[0], DeconvComponent):
            return integrate_deconv_components(
                visible_components,
                processed['x'],
                processed['corrected_y'],
                processed['baseline_y'],
                area_factor,
            )
        else:
            return integrate_emg_components(
                visible_components,
                processed['x'],
                processed['corrected_y'],
                processed['baseline_y'],
                area_factor,
            )
    
    def _method_area_factor(self):
        """Resolve the area multiplier from the method (None/0 => no scaling)."""
        return self.current_method.area_factor

    def _integrate_hybrid(self, processed, params, ms_data, quality_options, area_factor):
        """Integrate peaks in hybrid mode: classical integrator for peaks
        outside peak splitting windows, peak splitting integrator for components inside.
        """
        deconv_windows = params.get('peak_splitting', {}).get('windows', [])

        # --- 1. Identify which peaks are classical vs deconv ---
        all_px = processed.get('peaks_x', np.array([]))
        fitted_curves = processed.get('fitted_curves', [])
        deconv_rts = {c.retention_time for c in fitted_curves}

        def _in_any_window(rt):
            for win in deconv_windows:
                if len(win) == 2 and win[0] <= rt <= win[1]:
                    return True
            return False

        # Build mask: True = classical peak (outside windows)
        classical_mask = np.array([
            (rt not in deconv_rts) and not _in_any_window(rt)
            for rt in all_px
        ], dtype=bool) if len(all_px) > 0 else np.array([], dtype=bool)

        # --- 2. Integrate classical peaks via the normal integrator ---
        classical_results = None
        if np.any(classical_mask):
            classical_processed = dict(processed)
            classical_processed['peaks_x'] = all_px[classical_mask]
            classical_processed['peaks_y'] = processed['peaks_y'][classical_mask]
            full_meta = processed.get('peak_metadata', [])
            classical_processed['peak_metadata'] = [
                m for m, keep in zip(full_meta, classical_mask) if keep
            ]
            # Split mode: the merge below renumbers peaks (breaking skim_parent/skim_children) and
            # drops the skim shading arrays. classical_processed is a copy; processed keeps its rider.
            classical_processed['rider'] = None
            peak_groups = params.get('integration', {}).get('peak_groups', [])
            classical_results = self.processor.integrate_peaks(
                processed_data=classical_processed,
                ms_data=ms_data,
                quality_options=quality_options,
                area_factor=area_factor,
                peak_groups=peak_groups if peak_groups else None,
                area_reject=params.get('peaks', {}).get('area_reject', 0.0),
                area_reject_events=params.get('peaks', {}).get('area_reject_events'),
                area_reject_before_grouping=params.get('peaks', {}).get('area_reject_before_grouping', False),
            )

        # --- 3. Integrate peak splitting components ---
        deconv_results = self._integrate_peak_splitting(processed, area_factor)
        if deconv_results:
            from logic.area_reject import apply_area_reject
            apply_area_reject(deconv_results, params.get('peaks', {}).get('area_reject', 0.0),
                              params.get('peaks', {}).get('area_reject_events'))

        # --- 4. Merge results, sorted by retention time ---
        if classical_results and deconv_results:
            merged = {}
            for key in ('peaks', 'x_peaks', 'y_peaks', 'baseline_peaks',
                        'retention_times', 'integrated_areas',
                        'integration_bounds', 'peaks_list'):
                c_vals = classical_results.get(key, [])
                d_vals = deconv_results.get(key, [])
                merged[key] = list(c_vals) + list(d_vals)

            # Sort everything by retention time
            sort_idx = sorted(
                range(len(merged['retention_times'])),
                key=lambda i: merged['retention_times'][i],
            )
            for key in merged:
                merged[key] = [merged[key][i] for i in sort_idx]
            merged['area_rejected_rts'] = (classical_results.get('area_rejected_rts', [])
                                           + deconv_results.get('area_rejected_rts', []))

            # Re-number peaks sequentially
            for i, peak in enumerate(merged['peaks']):
                peak.peak_number = i + 1

            n_class = len(classical_results.get('peaks', []))
            n_deconv = len(deconv_results.get('peaks', []))
            print(f"  Hybrid integration: {n_class} classical + "
                  f"{n_deconv} deconvolved = {len(merged['peaks'])} total peaks")
            return merged
        elif classical_results:
            return classical_results
        elif deconv_results:
            return deconv_results
        else:
            return None

    def _apply_rt_matching_to_peaks(self, peaks):
        """Apply RT table matching to integrated peaks via shared logic."""
        import logic.rt_matching as rt_matching
        # is_enabled() is the runtime on/off toggle (checkbox + data present);
        # it is NOT persisted in the method, so it stays a frame call.
        if not self.rt_table_frame.is_enabled():
            return
        params = self.current_method.rt_matching
        df = self.current_method.rt_table_as_dataframe()
        if df.empty:
            return
        # Matching and the optional "Allow duplicate matches" dedup both live in
        # logic/rt_matching so the GUI and /api/run behave identically; the
        # checkbox reaches it through params.allow_duplicates.
        rt_matching.apply_rt_matching(peaks, df, params)

    def _show_integration_results(self, integration_results):
        """Show integration results in a dialog."""
        # Create dialog
        dialog = QDialog(self)
        dialog.setWindowTitle("Integration Results")
        dialog.resize(900, 500)
        
        # Create layout
        layout = QVBoxLayout(dialog)
        
        # Create table
        table = QTableWidget()
        peaks = integration_results['peaks']
        
        # Get headers from the feature class, with a Quality column appended
        if peaks and hasattr(peaks[0], 'column_headers'):
            data_headers = peaks[0].column_headers()
        else:
            data_headers = ['Compound ID', 'Peak #', 'Ret Time', 'Integrator', 'Width', 'Area', 'Start Time', 'End Time']
        headers = data_headers + ['Quality']
        table.setColumnCount(len(headers))
        table.setHorizontalHeaderLabels(headers)
        
        # Populate table
        table.setRowCount(len(peaks))
        
        for i, peak in enumerate(peaks):
            # Add regular peak data
            for j, value in enumerate(peak.as_row()):
                item = QTableWidgetItem(str(value))
                table.setItem(i, j, item)
            
            # Add quality indicator in the last column
            text, color = _quality_text(peak)
            quality_item = QTableWidgetItem(text)
            quality_item.setForeground(QBrush(color))

            table.setItem(i, len(headers)-1, quality_item)
        
        # Adjust column widths
        header = table.horizontalHeader()
        for i in range(len(headers)):
            header.setSectionResizeMode(i, QHeaderView.ResizeToContents)
        
        # Add table to layout
        layout.addWidget(table)
        
        # Add buttons
        button_layout = QHBoxLayout()
        
        # Export button
        export_button = QPushButton("Export to CSV")
        export_button.clicked.connect(lambda: self._export_integration_results(integration_results))
        button_layout.addWidget(export_button)
        
        # Close button
        close_button = QPushButton("Close")
        close_button.clicked.connect(dialog.accept)
        button_layout.addWidget(close_button)
        
        layout.addLayout(button_layout)
        
        # Show dialog
        dialog.exec()

    def _export_integration_results(self, integration_results):
        """Export integration results to a CSV file.
        
        Args:
            integration_results: Dictionary containing integration results
        """
        # Get file path
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Integration Results", "", "CSV Files (*.csv)"
        )
        
        if not file_path:
            return
        
        # Create DataFrame from peaks
        peaks_data = [peak.as_dict() for peak in integration_results['peaks']]
        df = pd.DataFrame(peaks_data)
        
        # Export to CSV
        df.to_csv(file_path, index=False)
        
        # Show confirmation
        self.status_bar.showMessage(f"Integration results exported to {file_path}")
    
    def _save_integration_json(self, integration_results):
        """Save integration results as JSON in the data directory."""
        # Check if we have a valid data directory
        if not hasattr(self, 'current_directory_path') or not self.current_directory_path:
            print("DEBUG: No current_directory_path available")
            self.status_bar.showMessage("No data directory available for saving results")
            return False
        
        try:
            # Get current data directory
            data_dir_path = self.current_directory_path
            print(f"DEBUG: Saving integration results to {data_dir_path}")
            
            # First try to get metadata from current_sample_data if it exists
            if hasattr(self, 'current_sample_data') and self.current_sample_data is not None:
                print("DEBUG: Using metadata from current_sample_data")
                sample_id = os.path.basename(data_dir_path)
                
                # Detector might be set from data handler
                detector = getattr(self.data_handler, 'current_detector', 'Unknown')  # Use actual detector
                
                # Extract metadata from sample data
                method = self.current_sample_data.metadata.get('method', 'Unknown')
                if method and '.M' in method:
                    method = method.split('.M')[0]
                    
                notebook = self.current_sample_data.metadata.get('notebook', sample_id)
                timestamp = self.current_sample_data.metadata.get('date', datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                signal = f"Signal: {notebook}\\{detector}.ch"
                
            # Otherwise try to get the file metadata directly from the data directory
            elif hasattr(self, 'data_handler'):
                try:
                    # Use the current detector for metadata
                    detector = self.data_handler.current_detector
                    fid_metadata = self.data_handler.get_detector_metadata(detector)
                    print(f"DEBUG: Successfully accessed {detector}.ch metadata")
                    
                    # Extract metadata from the detector file
                    data_dir_obj = self.data_handler.current_data_dir
                    sample_id = getattr(data_dir_obj, 'name', os.path.basename(data_dir_path))
                    timestamp = fid_metadata.get('date', data_dir_obj.metadata.get('date', datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
                    method = fid_metadata.get('method', data_dir_obj.metadata.get('method', 'Unknown'))
                    if method and '.M' in method:
                        method = method.split('.M')[0]
                    
                    # Keep the detector as retrieved from data_handler (don't hardcode)
                    notebook = fid_metadata.get('notebook', data_dir_obj.metadata.get('notebook', sample_id))
                    signal = f"Signal: {notebook}\\{detector}.ch"
                    
                except Exception as e:
                    print(f"DEBUG: Failed to get FID1A.ch metadata: {str(e)}")
                    
                    # Fall back to directory metadata
                    print("DEBUG: Falling back to directory metadata")
                    data_dir_obj = self.data_handler.current_data_dir
                    sample_id = getattr(data_dir_obj, 'name', os.path.basename(data_dir_path))
                    timestamp = data_dir_obj.metadata.get('date', datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                    method = data_dir_obj.metadata.get('method', 'Unknown')
                    if method and '.M' in method:
                        method = method.split('.M')[0]
                    
                    # Use the current detector from data handler (don't hardcode)
                    detector = self.data_handler.current_detector
                    notebook = data_dir_obj.metadata.get('notebook', sample_id)
                    signal = f"Signal: {notebook}\\{detector}.ch"
            
            print(f"DEBUG: Extracted metadata - Sample: {sample_id}, Method: {method}")
        except Exception as e:
            # Fallback in case of error
            print(f"DEBUG: Error extracting metadata: {str(e)}")
            sample_id = os.path.basename(data_dir_path)
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            method = "Unknown"
            notebook = sample_id
            detector = getattr(self.data_handler, 'current_detector', 'Unknown')  # Use actual detector as fallback
            signal = f"Signal: {notebook}\\{detector}.ch"
        
        # Prepare data structure for output
        result_data = {
            'sample_id': sample_id,
            'timestamp': timestamp,
            'method': method,
            'detector': detector,
            'signal': signal,
            'notebook': notebook,
            'peaks': []
        }
        
        # Add peaks data
        peaks = integration_results.get('peaks', [])
        for peak in peaks:
            peak_data = {
                'compound_id': peak.compound_id,
                'peak_number': peak.peak_number,
                'retention_time': peak.retention_time,
                'integrator': peak.integrator,
                'width': peak.width,
                'area': peak.area,
                'start_time': peak.start_time,
                'end_time': peak.end_time
            }
            result_data['peaks'].append(peak_data)
        
        # Define the file path and save the results as JSON
        result_filename = f"{notebook} - {detector}.json"
        result_file_path = os.path.join(data_dir_path, result_filename)
        
        print(f"DEBUG: Writing to {result_file_path}")
        with open(result_file_path, 'w') as result_file:
            json.dump(result_data, result_file, indent=4)
        
        print(f"DEBUG: Successfully wrote integration results")
        self.status_bar.showMessage(f"Integration results saved to {result_filename}")
        return True


    def _refuse_batch_in_gcxgc_mode(self) -> bool:
        """Tell the user batch processing does not handle GCxGC runs; True when refused."""
        if not self._gcxgc_mode:
            return False
        QMessageBox.information(self, "Batch processing",
                                "Batch processing is not supported for GCxGC runs yet. "
                                "Process GCxGC runs one at a time.")
        return True

    def _refuse_run_with_open_segment(self) -> bool:
        """R22: a batch or automation run reads (and a per-detector batch restores) the method,
        so an open segment's unsaved draft would run and could be persisted; True when refused."""
        if not self.parameters_frame.has_open_segment():
            return False
        self.status_bar.showMessage("Save or cancel the open segment first")
        return True

    def on_automation_clicked(self):
        """Handle automation button click."""
        if self._refuse_batch_in_gcxgc_mode():
            return
        # Start the automation process directly without checking enabled state
        self.start_automation()

    def start_automation(self):
        """Start the automation process."""
        if self._refuse_run_with_open_segment():
            return
        # Check for current directory
        if not hasattr(self.data_handler, 'current_directory_path') or not self.data_handler.current_directory_path:
            self.status_bar.showMessage("No directory selected")
            return
        
        # Get the parent directory of the current file
        current_dir = self.data_handler.current_directory_path
        parent_dir = os.path.dirname(current_dir)
        
        # Create and show the automation dialog
        self.automation_dialog = AutomationDialog(self)
        self.automation_dialog.cancelled.connect(self.cancel_automation)

        # Manual overrides are a per-batch opt-in (Batch Job dialog). A finished batch's
        # options outlive it, and the worker reads them: Automation never opts in.
        if getattr(self, 'batch_options', None):
            self.batch_options.pop('apply_manual_overrides', None)

        # Create the worker
        self.automation_worker = AutomationWorker(self, parent_dir)
        
        # Connect signals
        self.automation_worker.signals.started.connect(
            lambda total: self.automation_dialog.update_overall_progress(0, total))
        
        self.automation_worker.signals.file_started.connect(
            lambda filename, idx, total: self.automation_dialog.update_overall_progress(idx-1, total))
        
        self.automation_worker.signals.file_progress.connect(
            lambda filename, step, percent: self.automation_dialog.update_file_progress(filename, step, percent))
        
        self.automation_worker.signals.log_message.connect(
            self.update_status_from_worker, 
            Qt.ConnectionType.QueuedConnection
        )
        
        self.automation_worker.signals.log_message.connect(
            self.automation_dialog.add_log_message,
            Qt.ConnectionType.QueuedConnection
        )
        
        self.automation_worker.signals.finished.connect(
            self.on_automation_finished)
        
        self.automation_worker.signals.error.connect(
            lambda msg: self.on_automation_error(msg))
        
        # Add this new connection for smoother overall progress
        self.automation_worker.signals.overall_progress.connect(
            lambda current, total, percent: self.automation_dialog.update_overall_progress_percent(current, total, percent)
        )
        
        # Add this connection for status bar updates
        self.automation_worker.signals.log_message.connect(self.update_status_from_worker)
        
        # Start worker in a thread
        self.automation_threadpool = QThreadPool()
        self.automation_threadpool.start(self.automation_worker)
        
        # Show the dialog
        self.automation_dialog.show()

    def cancel_automation(self):
        """Cancel the automation process."""
        if hasattr(self, 'automation_worker'):
            self.automation_worker.cancelled = True
            
            # Also cancel any inner workers
            if hasattr(self.automation_worker, 'batch_worker') and self.automation_worker.batch_worker:
                self.automation_worker.batch_worker.cancelled = True
                
            self.status_bar.showMessage("Cancelling automation...")
            
            # Update dialog if visible
            if hasattr(self, 'automation_dialog') and self.automation_dialog.isVisible():
                self.automation_dialog.add_log_message("Cancellation requested - this may take a moment to complete...")

    def on_automation_finished(self):
        """Handle automation completion."""
        # Check if automation was cancelled
        was_cancelled = False
        if hasattr(self, 'automation_worker') and self.automation_worker.cancelled:
            was_cancelled = True
            self.status_bar.showMessage("Automation cancelled")
        else:
            self.status_bar.showMessage("Automation completed")
        
        # Add appropriate message to the dialog
        if hasattr(self, 'automation_dialog') and self.automation_dialog.isVisible():
            if was_cancelled:
                self.automation_dialog.mark_cancelled()
            else:
                self.automation_dialog.mark_completed(success=True)

    def on_automation_error(self, error_message):
        """Handle automation error."""
        self.status_bar.showMessage("Automation error")
        
        # Add error message to the dialog
        if hasattr(self, 'automation_dialog') and self.automation_dialog.isVisible():
            self.automation_dialog.mark_error(error_message)

    # Add this helper method to create batch search workers
    def _create_batch_search_worker(self):
        """Create a batch search worker without showing a progress dialog."""
        # Check if we have the required components
        if not hasattr(self.ms_frame, 'ms_toolkit') or not self.ms_frame.ms_toolkit:
            return None
        
        if not self.ms_frame.library_loaded:
            return None
        
        if not hasattr(self, 'integrated_peaks') or not self.integrated_peaks:
            return None
        
        # Check if we have a data directory
        if not hasattr(self.data_handler, 'current_directory_path') or not self.data_handler.current_directory_path:
            return None
        
        # Ensure the current m/z shift from the UI is applied to the toolkit
        try:
            mz_shift = int(self.ms_frame.mz_shift_entry.text() or 0)
            self.ms_frame.ms_toolkit.mz_shift = mz_shift
        except (ValueError, AttributeError):
            mz_shift = 0
        
        # Get MS search options
        if hasattr(self.ms_frame, 'search_options'):
            search_options = self.ms_frame.search_options
        else:
            search_options = {
                'search_method': 'vector',
                'extraction_method': 'apex',
                'range_points': 5,
                'tic_weight': True,
                'subtract_enabled': True,
                'subtraction_method': 'min_tic',
                'subtract_weight': 0.1,
                'similarity': 'composite',
                'weighting': DEFAULT_WEIGHTING,
                'unmatched': 'keep_all',
                'intensity_power': 0.6,
                'top_n': 5
            }
        
        # Create the worker
        worker = BatchSearchWorker(
            self.ms_frame.ms_toolkit,
            self.integrated_peaks,
            self._get_ms_data_path(),
            options={
                **search_options,
                'mz_shift': mz_shift,
                'debug': True
            },
            ms_time_offset=float(getattr(self.data_handler, 'ms_time_offset', 0.0)),
        )

        return worker


    @Slot(dict)
    def on_rt_table_changed(self, rt_settings):
        """Handle RT table settings changes."""
        # Store RT settings for use during integration
        self.rt_settings = rt_settings
        
        if rt_settings['enabled']:
            count = len(rt_settings['rt_table']) if rt_settings['rt_table'] is not None else 0
            self.status_bar.showMessage(f"RT matching enabled with {count} compounds")
        else:
            self.status_bar.showMessage("RT matching disabled")
    
    @Slot()
    def on_quantitation_changed(self):
        """Handle quantitation settings changes."""
        settings = self.quantitation_frame.get_settings()
        
        if settings and settings['enabled']:
            compound = settings['internal_standard'].get('compound', 'Unknown')
            self.status_bar.showMessage(f"Quantitation enabled with IS: {compound}")
        else:
            self.status_bar.showMessage("Quantitation disabled")

    @Slot(dict)
    def on_parameters_changed(self, params):
        """Handle parameter changes from the parameters frame"""
        if self._gcxgc_mode:
            return      # GCxGC settings apply at Integrate; _on_params_writeback keeps them in the method
        print("Parameters changed signal received!")
        
        # Check if we have data to process
        if self.current_x is not None and self.current_y is not None:
            print(f"Processing data with shape: x={len(self.current_x)}, y={len(self.current_y)}")
            self.status_bar.showMessage("Processing with updated parameters...")
            
            # Update status message with details
            method_name = params['baseline']['method']
            lambda_val = params['baseline']['lambda']
            view_mode = "corrected" if params['baseline']['show_corrected'] else "raw with baseline"
            
            # Build status message
            msg_parts = []
            
            if params['smoothing']['enabled']:
                smooth_parts = []
                if params['smoothing'].get('median_enabled', False):
                    mk = params['smoothing'].get('median_kernel', 5)
                    smooth_parts.append(f"med={mk}")
                smooth_method = params['smoothing'].get('method', 'whittaker')
                if smooth_method == 'savgol':
                    sg_w = params['smoothing'].get('savgol_window', 3)
                    sg_p = params['smoothing'].get('savgol_polyorder', 1)
                    smooth_parts.append(f"SG w={sg_w}, p={sg_p}")
                else:
                    smooth_lam = params['smoothing']['lambda']
                    smooth_d = params['smoothing'].get('diff_order', 1)
                    smooth_parts.append(f"\u03bb={smooth_lam:.0e}, d={smooth_d}")
                msg_parts.append(f"Smoothing ({', '.join(smooth_parts)})")
            
            # Always include baseline info since we're always applying baseline correction
            msg_parts.append(f"{method_name} baseline (λ={lambda_val:.0f})")
            
            # Add view mode info
            msg_parts.append(f"View: {view_mode}")
            
            if msg_parts:
                msg = "Applied: " + ", ".join(msg_parts)
            else:
                msg = "Processing complete"
                
            # Process in the background; the summary shows once the new result is drawn
            self._request_processing(done_message=msg)
            print(msg)
        else:
            print("No data available to process!")
            self.status_bar.showMessage("Load data first before changing parameters")
    
    def process_and_display(self, x, y, new_file=False, profile=None, skip_render=False):
        """Process data with current parameters and update display"""
        # Validate input data
        if x is None or y is None:
            print("No data to process")
            return

        if len(x) != len(y):
            print(f"Data length mismatch: x={len(x)}, y={len(y)}")
            return

        # Data is already interpolated to standard length
        print(f"Processing data with {len(x)} points")
        inputs = self._processing_inputs(x, y, profile)
        processed = self._compute_processing(inputs)
        self._commit_processing(processed, inputs, new_file=new_file, skip_render=skip_render)

    def _processing_inputs(self, x, y, profile):
        """Snapshot everything processing reads from the UI, so it can run on any thread."""
        params = self.parameters_frame.get_parameters()
        params['rt_guided'] = self.current_method.to_processor_params()['rt_guided']

        # Get MS data range if available
        ms_range = None
        if hasattr(self, 'plot_frame') and hasattr(self.plot_frame, 'tic_data') and self.plot_frame.tic_data is not None:
            if 'x' in self.plot_frame.tic_data and len(self.plot_frame.tic_data['x']) > 0:
                ms_min = np.min(self.plot_frame.tic_data['x'])
                ms_max = np.max(self.plot_frame.tic_data['x'])
                ms_range = (ms_min, ms_max)
                print(f"Using MS range for peak filtering: {ms_min:.2f} to {ms_max:.2f} min")

        return {'x': np.array(x, copy=True), 'y': np.array(y, copy=True), 'params': params,
                'ms_range': ms_range, 'profile': profile}

    def _compute_processing(self, inputs):
        """Process a snapshot from _processing_inputs. Touches no widgets (runs off the UI thread)."""
        params = inputs['params']
        # Pass the active profile for defaults and stage-gating
        processed = self.processor.process(inputs['x'], inputs['y'], params, inputs['ms_range'],
                                           profile=inputs['profile'])

        # --- Peak splitting mode: replace classical peaks with U-Net pipeline ---
        if params['peaks'].get('mode', 'classical') == 'peak_splitting' and params['peaks']['enabled']:
            self._apply_peak_splitting(processed, params)
        return processed

    def _commit_processing(self, processed, inputs, new_file=False, skip_render=False):
        """Make *processed* the current result and draw it (UI thread)."""
        params = inputs['params']
        ms_range = inputs['ms_range']

        # Always store for downstream use (integration, export)
        self.current_processed = processed
        # New processing: fresh baseline notes; the peaks are stale until the next Integrate
        self._baseline_warnings = list(zip(processed['baseline_note_times'], processed['baseline_notes']))
        self._baseline_ms_range = ms_range   # breaks outside it split no baseline (inside-peak check)
        self._peak_warnings = []
        self._push_segment_warnings()

        if not skip_render:
            # Update the chromatogram plot
            self.plot_frame.plot_chromatogram(
                processed,
                show_corrected=params['baseline']['show_corrected'],
                new_file=new_file
            )

            self._refresh_segment_overlay()

            # Force a repaint
            self.plot_frame.canvas.draw_idle()

        # Store the processed data for reference
        self.current_processed = processed

    def _push_segment_warnings(self):
        self.parameters_frame.set_segment_warnings(self._baseline_warnings + self._peak_warnings)

    def _clear_segment_warnings(self):
        self._baseline_warnings, self._peak_warnings = [], []
        self._push_segment_warnings()

    def _on_segment_state_changed(self, state):
        self._open_segment_state = state
        self._refresh_segment_overlay()

    def _on_segment_span_requested(self, start, end):
        """Shift-drag on the plot: open a new (unsaved) segment over the span."""
        pf = self.parameters_frame
        if pf.has_open_segment():   # never discard a draft the user is editing
            self.status_bar.showMessage("Save or cancel the open segment first")
            return
        if pf.section_groups['segments'].isHidden():   # hidden in Configure Visible Parameters
            pf.set_section_visibility({'segments': True})
        pf.open_segment(None, (start, end))

    def _refresh_segment_overlay(self):
        """Hand the plot the method's segments, its whole-run breaks and the open segment."""
        params = self.parameters_frame.current_params
        self.plot_frame.set_segment_overlay(
            params.get('peak_windows') or [],
            [float(bp['time']) for bp in segments_view(params)['whole_run_breaks']],
            self._open_segment_state)

    def _apply_peak_splitting(self, processed, params):
        """Run the peak splitting pipeline and inject results into processed data.

        Hybrid mode: when peak splitting windows are specified, classical peaks
        are kept outside those windows and only replaced inside them by
        peak splitting components.  When no windows are specified, all classical
        peaks are replaced (full peak splitting).
        """
        from logic.deconvolution import (
            is_available, run_deconvolution_pipeline, EMGComponent, DeconvComponent
        )
        if not is_available():
            print("Peak splitting not available (missing torch or model weights)")
            return

        corrected_y = processed['corrected_y']

        # Gather peak splitting parameters
        deconv_params = params.get('peak_splitting', {})
        deconv_windows = deconv_params.get('windows', [])
        # Deconv pipeline always uses min_prominence=0 (optimal for U-Net
        # peak detection).  The main prominence box controls classical peak
        # detection, which matters in hybrid mode (outside deconv windows).
        smoothing_params = (params['smoothing']
                            if params['smoothing'].get('enabled', False)
                            else None)

        splitting_method = deconv_params.get('splitting_method', 'geometric')
        pipeline_kwargs = dict(
            min_prominence=0,
            smoothing_params=smoothing_params,
            splitting_method=splitting_method,
            heatmap_threshold=deconv_params.get('heatmap_threshold', 0.36),
            pre_fit_signal_threshold=deconv_params.get('pre_fit_signal_threshold', 0.05),
            min_area_frac=deconv_params.get('min_area_frac', 0.15),
            valley_threshold_frac=deconv_params.get('valley_threshold_frac', 0.48),
        )
        if splitting_method == 'emg':
            pipeline_kwargs.update(
                mu_bound_factor=deconv_params.get('mu_bound_factor', 0.68),
                fat_threshold_frac=deconv_params.get('fat_threshold_frac', 0.44),
                dedup_sigma_factor=deconv_params.get('dedup_sigma_factor', 1.32),
            )
        else:
            pipeline_kwargs.update(
                dedup_rt_tolerance=deconv_params.get('dedup_rt_tolerance', 0.005),
            )

        # Cache invalidation: re-run if signal or any deconv param changed
        cache_key = (hash(corrected_y.tobytes()), str(pipeline_kwargs))
        if not hasattr(self, '_peak_splitting_cache') or self._peak_splitting_cache.get('key') != cache_key:
            print(f"Running peak splitting pipeline ({splitting_method})...")
            result = run_deconvolution_pipeline(
                processed['x'], corrected_y,
                **pipeline_kwargs,
            )
            self._peak_splitting_cache = {
                'key': cache_key,
                'result': result,
            }
        else:
            print("Using cached peak splitting result")
            result = self._peak_splitting_cache['result']

        # ------------------------------------------------------------------
        # Hybrid mode: when windows are specified, keep classical peaks outside
        # the windows and replace only those inside with deconv components.
        # When no windows: full replacement (original behaviour).
        # ------------------------------------------------------------------

        deconv_components = list(result.components) if result.components else []

        if deconv_windows:
            # Filter deconv components to only those within windows
            filtered_deconv = []
            for c in deconv_components:
                for win in deconv_windows:
                    if len(win) == 2 and win[0] <= c.retention_time <= win[1]:
                        filtered_deconv.append(c)
                        break
            n_removed = len(deconv_components) - len(filtered_deconv)
            if n_removed:
                print(f"  Window filter: kept {len(filtered_deconv)} of "
                      f"{len(deconv_components)} components in "
                      f"{len(deconv_windows)} window(s)")
            deconv_components = filtered_deconv

            # Preserve classical peaks that fall OUTSIDE deconv windows
            classical_px = processed.get('peaks_x', np.array([]))
            classical_py = processed.get('peaks_y', np.array([]))
            classical_meta = processed.get('peak_metadata', [])

            keep_mask = np.ones(len(classical_px), dtype=bool)
            for i, px in enumerate(classical_px):
                for win in deconv_windows:
                    if len(win) == 2 and win[0] <= px <= win[1]:
                        keep_mask[i] = False
                        break

            kept_classical_x = classical_px[keep_mask]
            kept_classical_y = classical_py[keep_mask]
            kept_classical_meta = [m for m, k in zip(classical_meta, keep_mask) if k]

            n_classical_removed = int(np.sum(~keep_mask))
            print(f"  Hybrid mode: keeping {len(kept_classical_x)} classical peaks "
                  f"(removed {n_classical_removed} inside windows), "
                  f"adding {len(deconv_components)} deconv components")

            # Build deconv arrays
            if deconv_components:
                deconv_x = np.array([c.retention_time for c in deconv_components])
                deconv_y = np.array([
                    corrected_y[int(np.argmin(np.abs(processed['x'] - c.retention_time)))]
                    for c in deconv_components
                ])
                deconv_meta = [
                    {
                        'x': c.retention_time,
                        'y': c.peak_height,
                        'type': 'peak',
                        'is_shoulder': False,
                        'is_negative': False,
                        'index': int(np.argmin(np.abs(processed['x'] - c.retention_time))),
                    }
                    for c in deconv_components
                ]
            else:
                deconv_x = np.array([])
                deconv_y = np.array([])
                deconv_meta = []

            # Merge classical (outside) + deconv (inside), sorted by RT
            if len(kept_classical_x) > 0 and len(deconv_x) > 0:
                merged_x = np.concatenate([kept_classical_x, deconv_x])
                merged_y = np.concatenate([kept_classical_y, deconv_y])
                merged_meta = kept_classical_meta + deconv_meta
                sort_order = np.argsort(merged_x)
                processed['peaks_x'] = merged_x[sort_order]
                processed['peaks_y'] = merged_y[sort_order]
                processed['peak_metadata'] = [merged_meta[i] for i in sort_order]
            elif len(deconv_x) > 0:
                processed['peaks_x'] = deconv_x
                processed['peaks_y'] = deconv_y
                processed['peak_metadata'] = deconv_meta
            else:
                processed['peaks_x'] = kept_classical_x
                processed['peaks_y'] = kept_classical_y
                processed['peak_metadata'] = kept_classical_meta

            # Only store fitted curves for the deconv components (used for
            # overlay rendering); classical peaks have no fitted curves.
            processed['fitted_curves'] = deconv_components

        else:
            # No windows → full deconvolution replaces all classical peaks
            if not deconv_components:
                processed['peaks_x'] = np.array([])
                processed['peaks_y'] = np.array([])
                processed['peak_metadata'] = []
                processed['fitted_curves'] = []
                return

            peaks_x = np.array([c.retention_time for c in deconv_components])
            peaks_y = np.array([
                corrected_y[int(np.argmin(np.abs(processed['x'] - c.retention_time)))]
                for c in deconv_components
            ])

            processed['peaks_x'] = peaks_x
            processed['peaks_y'] = peaks_y
            processed['fitted_curves'] = deconv_components
            processed['peak_metadata'] = [
                {
                    'x': c.retention_time,
                    'y': c.peak_height,
                    'type': 'peak',
                    'is_shoulder': False,
                    'is_negative': False,
                    'index': int(np.argmin(np.abs(processed['x'] - c.retention_time))),
                }
                for c in deconv_components
            ]

    def debug_data(self):
        """Print debug information about current data."""
        if hasattr(self, 'current_x') and hasattr(self, 'current_y'):
            if self.current_x is not None and self.current_y is not None:
                print(f"Current data info:")
                print(f"  X: type={type(self.current_x)}, length={len(self.current_x)}")
                print(f"  Y: type={type(self.current_y)}, length={len(self.current_y)}")
                
                if hasattr(self, 'current_processed'):
                    print(f"Processed data info:")
                    for key, value in self.current_processed.items():
                        if isinstance(value, np.ndarray):
                            print(f"  {key}: type={type(value)}, length={len(value)}")
                        else:
                            print(f"  {key}: type={type(value)}")
            else:
                print("No current data available")
        else:
            print("Data attributes not initialized")

    def run_batch_ms_search(self):
        """Run MS library search on all integrated peaks."""
        # GCxGC mode uses its own spectrum extraction path
        if self._gcxgc_mode:
            self._run_gcxgc_batch_search()
            return

        # Check if we have the required components
        if not hasattr(self.ms_frame, 'ms_toolkit') or not self.ms_frame.ms_toolkit:
            self.status_bar.showMessage("MS toolkit not available")
            return
        
        if not self.ms_frame.library_loaded:
            self.status_bar.showMessage("MS library not loaded")
            QMessageBox.warning(self, "Library Not Loaded", "Please load an MS library first.")
            return
        
        if not hasattr(self, 'integrated_peaks') or not self.integrated_peaks:
            self.status_bar.showMessage("No integrated peaks available")
            QMessageBox.warning(self, "No Peaks", "Please integrate peaks first.")
            return
        
        # Check if we have a data directory
        if not hasattr(self.data_handler, 'current_directory_path') or not self.data_handler.current_directory_path:
            self.status_bar.showMessage("No data directory selected")
            return
        
        # Ensure the current m/z shift from the UI is applied to the toolkit
        try:
            mz_shift = int(self.ms_frame.mz_shift_entry.text() or 0)
            self.ms_frame.ms_toolkit.mz_shift = mz_shift
        except (ValueError, AttributeError) as e:
            self.status_bar.showMessage(f"Error setting m/z shift: {str(e)}")
            mz_shift = 0
        
        # Get MS search options from the MS frame
        if hasattr(self.ms_frame, 'search_options'):
            search_options = self.ms_frame.search_options
        else:
            search_options = {
                'search_method': 'vector',
                'extraction_method': 'apex',
                'range_points': 5,
                'tic_weight': True,
                'subtract_enabled': True,
                'subtraction_method': 'min_tic',
                'subtract_weight': 0.1,
                'similarity': 'composite',
                'weighting': DEFAULT_WEIGHTING,
                'unmatched': 'keep_all',
                'intensity_power': 0.6,
                'top_n': 5
            }
        
        # Create the worker instance for batch search - FIX HERE
        # Inconsistent construction of BatchSearchWorker. We have a method to do this.
        '''
        worker = BatchSearchWorker(
            self.ms_frame.ms_toolkit,
            self.integrated_peaks,
            self.data_handler.current_directory_path,
            options={
                'search_method': search_options['search_method'],
                'extraction_method': search_options['extraction_method'],
                'range_points': search_options['range_points'],
                'tic_weight': search_options['tic_weight'],
                'subtract_enabled': search_options['subtract_enabled'],
                'subtraction_method': search_options['subtraction_method'],
                'subtract_weight': search_options['subtract_weight'],
                'similarity': search_options['similarity'],
                'weighting': search_options['weighting'],
                'unmatched': search_options['unmatched'],
                'intensity_power': search_options['intensity_power'],
                'top_n': search_options['top_n'],
                'mz_shift': mz_shift,
                'debug': True
            }
        )
        '''
        # Using the method we alread have here -->
        worker = self._create_batch_search_worker()
        
        # Track the worker to be able to stop it
        self.batch_search_worker = worker
        
        # Connect the cancel button to stop the search
        progress_dialog = QProgressDialog("Searching MS library...", "Cancel", 0, len(self.integrated_peaks), self)
        progress_dialog.setWindowTitle("Batch MS Search")
        progress_dialog.setWindowModality(Qt.WindowModal)
        progress_dialog.setMinimumDuration(0)
        
        # CRITICAL FIX: Connect cancel button to cancellation method
        progress_dialog.canceled.connect(self._cancel_batch_search)
        
        # Connect signals
        worker.signals.started.connect(lambda total: 
            self.status_bar.showMessage(f"Starting batch search on {total} peaks..."))
        
        worker.signals.progress.connect(lambda i, name, results: 
            self._update_batch_search_progress(i, name, results, progress_dialog))
        
        worker.signals.finished.connect(lambda: 
            self._on_batch_search_finished(progress_dialog))
        
        worker.signals.error.connect(lambda msg: 
            self._on_batch_search_error(msg, progress_dialog))
        
        worker.signals.log_message.connect(
            self.update_status_from_worker, 
            Qt.ConnectionType.QueuedConnection
        )
        
        # Start worker
        QThreadPool.globalInstance().start(worker)

    def _cancel_batch_search(self):
        """Cancel the running batch search."""
        if hasattr(self, 'batch_search_worker'):
            # Set a cancel flag in the worker
            self.batch_search_worker.cancelled = True
            self.status_bar.showMessage("Batch search cancelled by user")
            
            # The finished signal will still be emitted by the worker, which will close the dialog
            # This ensures proper cleanup even when cancelled

    def _update_batch_search_progress(self, index, compound_name, results, dialog):
        """Update batch search progress."""
        dialog.setValue(index + 1)
        dialog.setLabelText(f"Found match: {compound_name}")

        # Update status bar
        self.status_bar.showMessage(f"Processing peak {index + 1}/{dialog.maximum()}: {compound_name}")

        # CRITICAL FIX: Explicitly update the peak object in the main thread
        # to ensure MS search results are properly synchronized
        if hasattr(self, 'integrated_peaks') and index < len(self.integrated_peaks) and results:
            peak = self.integrated_peaks[index]
            best_match = results[0]
            
            # Update the peak with MS search results in main thread
            peak.compound_id = best_match[0]
            peak.Compound_ID = best_match[0]  # Notebook-style field name
            peak.Qual = best_match[1]  # Match score
            
            # Get CAS number if available
            try:
                if hasattr(self.ms_frame, 'ms_toolkit') and hasattr(self.ms_frame.ms_toolkit, 'library'):
                    library = self.ms_frame.ms_toolkit.library
                    if best_match[0] in library:
                        compound = library[best_match[0]]
                        if hasattr(compound, 'casno'):
                            # Format CAS number (inline implementation to avoid import issues)
                            casno = compound.casno
                            if casno and isinstance(casno, str):
                                padded_casno = casno.zfill(9)
                                peak.casno = padded_casno[:-3] + '-' + padded_casno[-3:-1] + '-' + padded_casno[-1:]
                            else:
                                peak.casno = ""
            except Exception as e:
                print(f"Error getting CAS number in main thread: {e}")
            
            print(f"MAIN THREAD UPDATE: Peak {index} updated with {best_match[0]}, Qual={best_match[1]}")

        # Also update the peak in the results table if it exists
        self._update_peak_match_in_results(index, compound_name, results[0][1] if results else 0)

        # Process events to keep UI responsive
        QApplication.processEvents()

    def _on_batch_search_finished(self, dialog):
        """Handle batch search completion."""
        dialog.close()
        
        # DEBUG: Check what fields are actually set on peaks after MS search
        print("\n=== DEBUG: Checking peak fields after batch MS search ===")
        for i, peak in enumerate(self.integrated_peaks):
            print(f"Peak {i}: compound_id={getattr(peak, 'compound_id', 'MISSING')}, "
                  f"Compound_ID={getattr(peak, 'Compound_ID', 'MISSING')}, "
                  f"Qual={getattr(peak, 'Qual', 'MISSING')}, "
                  f"casno={getattr(peak, 'casno', 'MISSING')}")
        print("=" * 60)
        
        # Count successful matches
        match_count = sum(1 for peak in self.integrated_peaks 
                         if hasattr(peak, 'Compound_ID') and peak.Compound_ID)
        
        total_peaks = len(self.integrated_peaks)
        
        # Check if search was cancelled
        if hasattr(self, 'batch_search_worker') and self.batch_search_worker.cancelled:
            self.status_bar.showMessage(f"Batch MS search cancelled: {match_count}/{total_peaks} peaks identified")
        else:
            self.status_bar.showMessage(f"Batch MS search completed: {match_count}/{total_peaks} peaks identified")
        
        # Perform quantitation if a strategy is selected
        if self.current_method.quant_strategy and match_count > 0:
            self.run_quantitation_for_current_strategy()
        
        # Update results view
        self.update_results_view()
        
        # Use a helper method to handle the JSON/CSV saving on the main thread
        if match_count > 0:
            # Save the updated integration results back to the original JSON file
            if hasattr(self.data_handler, 'current_directory_path') and self.data_handler.current_directory_path:
                # Use a main thread method to handle all this
                self._save_and_export_results_main_thread(match_count, total_peaks)
        elif not (hasattr(self, 'batch_search_worker') and self.batch_search_worker.cancelled):
            # Only show this message if not cancelled
            QMessageBox.information(
                self, "Batch Search Complete", 
                "MS library search completed but no compounds were identified. This may occur if:\n\n"
                "1. The MS data file (.ms) is not present or accessible\n"
                "2. The peaks don't correspond to MS scans\n"
                "3. The m/z shift value needs adjustment\n\n"
                "Try adjusting the m/z shift or checking the data files."
            )

    def _save_and_export_results_main_thread(self, match_count, total_peaks):
        """Handle saving and exporting results on the main thread."""
        current_dir = self.data_handler.current_directory_path
        
        # Get quantitation settings if enabled
        quantitation_settings = None
        if hasattr(self, 'quantitation_frame') and self.quantitation_frame.is_enabled():
            quant_settings = self.quantitation_frame.get_settings()
            if quant_settings:
                # Get RF and carbon balance from UI
                rf_text = self.quantitation_frame.rf_label.text()
                c_balance_text = self.quantitation_frame.c_balance_label.text()
                
                # Build export-friendly quantitation metadata
                quantitation_settings = {
                    'enabled': True,
                    'method': quant_settings['method'],
                    'internal_standard': quant_settings['internal_standard'],
                    'sample': quant_settings['sample']
                }
                
                # Add RF if calculated
                if rf_text and rf_text != "—":
                    try:
                        quantitation_settings['response_factor'] = float(rf_text)
                    except:
                        pass
                
                # Add carbon balance if calculated
                if c_balance_text and c_balance_text != "—":
                    try:
                        c_balance_str = c_balance_text.rstrip('%')
                        quantitation_settings['carbon_balance'] = float(c_balance_str)
                    except:
                        pass
        
        # Use export manager for consistent export behavior
        try:
            detector = self.data_handler.current_detector if hasattr(self.data_handler, 'current_detector') else 'Unknown'
            # Export using export manager with quantitation settings
            export_result = self.export_manager.export_after_ms_search(
                self.integrated_peaks, 
                current_dir, 
                detector,
                quantitation_settings=quantitation_settings
            )
            
            # Show appropriate status message
            if export_result['json'] or export_result['csv']:
                export_messages = [msg for msg in export_result['messages'] if 'successfully' in msg or 'exported' in msg]
                if export_messages:
                    status_msg = f"MS search completed with {match_count}/{total_peaks} peaks identified. " + "; ".join(export_messages)
                    self.status_bar.showMessage(status_msg)
                    
                    # Only show dialog if not cancelled
                    if not (hasattr(self, 'batch_search_worker') and self.batch_search_worker.cancelled):
                        result_details = "\n".join(export_result['messages'])
                        QMessageBox.information(
                            self, "Batch Search Complete", 
                            f"MS library search completed with {match_count}/{total_peaks} peaks identified.\n\n{result_details}",
                            QMessageBox.Ok
                        )
                else:
                    self.status_bar.showMessage(f"MS search completed with {match_count}/{total_peaks} peaks identified")
            else:
                self.status_bar.showMessage("MS search completed but export failed")
                
        except Exception as e:
            print(f"Error in export manager: {e}")
            # Fallback: call exporters directly
            try:
                from logic.json_exporter import update_json_with_ms_search_results
                from logic.csv_exporter import export_results_to_csv
                detector = self.data_handler.current_detector if hasattr(self.data_handler, 'current_detector') else 'Unknown'
                proc_params = self.parameters_frame.get_parameters() if hasattr(self, 'parameters_frame') else None
                json_success = update_json_with_ms_search_results(self.integrated_peaks, current_dir, detector, processing_params=proc_params)

                if json_success:
                    csv_filename = os.path.join(current_dir, "RESULTS.CSV")
                    export_results_to_csv(self.integrated_peaks, csv_filename)
                    self.status_bar.showMessage(f"Updated integration results and exported to {csv_filename}")

                    if not (hasattr(self, 'batch_search_worker') and self.batch_search_worker.cancelled):
                        QMessageBox.information(
                            self, "Batch Search Complete",
                            f"MS library search completed with {match_count}/{total_peaks} peaks identified.\n\n"
                            f"Results saved to JSON and exported to {csv_filename}.",
                            QMessageBox.Ok
                        )
                else:
                    self.status_bar.showMessage("Failed to update integration results")
            except Exception as fallback_error:
                print(f"Fallback export also failed: {fallback_error}")
                self.status_bar.showMessage("Export failed")

    def _on_batch_search_error(self, error_message, dialog):
        """Handle batch search error."""
        dialog.close()
        self.status_bar.showMessage("Error in batch MS search")
        QMessageBox.critical(self, "Batch Search Error", error_message)

    def _get_ms_data_path(self):
        """Return the rainbow-readable .D path, resolving .C folders to their inner .D."""
        path = self.data_handler.current_directory_path
        if path and path.endswith('.C') and os.path.isdir(path):
            data_dir = os.path.join(path, 'data')
            if os.path.isdir(data_dir):
                for item in sorted(os.listdir(data_dir)):
                    candidate = os.path.join(data_dir, item)
                    if item.endswith('.D') and os.path.isdir(candidate):
                        return candidate
        return path

    def _on_deconvolve_ms_clicked(self):
        """Dispatch spectral deconvolution worker."""
        if not hasattr(self, 'integrated_peaks') or not self.integrated_peaks:
            return
        if not hasattr(self.data_handler, 'current_directory_path') or not self.data_handler.current_directory_path:
            return

        from logic.spectral_deconv_worker import SpectralDeconvWorker

        # Read params from MS options dialog settings
        deconv_params, grouping_params = self._get_spectral_deconv_params()

        worker = SpectralDeconvWorker(
            peaks=self.integrated_peaks,
            ms_data_path=self._get_ms_data_path(),
            deconv_params=deconv_params,
            grouping_params=grouping_params,
            ms_time_offset=self.data_handler.ms_time_offset,
        )

        progress_dialog = QProgressDialog(
            "Running spectral deconvolution...", "Cancel", 0, 100, self
        )
        progress_dialog.setWindowTitle("Spectral Deconvolution")
        progress_dialog.setWindowModality(Qt.WindowModal)
        progress_dialog.setMinimumDuration(0)
        progress_dialog.canceled.connect(lambda: setattr(worker, 'cancelled', True))

        worker.signals.progress.connect(
            lambda pct: (progress_dialog.setValue(pct),
                         self.status_bar.showMessage(f"Spectral deconvolution: {pct}%"))
        )
        worker.signals.finished.connect(
            lambda: self._on_deconvolve_ms_finished(progress_dialog, cancelled=worker.stopped_early)
        )
        worker.signals.error.connect(
            lambda msg: self._on_deconvolve_ms_error(msg, progress_dialog)
        )

        print(f"Running MS spectral deconvolution on {len(self.integrated_peaks)} peaks...")
        QThreadPool.globalInstance().start(worker)

    def _get_spectral_deconv_params(self):
        """Read spectral deconvolution and window grouping params from QSettings."""
        from logic.spectral_deconv_settings import load_spectral_deconv_settings
        return load_spectral_deconv_settings(QSettings("CalebCoatney", "ChromaKit"))

    def _on_deconvolve_ms_finished(self, progress_dialog=None, cancelled=False):
        """A run ended. ``cancelled``: Cancel stopped it before its last window (worker.stopped_early),
        so the windows it skipped kept no spectrum."""
        if progress_dialog:
            progress_dialog.setValue(100)
            progress_dialog.close()

        k = sum(
            1 for p in getattr(self, 'integrated_peaks', [])
            if getattr(p, 'deconvolved_spectrum', None) is not None
        )
        n = len(getattr(self, 'integrated_peaks', []))
        if cancelled:
            message = (f"Spectral deconvolution cancelled: {k} of {n} peaks have a deconvolved "
                       "spectrum; the rest use the fallback spectrum. Click Deconvolve MS to run "
                       "the whole file.")
        elif k == n:
            message = (f"Spectral deconvolution complete: all {n} peaks have a deconvolved "
                       "spectrum. Click MS Search All to search with them.")
        elif k > 0:
            message = (f"Spectral deconvolution complete: {k} of {n} peaks have a deconvolved "
                       f"spectrum; the other {n - k} use the fallback spectrum (MS Options → "
                       "Spectrum Extraction). Click MS Search All to search with them.")
        else:
            message = ("Spectral deconvolution complete: no peak got a deconvolved spectrum, so "
                       f"all {n} use the fallback spectrum. Click Inspect on the MS tab to check "
                       "the settings.")
        self.status_bar.showMessage(message)
        self._deconvolve_ms_run = True
        self.ms_frame.inspect_btn.setEnabled(True)
        self._refresh_current_peak_ms_display()

        if self._deconv_inspector is not None and self._deconv_inspector.isVisible():
            self._deconv_inspector.set_controls_enabled(True)
            self._deconv_inspector.refresh_current_window()

    def _on_deconvolve_ms_error(self, msg: str, progress_dialog=None):
        """``msg`` is the worker's full traceback: it goes to the console, its last line to the user."""
        if progress_dialog:
            progress_dialog.close()
        print(f"Spectral deconvolution failed:\n{msg}")
        lines = [ln for ln in msg.strip().splitlines() if ln.strip()]
        reason = lines[-1] if lines else "unknown error"
        self.status_bar.showMessage("Spectral deconvolution failed")
        # The Inspector disabled its controls for the rerun; give them back.
        if self._deconv_inspector is not None and self._deconv_inspector.isVisible():
            self._deconv_inspector.set_controls_enabled(True)
        QMessageBox.critical(
            self, "Deconvolution Error",
            f"Spectral deconvolution failed: {reason}\n\nThe full error is printed in the console.")

    def _refresh_current_peak_ms_display(self):
        """Re-display spectrum for the last-viewed peak (picks up deconvolved spectrum)."""
        if hasattr(self, '_last_ms_peak_index') and self._last_ms_peak_index is not None:
            self.on_peak_spectrum_requested(self._last_ms_peak_index)

    def _on_inspect_requested(self):
        """Open (or bring to front) the spectral deconvolution inspector dialog."""
        if not getattr(self, 'integrated_peaks', None):
            return
        if not getattr(self.data_handler, 'current_directory_path', None):
            return

        ms_path = self._get_ms_data_path()
        if not ms_path:
            self.status_bar.showMessage("Cannot open inspector: no MS data path available")
            return

        peak_index = self._last_ms_peak_index or 0

        if self._deconv_inspector is not None and self._deconv_inspector.isVisible():
            self._deconv_inspector.navigate_to_peak(peak_index)
            self._deconv_inspector.raise_()
            self._deconv_inspector.activateWindow()
            return

        from ui.dialogs.spectral_deconv_inspector import SpectralDeconvInspectorDialog
        deconv_params, grouping_params = self._get_spectral_deconv_params()

        self._deconv_inspector = SpectralDeconvInspectorDialog(
            peaks=self.integrated_peaks,
            ms_data_path=ms_path,
            deconv_params=deconv_params,
            grouping_params=grouping_params,
            initial_peak_index=peak_index,
            initial_offset_min=self.data_handler.ms_time_offset,
            fid_time=getattr(self, 'current_x', None),
            fid_signal=getattr(self, 'current_y', None),
            tic_time=(self.plot_frame.tic_data or {}).get('x') if getattr(self.plot_frame, 'tic_data', None) else None,
            tic_signal=(self.plot_frame.tic_data or {}).get('y') if getattr(self.plot_frame, 'tic_data', None) else None,
            parent=self,
        )
        self._deconv_inspector.rerun_requested.connect(self._on_inspector_rerun_requested)
        self._deconv_inspector.cluster_search_requested.connect(self._on_cluster_search_requested)
        self._deconv_inspector.apply_offset_requested.connect(
            self._on_inspector_apply_offset_requested
        )
        self._deconv_inspector.apply_offset_to_folder_requested.connect(
            self._on_inspector_apply_offset_to_folder_requested
        )
        self._deconv_inspector.show()

    def _on_inspector_rerun_requested(self, deconv_params, grouping_params):
        """Dispatch a full spectral deconvolution run with parameters from the inspector."""
        if not getattr(self, 'integrated_peaks', None):
            return
        if not getattr(self.data_handler, 'current_directory_path', None):
            return

        if self._deconv_inspector:
            self._deconv_inspector.set_controls_enabled(False)

        from logic.spectral_deconv_worker import SpectralDeconvWorker

        worker = SpectralDeconvWorker(
            peaks=self.integrated_peaks,
            ms_data_path=self._get_ms_data_path(),
            deconv_params=deconv_params,
            grouping_params=grouping_params,
            ms_time_offset=self.data_handler.ms_time_offset,
        )

        progress_dialog = QProgressDialog(
            "Running spectral deconvolution...", "Cancel", 0, 100, self
        )
        progress_dialog.setWindowTitle("Spectral Deconvolution")
        progress_dialog.setWindowModality(Qt.WindowModal)
        progress_dialog.setMinimumDuration(0)
        progress_dialog.canceled.connect(lambda: setattr(worker, 'cancelled', True))

        worker.signals.progress.connect(
            lambda pct: (progress_dialog.setValue(pct),
                         self.status_bar.showMessage(f"Spectral deconvolution: {pct}%"))
        )
        worker.signals.finished.connect(
            lambda: self._on_deconvolve_ms_finished(progress_dialog, cancelled=worker.stopped_early)
        )
        worker.signals.error.connect(
            lambda msg: self._on_deconvolve_ms_error(msg, progress_dialog)
        )

        QThreadPool.globalInstance().start(worker)

    def _on_inspector_apply_offset_requested(self, offset_min: float, source: str):
        """Persist a previewed MS time offset and rerun spectral deconvolution."""
        if not getattr(self.data_handler, 'current_directory_path', None):
            self.status_bar.showMessage("No file loaded; offset not applied.")
            return

        from logic.sidecar_offsets import DEFAULT_SIDECAR_PATH, save_offset

        # Save Offset saves the shown settings too, and reruns exactly what it saved. Save them
        # first: if that raises, the offset is neither persisted nor applied.
        if self._deconv_inspector is not None:
            deconv_params, grouping_params = self._deconv_inspector.save_shown_settings()
        else:
            deconv_params, grouping_params = self._get_spectral_deconv_params()

        data_path = str(self.data_handler.current_directory_path)
        save_offset(data_path, offset_min, source=source, sidecar_path=DEFAULT_SIDECAR_PATH)
        self.data_handler.ms_time_offset = offset_min

        if hasattr(self.plot_frame, 'set_ms_time_offset'):
            self.plot_frame.set_ms_time_offset(offset_min)

        if self._deconv_inspector is not None:
            self._deconv_inspector.close()

        self.status_bar.showMessage(
            f"MS offset applied: {offset_min:+.4f} min ({source}). "
            "Library search results may be stale — rerun if needed."
        )
        self._on_inspector_rerun_requested(deconv_params, grouping_params)

    def _on_inspector_apply_offset_to_folder_requested(
        self, offset_min: float, source: str
    ):
        """Open BatchOffsetDialog and persist offset to selected sibling .D files."""
        from PySide6.QtWidgets import QDialog, QMessageBox
        from ui.dialogs.batch_offset_dialog import BatchOffsetDialog
        from logic.sidecar_offsets import (
            DEFAULT_SIDECAR_PATH, save_offsets_batch, load_offsets_for_paths,
        )

        current_path = getattr(self.data_handler, 'current_directory_path', None)
        if not current_path:
            self.status_bar.showMessage("No file loaded; offset not applied.")
            return

        siblings = list(self.data_handler.available_directories)
        if len(siblings) <= 1:
            QMessageBox.information(
                self, "No Sibling Files",
                "No sibling .D files found in this folder. "
                "Use Save Offset to set the offset for the current file only."
            )
            return

        existing = load_offsets_for_paths(
            siblings, sidecar_path=DEFAULT_SIDECAR_PATH
        )

        dialog = BatchOffsetDialog(
            offset_min=offset_min,
            siblings=siblings,
            current_path=str(current_path),
            existing_offsets=existing,
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return

        selected = dialog.selected_paths()
        try:
            save_offsets_batch(
                data_paths=selected,
                offset_min=offset_min,
                source=source,
                sidecar_path=DEFAULT_SIDECAR_PATH,
            )
        except OSError as e:
            QMessageBox.critical(self, "Sidecar Write Failed", str(e))
            return

        # Delegate to existing single-file flow for current-file state updates
        # (data_handler.ms_time_offset, plot_frame, rerun deconv, inspector close).
        # The current file's sidecar entry is re-written here — harmless redundant
        # write; saves restructuring the existing flow.
        self._on_inspector_apply_offset_requested(offset_min, source)

        # Override the status bar message set by the inner method so the
        # sibling count is the last word the user sees.
        siblings_count = len(selected) - 1  # exclude current
        self.status_bar.showMessage(
            f"Offset {offset_min:+.4f} min applied to "
            f"{os.path.basename(str(current_path))} + {siblings_count} sibling files. "
            "Library search results may be stale — rerun if needed."
        )
        print(
            f"[BatchOffset] Applied {offset_min:+.4f} min to {len(selected)} files "
            f"in {os.path.dirname(str(current_path))}"
        )

    def _on_cluster_search_requested(self, spectrum_dict: dict, rt: float):
        """Run MS library search for a deconvolved cluster spectrum.

        Called when user clicks a cluster in the inspector scatter plot.
        Uses MSFrame's ms_toolkit and search settings, then routes results
        back to the inspector's inline results panel.
        """
        if (getattr(self.ms_frame, 'ms_toolkit', None) is None
                or not self.ms_frame.library_loaded):
            from PySide6.QtWidgets import QMessageBox
            # Replace the Inspector's "searching the library…" before the warning opens.
            if self._deconv_inspector:
                self._deconv_inspector.show_status(
                    "Load an MS library on the MS tab to search groups.")
            QMessageBox.warning(
                self,
                "MS Library Not Loaded",
                "The MS library must be loaded before searching.\n"
                "Go to the MS tab and load a library first.",
            )
            return

        query = [(float(mz), float(intensity))
                 for mz, intensity in spectrum_dict.items()]

        if not query:
            if self._deconv_inspector:
                self._deconv_inspector.show_search_results([], rt)
            return

        options = self.ms_frame.search_options
        toolkit = self.ms_frame.ms_toolkit

        # Sync m/z shift from MS tab before searching
        try:
            mz_shift = int(self.ms_frame.mz_shift_entry.text() or 0)
            toolkit.mz_shift = mz_shift
        except (ValueError, AttributeError):
            pass

        try:
            if options.get('search_method') == 'w2v':
                results = toolkit.search_w2v(
                    query,
                    top_n=options.get('top_n', 5),
                    intensity_power=options.get('intensity_power', 0.6),
                    top_k_clusters=options.get('top_k_clusters', 10),
                )
            elif options.get('search_method') == 'hybrid':
                results = toolkit.search_hybrid(
                    query,
                    method=options.get('hybrid_method', 'auto'),
                    top_n=options.get('top_n', 5),
                    intensity_power=options.get('intensity_power', 0.6),
                    weighting_scheme=options.get('weighting', DEFAULT_WEIGHTING),
                    composite=(options.get('similarity') == 'composite'),
                    unmatched_method=options.get('unmatched', 'keep_all'),
                    top_k_clusters=options.get('top_k_clusters', 10),
                )
            else:
                results = toolkit.search_vector(
                    query,
                    top_n=options.get('top_n', 5),
                    composite=(options.get('similarity') == 'composite'),
                    weighting_scheme=options.get('weighting', DEFAULT_WEIGHTING),
                    unmatched_method=options.get('unmatched', 'keep_all'),
                    top_k_clusters=options.get('top_k_clusters', 10),
                )
        except Exception as e:
            if self._deconv_inspector:
                self._deconv_inspector.show_search_results([], rt)
                self._deconv_inspector.show_status(f"Search error: {e}")
            return

        if self._deconv_inspector:
            self._deconv_inspector.show_search_results(results, rt)

    def run_quantitation_for_current_strategy(self):
        """Dispatch quantitation based on the current method's quant strategy.

        'rf_table' -> RF-table external-standard quant (quantitate_rf),
        'internal_standard' -> Polyarc + IS quant (_perform_quantitation),
        None -> no-op.
        """
        strategy = self.current_method.quant_strategy
        if strategy == "rf_table":
            self._perform_rf_quantitation()
        elif strategy == "internal_standard":
            self._perform_quantitation()
        # None -> no-op

    def _quantitate_rf(self, peaks):
        """RF-table quantitation of *peaks* in place, with the method's table and options."""
        import logic.rf_quantitation as rf_quant
        return rf_quant.quantitate_rf(
            peaks, self.current_method.rf_table,
            rf_unit=self.current_method.rf_unit,
            normalize=self.current_method.rf_normalize,
        )

    def _perform_rf_quantitation(self):
        """Run RF-table quantitation over integrated peaks and show the summary."""
        peaks = getattr(self, "integrated_peaks", None)
        if not peaks:
            return
        summary = self._quantitate_rf(peaks)
        self.quantitation_frame.update_rf_status(summary)
        if hasattr(self, "update_results_view"):
            self.update_results_view()

    def _perform_quantitation(self, silent: bool = False):
        """Perform quantitation using Polyarc + IS method (delegates to runner).

        Args:
            silent: When True, warnings (IS-not-found, zero-quantitated) are
                routed to the quantitation status panel instead of modal dialogs.
                Used by the auto-trigger after integration.
        """
        from logic.quantitation_runner import (
            InternalStandardSpec, SampleSpec, run_quantitation, lookup_compound_metadata,
        )
        from functools import partial

        # Get quantitation settings
        settings = self.quantitation_frame.get_settings()
        if not settings or not settings['enabled']:
            return

        # Validate IS compound name
        is_compound = settings['internal_standard'].get('compound')
        if not is_compound:
            QMessageBox.warning(self, "Quantitation Error",
                                "Internal standard compound name is required")
            return

        # Validate IS mol_C
        mol_C_IS = settings['internal_standard'].get('mol_C')
        if not mol_C_IS:
            QMessageBox.warning(self, "Quantitation Error",
                                "Could not calculate mol C of internal standard.\n\n"
                                "Check that all IS parameters are entered correctly.")
            return

        # Build typed inputs for the runner
        is_spec = InternalStandardSpec(
            compound_name=is_compound,
            volume_uL=settings['internal_standard']['volume_uL'],
            density_g_mL=settings['internal_standard']['density'],
            molecular_weight=settings['internal_standard']['MW'],
            formula=settings['internal_standard']['formula'],
        )
        sample_spec = SampleSpec(
            volume_uL=settings['sample'].get('volume_uL'),
            density_g_mL=settings['sample'].get('density'),
        )

        # Library-backed compound lookup (matches existing GUI behavior)
        ms_toolkit = getattr(self.ms_frame, 'ms_toolkit', None)
        compound_lookup = partial(lookup_compound_metadata, ms_toolkit)

        # Run the pure orchestrator
        summary = run_quantitation(
            peaks=self.integrated_peaks,
            internal_standard=is_spec,
            sample=sample_spec,
            compound_lookup=compound_lookup,
        )

        # Surface IS-not-found — modal popup when loud (transient notification),
        # plus a persistent banner in the status panel (both paths).
        # The banner ensures the panel doesn't keep showing stale RF/counts
        # from a previous successful run.
        if summary.internal_standard_peak_index < 0:
            if not silent:
                QMessageBox.warning(self, "Quantitation Error",
                                    f"Internal standard '{is_compound}' not found in detected peaks.\n\n"
                                    "Make sure the IS was detected and identified by MS search.")
            # Aborted-run banner (both paths). Escape is_compound — user-controlled text
            # rendered into rich-text HTML.
            from html import escape as _html_escape
            self.quantitation_frame.status_summary_label.setText(
                f"<b>⚠ Run aborted:</b><br>"
                f"Internal standard <b>'{_html_escape(is_compound)}'</b> not found in detected peaks.<br>"
                f"Make sure the IS was detected and identified."
            )
            self.quantitation_frame.skipped_list.setVisible(False)
            self.quantitation_frame.stale_label.setVisible(False)
            # Clear stale numerals from any prior successful run
            self.quantitation_frame.set_response_factor(None)
            self.quantitation_frame.set_carbon_balance(None)
            return

        # Surface zero-quantitated — modal popup when loud (transient), plus
        # update_status in both paths (structured counts ARE informative here:
        # the loop ran, peaks_skipped_no_metadata is populated).
        if summary.peaks_quantitated == 0:
            if not silent:
                QMessageBox.warning(self, "Quantitation Warning",
                                    "No peaks could be quantitated.\n\n"
                                    "This may be because formula/MW information is not available "
                                    "in the MS library.")
            self.quantitation_frame.update_status(summary)
            # Clear stale RF/CB from any prior successful run
            self.quantitation_frame.set_response_factor(None)
            self.quantitation_frame.set_carbon_balance(None)
            return

        # Display RF + carbon balance in the GUI
        if summary.response_factor is not None:
            self.quantitation_frame.set_response_factor(summary.response_factor)

        if summary.carbon_balance_percent is not None:
            self.quantitation_frame.set_carbon_balance(summary.carbon_balance_percent)

        # Update structured status panel (2026-06-22 spec)
        self.quantitation_frame.update_status(summary)

        # Console log (matches old print() statements for backward compatibility)
        print(f"\n=== Quantitation ===")
        print(f"Internal Standard: {is_compound}")
        print(f"Response Factor: {summary.response_factor:.2e}")
        if summary.sample_mass_mg is not None:
            print(f"Sample mass: {summary.sample_mass_mg:.4f} mg")
            print(f"Total analyte mass (excl IS): {summary.total_analyte_mass_mg:.4f} mg")
            print(f"Carbon balance: {summary.carbon_balance_percent:.1f}%")
        for w in summary.warnings:
            print(f"[quant] {w}")
        print(f"\nQuantitation complete: {summary.peaks_quantitated} analytes (+ 1 IS)\n")

        self.status_bar.showMessage(
            f"Quantitation complete: {summary.peaks_quantitated} analytes "
            "quantitated (excluding IS)"
        )

        # Overwrite results if requested (preserved from pre-refactor behavior)
        if settings.get('overwrite_results'):
            d_path = getattr(self.data_handler, 'current_directory_path', None)
            if d_path:
                # Export both JSON and CSV (force overwrite)
                export_result = self.export_manager.export_after_ms_search(
                    self.integrated_peaks, d_path, quantitation_settings=settings
                )
                if export_result.get('json'):
                    print("[Quantitation] JSON results overwritten.")
                if export_result.get('csv'):
                    print("[Quantitation] CSV results overwritten.")

    def _update_peak_match_in_results(self, peak_index, compound_name, match_score):
        """Update peak match in results table."""
        # Update the compound name and match score in results table
        if hasattr(self, 'results_table') and self.results_table:
            # Update the compound name and match score in the appropriate columns
            compound_col = 4  # Adjust based on your actual table structure
            score_col = 5     # Adjust based on your actual table structure

            # Set the values
            self.results_table.setItem(peak_index, compound_col, 
                                    QTableWidgetItem(compound_name))
            self.results_table.setItem(peak_index, score_col, 
                                    QTableWidgetItem(f"{match_score:.3f}"))

    def extract_spectrum_at_rt(self, retention_time):
        """Extract mass spectrum at the given retention time."""
        try:
            # Check if we have access to the data handler and data
            if not hasattr(self, 'data_handler') or not self.data_handler:
                return None
            
            # Get the current data directory
            current_dir = self.data_handler.current_directory_path
            if not current_dir:
                return None
            
            # Get TIC data
            tic_data = self.data_handler._get_tic_data(current_dir)
            if not tic_data or 'x' not in tic_data or 'y' not in tic_data:
                return None
            
            # Check if TIC data arrays are empty (THIS IS THE KEY FIX)
            if len(tic_data['x']) == 0 or len(tic_data['y']) == 0:
                print(f"Empty TIC data arrays for directory: {current_dir}")
                return None
            
            # Find the closest point in the TIC
            rt_index = np.argmin(np.abs(np.array(tic_data['x']) - retention_time))
            
            # Get MS data
            try:
                datadir = rb.read(current_dir)
                ms = datadir.get_file('data.ms')
                
                # Extract the spectrum at the given retention time
                spectrum = ms.data[rt_index, :].astype(float)
                
                # Get m/z values from the file's m/z axis (parsed by rainbow).
                # ms.ylabels is the actual axis of m/z bins stored in data.ms — on
                # instruments that scan a sub-range (e.g. low_mass=20) or store only
                # above-threshold m/z bins, this axis is sparse and non-contiguous,
                # so column index + 1 is the WRONG m/z label.
                mz_values = np.asarray(ms.ylabels)
                
               
                
                # Filter out low intensity values
                threshold = 0.01 * np.max(spectrum)
                mask = spectrum > threshold
                
                result = {
                    'rt': retention_time,
                    'mz': mz_values[mask],
                    'intensities': spectrum[mask]
                }
                
                return result
                
            except Exception as e:
                print(f"MS data extraction error: {str(e)}")
                return None
                
        except Exception as e:
            print(f"Error extracting spectrum: {str(e)}")
            return None

    def on_peaks_integrated(self, peaks):
        """Handle when peaks are integrated."""
        self.integrated_peaks = peaks
        times = baseline_break_times(self.parameters_frame.get_parameters())
        ms_range = self._baseline_ms_range
        if ms_range is not None:
            # As _build_baseline_segments uses them: a break at or before the MS start doesn't
            # split the baseline and one after the MS end is dropped, so neither splits a peak
            times = [t for t in times if ms_range[0] < t <= ms_range[1]]
        self._peak_warnings = breaks_inside_peaks_timed(peaks, times)
        self._push_segment_warnings()

        # Clear stale quantitation status — we're about to re-quantitate (or not)
        self.quantitation_frame.clear_status()

        # Update batch search button state based on peaks and library
        has_library = (hasattr(self.ms_frame, 'library_loaded') and
                       self.ms_frame.library_loaded)

        self.button_frame.batch_search_button.setEnabled(bool(peaks) and has_library)
        self.button_frame.deconvolve_ms_button.setEnabled(bool(peaks))

        # Auto-quantitate if RT matching + quantitation are both enabled.
        # This covers the RT-table-driven workflow where the user doesn't run
        # MS search at all (2026-06-22 RT-table workflow spec, Section 2).
        if (self.quantitation_frame.is_enabled() and
                self.rt_table_frame.is_enabled() and
                peaks):
            if self.current_method.quant_strategy == "rf_table":
                self._perform_rf_quantitation()
            else:
                self._perform_quantitation(silent=True)

        # Update other UI elements as needed
        self.update_results_view()

    # Export integration results to JSON file
    def export_results(self):
        """Export integration results to JSON file."""
        if not hasattr(self, 'integrated_peaks') or not self.integrated_peaks:
            QMessageBox.warning(self, "No Results", "No integrated peaks to export.")
            return
        
        # Get file path for saving
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Results", "", "JSON Files (*.json)"
        )
        
        if not file_path:
            return
        
        try:
            import json
            
            # Create dictionary of results
            peaks_data = []
            
            for peak in self.integrated_peaks:
                peak_data = {
                    'peak_number': peak.peak_number,
                    'retention_time': peak.retention_time,
                    'start_time': peak.start_time,
                    'end_time': peak.end_time,
                    'width': peak.width,
                    'area': peak.area
                }
                
                # Add compound info if available
                if peak.compound_name:
                    peak_data['compound_id'] = peak.compound_name
                    peak_data['match_score'] = peak.match_score
                    if peak.casno:
                        peak_data['casno'] = peak.casno
                
                peaks_data.append(peak_data)
            
            # Save to file
            with open(file_path, 'w') as f:
                json.dump({'peaks': peaks_data}, f, indent=2)
            
            self.status_bar.showMessage(f"Results exported to {file_path}")
            
        except Exception as e:
            QMessageBox.critical(self, "Export Error", f"Error exporting results: {str(e)}")

    def export_results_csv(self):
        """Export integration results to CSV via interactive file-save dialog."""
        if not hasattr(self, 'integrated_peaks') or not self.integrated_peaks:
            QMessageBox.warning(self, "No Results", "No integrated peaks to export.")
            return False

        filepath, _ = QFileDialog.getSaveFileName(
            self, "Save Results CSV", "", "CSV Files (*.csv);;All Files (*.*)"
        )
        if not filepath:
            return False

        from logic.csv_exporter import export_results_to_csv
        success = export_results_to_csv(self.integrated_peaks, filepath)
        if success:
            self.status_bar.showMessage(f"Results exported to {filepath}")
        else:
            QMessageBox.critical(self, "Export Error", "Error exporting results to CSV.")
        return success

    def update_results_view(self):
        """Update the results view with current peak information."""
        # Check if we have integration results to display
        if not hasattr(self, 'integrated_peaks') or not self.integrated_peaks:
            return
        
        # If we have a current results table, update it
        if hasattr(self, 'results_table') and self.results_table:
            # Clear the table first
            while self.results_table.rowCount() > 0:
                self.results_table.removeRow(0)
            
            # Populate with current data
            for i, peak in enumerate(self.integrated_peaks):
                self.results_table.insertRow(i)
                
                # Basic peak info
                self.results_table.setItem(i, 0, QTableWidgetItem(str(peak.peak_number)))
                self.results_table.setItem(i, 1, QTableWidgetItem(f"{peak.retention_time:.3f}"))
                self.results_table.setItem(i, 2, QTableWidgetItem(f"{peak.area:.0f}"))
                self.results_table.setItem(i, 3, QTableWidgetItem(f"{peak.width:.3f}"))
                
                # Add compound info if available - use notebook's field names
                compound_id = getattr(peak, 'Compound_ID', None) or getattr(peak, 'compound_id', None)
                if compound_id and "Unknown" not in str(compound_id):
                    self.results_table.setItem(i, 4, QTableWidgetItem(str(compound_id)))
                    if hasattr(peak, 'Qual') and peak.Qual is not None:
                                               self.results_table.setItem(i, 5, QTableWidgetItem(f"{peak.Qual:.4f}"))
        
        # Update any visualization that might depend on peak identifications
        if hasattr(self, 'plot_frame'):
            self.plot_frame.update_annotations()

    # Update the status_from_worker method to be robust
    @Slot(str)
    def update_status_from_worker(self, message):
        """Update status bar with a message from a worker thread."""
        # Use a single-shot timer to ensure this runs on the main thread
        QTimer.singleShot(0, lambda: self.status_bar.showMessage(message))

    def show_json_excel_converter(self):
        """Show the JSON ↔ Excel Converter dialog."""
        from util.json_to_xlsx import JsonToExcelConverter
        
        # Get the current directory if data is loaded
        initial_directory = None
        if hasattr(self, 'current_directory_path') and self.current_directory_path:
            initial_directory = os.path.dirname(self.current_directory_path)
        
        # Create and show the converter dialog
        converter_dialog = JsonToExcelConverter(parent=self, initial_directory=initial_directory)
        
        # Apply current theme to the dialog
        converter_dialog.setProperty("theme", self.current_theme)
        converter_dialog.setStyleSheet(self.styleSheet())
        
        # Show as modal dialog
        converter_dialog.exec()

    def show_batch_convert_dialog(self):
        """Show the batch Convert to .C dialog."""
        from ui.dialogs.batch_convert_dialog import BatchConvertDialog
        dialog = BatchConvertDialog(parent=self)
        dialog.setProperty("theme", self.current_theme)
        dialog.setStyleSheet(self.styleSheet())
        dialog.exec()

    def show_batch_extract_dialog(self):
        """Show the batch Extract from .C dialog."""
        from ui.dialogs.batch_convert_dialog import BatchExtractDialog
        dialog = BatchExtractDialog(parent=self)
        dialog.setProperty("theme", self.current_theme)
        dialog.setStyleSheet(self.styleSheet())
        dialog.exec()
    
    def show_batch_queue_dialog(self):
        """Show the batch job setup dialog before the progress dialog."""
        if self._refuse_batch_in_gcxgc_mode() or self._refuse_run_with_open_segment():
            return
        from ui.dialogs.batch_job_dialog import BatchJobDialog
        
        # Create and show the setup dialog first
        setup_dialog = BatchJobDialog(self)
        setup_dialog.start_batch.connect(self.start_batch_processing)
        
        # Show the dialog modally - will block until user configures and starts or cancels
        setup_dialog.exec()
    
    def start_batch_processing(self, directories, options):
        """Start batch processing with the selected directories and options."""
        if self._refuse_run_with_open_segment():
            return
        if not directories:
            self.status_bar.showMessage("No directories to process")
            return
        
        print(f"Starting batch processing with {len(directories)} directories")
        
        # Now show the progress dialog to monitor the process
        from ui.dialogs.batch_progress_dialog import BatchProgressDialog
        
        # Initialize with the directories from the setup dialog
        self.batch_dialog = BatchProgressDialog(self, directories)
        
        # Connect signals
        self.batch_dialog.cancelled.connect(self.on_batch_cancelled)
        self.batch_dialog.modify_queue.connect(self.on_batch_queue_modified)
        
        # Store options for use during processing
        self.batch_options = options
        self._gc12_records = {}
        self._batch_cancelled = False
        if options.get('detector_runs'):
            self._save_method_state_for_batch()
        
        # CRITICAL: Set the batch_directories property
        self.batch_directories = directories.copy()
        
        # Show the dialog
        self.batch_dialog.show()
        
        # Start processing the first directory
        print(f"Calling process_next_batch_directory with {len(self.batch_directories)} dirs")
        self.process_next_batch_directory()

    def on_batch_cancelled(self):
        """Handle batch processing cancellation."""
               # Set cancelled flag on any active workers
        if hasattr(self, 'current_batch_worker') and self.current_batch_worker:
            self.current_batch_worker.cancelled = True
        
        self._batch_cancelled = True

        # Clean up
        self.current_batch_directory = None
        self.batch_directories = []

    def on_batch_queue_modified(self, new_queue):
        """Handle modification of the batch queue."""
        self.batch_directories = new_queue
        
        # If we're not currently processing, start processing
        if not hasattr(self, 'current_batch_directory') or not self.current_batch_directory:
            self.process_next_batch_directory()

    def process_next_batch_directory(self):
        """Process the next directory in the batch queue."""
        # If we have no batch dialog or it's been closed, stop processing
        if not hasattr(self, 'batch_dialog') or not self.batch_dialog:
            print("No batch dialog - stopping processing")
            self._restore_method_state_after_batch()
            return
        
        # If no more directories, we're done
        if not hasattr(self, 'batch_directories') or not self.batch_directories:
            print("No more directories to process - completing")
            self._restore_method_state_after_batch()
            self._finish_gc12_workbook()
            self.batch_dialog.complete_processing()
            return
        
        # Get the next directory
        next_dir = self.batch_directories.pop(0)
        self.current_batch_directory = next_dir
        
        print(f"Processing next directory: {next_dir}")
        
        # Update status
        self.batch_dialog.update_directory_status(
            next_dir, 'processing', 0, "Starting processing..."
        )
        
        # Create the worker with this directory
        from logic.automation_worker import AutomationWorker
        worker = AutomationWorker(self, next_dir)
        
        # Connect the worker signals directly to update the UI
        # These are the key connections to fix the progress bar issue
        worker.signals.file_progress.connect(
            lambda filename, step, percent: self.batch_dialog.update_file_progress(next_dir, filename, step, percent)
        )
        
        worker.signals.log_message.connect(
            lambda msg: self.batch_dialog.add_log_message(f"[{os.path.basename(next_dir)}] {msg}")
        )
        
        worker.signals.finished.connect(
            lambda: self.on_batch_directory_completed(next_dir, True)
        )
        
        worker.signals.error.connect(
            lambda msg: self.on_batch_directory_error(next_dir, msg)
        )

        worker.signals.run_completed.connect(
            lambda c_path, detector, ok, msg:
                self._gc12_records.__setitem__((c_path, detector), (ok, msg))
        )
        
        # Store reference to the current worker
        self.current_batch_worker = worker
        
        # Start the worker
        print(f"Starting worker for directory: {next_dir}")
        QThreadPool.globalInstance().start(worker)
        
        # Update overall progress
        completed = len([d for d in self.batch_dialog.directory_status if 
                        self.batch_dialog.directory_status[d]['status'] in ['completed', 'failed', 'skipped']])
        total = len(self.batch_dialog.directory_status)
        self.batch_dialog.update_overall_progress(completed, total)

    def _finish_gc12_workbook(self):
        """Write the GC1&2 paired workbook once the queue has drained.

        Returns the log line, or None when no workbook was requested. Never
        raises: the per-channel JSONs are already on disk.
        """
        options = self.batch_options
        path = options.get('gc12_workbook')
        if not path:
            return None
        if self._batch_cancelled:
            line = "Batch cancelled - GC1&2 workbook not written"
            self.batch_dialog.add_log_message(line)
            return line
        try:
            from logic import gc12_workbook
            rows = options.get('gc12_rows', [])
            tags = options.get('directory_instruments', {})
            per_instrument = {}
            for instrument in ("GC1", "GC2"):
                detectors = [r['detector'] for r in rows if r['instrument'] == instrument]
                injections = []
                for folder, tag in tags.items():
                    if tag == instrument:
                        injections += gc12_workbook.collect_injections(
                            folder, instrument, detectors, self._gc12_records)
                per_instrument[instrument] = injections
            pairs = gc12_workbook.pair_injections(per_instrument["GC1"], per_instrument["GC2"])
            summary = gc12_workbook.write_paired_workbook(pairs, path)
            line = f"GC1&2 workbook written: {path} ({summary.message()})"
            self.batch_dialog.add_log_message(line)
            return line
        except Exception as e:
            line = f"ERROR writing GC1&2 workbook: {e}"
            self.batch_dialog.add_log_message(line)
            self.status_bar.showMessage(line)
            self._warn_workbook_failed(path, e)
            return line

    def _warn_workbook_failed(self, path, error):
        """Tell the user the workbook was not written (tests monkeypatch this)."""
        QMessageBox.warning(
            self, "GC1&2 Workbook",
            f"Could not write the GC1&2 workbook:\n{path}\n\n{error}\n\n"
            "The per-channel JSON results are saved.")

    def on_batch_directory_completed(self, directory, success):
        """Handle completion of a batch directory."""
        # Update status
        status = 'completed' if success else 'failed'
        details = "Processing completed successfully" if success else "Processing failed"
        
        # Log the completion status
        self.status_bar.showMessage(f"Directory {os.path.basename(directory)} {status}")
        
        # Update status in dialog
        self.batch_dialog.update_directory_status(
            directory, status, 100, details
        )
        
        # Clean up
        self.current_batch_directory = None
        self.current_batch_worker = None
        
        # Update overall progress
        completed = len([d for d in self.batch_dialog.directory_status if 
                        self.batch_dialog.directory_status[d]['status'] in ['completed', 'failed', 'skipped']])
        total = len(self.batch_dialog.directory_status)
        self.batch_dialog.update_overall_progress(completed, total)
        
        # Process next directory
        self.process_next_batch_directory()

    def on_batch_directory_error(self, directory, error):
        """Handle error in batch directory processing."""
        # Update status
        self.batch_dialog.update_directory_status(
            directory, 'failed', 0, f"Error: {error}", error
        )
        
        # Clean up
        self.current_batch_directory = None
        self.current_batch_worker = None
        
        # Update overall progress
        completed = len([d for d in self.batch_dialog.directory_status if 
                        self.batch_dialog.directory_status[d]['status'] in ['completed', 'failed', 'skipped']])
        total = len(self.batch_dialog.directories)
        self.batch_dialog.update_overall_progress(completed, total)
        
        # Process next directory
        self.process_next_batch_directory()

    def perform_ms_baseline_correction(self):
        """Apply baseline correction to all ion traces in the MS data."""
        # Check if we have MS data
        if not hasattr(self.data_handler, 'current_directory_path') or not self.data_handler.current_directory_path:
            QMessageBox.warning(self, "Error", "No data loaded")
            return
        
        try:
            # Get baseline parameters from the UI
            params = self.parameters_frame.get_parameters()
            baseline_params = params['baseline']
            
            # Debug info about baseline parameters
            print(f"MS Baseline correction with parameters: {baseline_params}")
            
            # Create progress dialog
            progress_dialog = QProgressDialog("Applying baseline correction to MS data...", "Cancel", 0, 100, self)
            progress_dialog.setWindowTitle("MS Baseline Correction")
            progress_dialog.setWindowModality(Qt.WindowModal)
            progress_dialog.setMinimumDuration(0)
            progress_dialog.setAutoClose(False)  # Don't auto close
            progress_dialog.setValue(0)
            progress_dialog.show()
            QApplication.processEvents()  # Ensure dialog appears
            
            # Use data handler method instead of direct access
            ms = self.data_handler.get_ms_data()
            ms_data = ms.data
            
            # Show dimensions debug info
            print(f"MS data shape: {ms_data.shape}")
            if ms_data.shape[1] == 0:
                QMessageBox.warning(self, "Error", "MS data has no m/z channels")
                progress_dialog.close()
                return
            
            # Import the worker
            from logic.ms_baseline_worker import MSBaselineCorrectionWorker
            
            # Create and configure worker
            worker = MSBaselineCorrectionWorker(ms_data, baseline_params)
            
            # Connect signals
            worker.signals.started.connect(lambda total: 
                self.status_bar.showMessage(f"Starting MS baseline correction for {total} m/z channels..."))
            
            worker.signals.progress.connect(lambda current, total: 
                self._update_ms_baseline_progress(current, total, progress_dialog))
            
            # Update finished signal connection to handle both arrays
            worker.signals.finished.connect(lambda corrected_ms, ms_baselines: 
                self._on_ms_baseline_correction_completed(ms, corrected_ms, ms_baselines, progress_dialog))
            
            worker.signals.error.connect(lambda msg: 
                self._on_ms_baseline_correction_error(msg, progress_dialog))
            
            worker.signals.log_message.connect(lambda msg: self.status_bar.showMessage(msg, 3000))
            
            # Connect cancel button
            progress_dialog.canceled.connect(lambda: setattr(worker, 'cancelled', True))
            
            # Start worker
            QThreadPool.globalInstance().start(worker)
            
        except Exception as e:
            traceback_str = traceback.format_exc()
            error_msg = f"Failed to start MS baseline correction: {str(e)}\n\n{traceback_str}"
            print(error_msg)
            QMessageBox.critical(self, "Error", error_msg)

    def _update_ms_baseline_progress(self, current, total, dialog):
        """Update MS baseline correction progress with additional logging."""
        try:
            progress_percent = int(current * 100 / total)
            dialog.setValue(progress_percent)
            
            # Only log at intervals to avoid console spam
            if current % 100 == 0 or current == total:
                print(f"MS Baseline progress: {current}/{total} ({progress_percent}%)")
            
            # Keep UI responsive
            QApplication.processEvents()
        except Exception as e:
            print(f"Error updating progress: {str(e)}")

    def _on_ms_baseline_correction_completed(self, ms_object, corrected_data, ms_baselines, dialog):
        """Handle completion of MS baseline correction."""
        dialog.close()
        
        try:
            # Store the corrected MS data and baselines as attributes of the app
            self.original_ms_data = ms_object.data.copy()
            self.corrected_ms_data = corrected_data
            self.ms_baselines = ms_baselines
            
            # Calculate corrected and uncorrected TIC
            self.original_tic_data = {
                'x': ms_object.xlabels.copy(),
                'y': np.sum(self.original_ms_data, axis=1)
            }
            
            self.corrected_tic_data = {
                'x': ms_object.xlabels.copy(),
                'y': np.sum(self.corrected_ms_data, axis=1)
            }
            
            self.tic_baseline = {
                'x': ms_object.xlabels.copy(),
                'y': np.sum(ms_baselines, axis=1)
            }
            
            # Set a flag to indicate we have corrected data
            self.has_corrected_ms_data = True
            
            # Update status
            self.status_bar.showMessage("MS baseline correction completed. Use the MS options to toggle corrected data.")
            
            # Add a toggle checkbox to the parameters frame's baseline section.
            # ParametersFrame clears the attribute when it rebuilds its controls
            # (the checkbox is deleted with the old section), so create it again then.
            if getattr(self.parameters_frame, 'use_corrected_ms_data_check', None) is None:
                check = QCheckBox("Use Baseline-Corrected MS Data")
                check.setChecked(True)
                check.setToolTip("Toggle between original and baseline-corrected MS data")
                self.parameters_frame.section_groups['baseline'].layout().addRow(check)
                self.parameters_frame.use_corrected_ms_data_check = check

                # Connect signal to update function
                check.toggled.connect(self._toggle_corrected_ms_data)
                self._apply_ms_visibility(self._has_ms_data)
            else:
                # Just make sure it's visible and checked
                self.parameters_frame.use_corrected_ms_data_check.setVisible(True)
                self.parameters_frame.use_corrected_ms_data_check.setChecked(True)
            
            # Ask if user wants to apply the corrected data now
            reply = QMessageBox.question(self, "Apply Corrected Data", 
                "MS baseline correction completed. Would you like to use the corrected data now?",
                QMessageBox.Yes | QMessageBox.No)
            
            if reply == QMessageBox.Yes:
                # Apply corrected data and refresh the view
                self._toggle_corrected_ms_data(True)
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Error applying corrected MS data: {str(e)}")

    def _toggle_corrected_ms_data(self, use_corrected):
        """Toggle between original and corrected MS data."""
        if not hasattr(self, 'has_corrected_ms_data') or not self.has_corrected_ms_data:
            print("No corrected MS data available")
            return
        
        try:
            # Use data handler method instead of direct access
            ms = self.data_handler.get_ms_data()
            
            if use_corrected:
                # Replace with corrected data
                print(f"Applying corrected MS data with shape {self.corrected_ms_data.shape}")
                ms.data = self.corrected_ms_data.copy()
                self.status_bar.showMessage("Using baseline-corrected MS data")
                
                # Update the TIC display - show both TIC and baseline
                if hasattr(self, 'corrected_tic_data') and hasattr(self.plot_frame, 'plot_tic'):
                    self.plot_frame.plot_tic(
                        self.corrected_tic_data['x'],
                        self.corrected_tic_data['y'],
                        show_baseline=True,
                        baseline_x=self.tic_baseline['x'],
                        baseline_y=self.tic_baseline['y']
                    )
            else:
                # Restore original data
                print(f"Restoring original MS data with shape {self.original_ms_data.shape}")
                ms.data = self.original_ms_data.copy()
                self.status_bar.showMessage("Using original MS data")
                
                # Also restore original TIC display without baseline
                if hasattr(self, 'original_tic_data') and hasattr(self.plot_frame, 'plot_tic'):
                    self.plot_frame.plot_tic(
                        self.original_tic_data['x'],
                        self.original_tic_data['y']
                    )
    
        except Exception as e:
            error_msg = f"Error toggling MS data: {str(e)}"
            self.status_bar.showMessage(error_msg)
            print(f"Error toggling MS data: {str(e)}")
    
    def show_export_settings_dialog(self):
        """Show the export settings dialog."""
        dialog = ExportSettingsDialog(self)
        dialog.exec()
    
    def show_scaling_factors_dialog(self):
        """Show the scaling factors configuration dialog."""
        dialog = ScalingFactorsDialog(self)
        dialog.factors_changed.connect(self._on_scaling_factors_changed)
        dialog.exec()
    
    def _on_scaling_factors_changed(self, signal_factor, area_factor):
        """Scaling changed via the dialog. The method is the source of truth:
        write the values in, mark the document dirty, and keep self.* / the data
        handler in sync. A value of 0 is coerced to 1 (0 does not disable scaling).
        Storing 1.0 as None means 'no scaling'."""
        if signal_factor == 0.0:
            QMessageBox.warning(self, "Scaling Factor",
                                "A signal factor of 0 does not disable scaling. "
                                "Using 1 (no change).")
            signal_factor = 1.0
        if area_factor == 0.0:
            QMessageBox.warning(self, "Scaling Factor",
                                "An area factor of 0 does not disable scaling. "
                                "Using 1 (no change).")
            area_factor = 1.0

        self.signal_factor = signal_factor
        self.area_factor = area_factor
        self.data_handler.signal_factor = signal_factor

        self.current_method.signal_factor = None if signal_factor == 1.0 else signal_factor
        self.current_method.area_factor = None if area_factor == 1.0 else area_factor
        self._mark_dirty(True)

        # Reload current file so the new signal_factor takes effect immediately,
        # on the channel it shows (a .C load with no detector auto-detects the default).
        if hasattr(self, 'current_directory_path') and self.current_directory_path:
            self.on_file_selected(self.current_directory_path, detector=self._open_channel())

    def show_parameter_visibility_dialog(self):
        """Show dialog to configure which parameter sections are visible."""
        from ui.dialogs.parameter_visibility_dialog import (
            ParameterVisibilityDialog, load_visibility_settings, save_visibility_settings
        )
        current = load_visibility_settings()
        dialog = ParameterVisibilityDialog(current, self)
        if dialog.exec() == QDialog.Accepted:
            vis = dialog.get_visibility()
            save_visibility_settings(vis)
            self.parameters_frame.set_section_visibility(vis)
