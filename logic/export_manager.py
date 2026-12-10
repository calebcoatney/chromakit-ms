"""
Centralized Export Manager for handling both JSON and CSV exports.

This module provides a unified interface for managing automatic exports
based on user settings and ensures consistency between JSON and CSV exports.
"""

import os
from PySide6.QtCore import QSettings
from typing import List, Any, Optional


def ms_search_provenance(ms_frame) -> Optional[dict]:
    """Record of the library and settings behind an MS search, or None if no library is loaded.

    Files are recorded by name, without their directories: paths carry user names into shared results.
    """
    loaded = getattr(ms_frame, 'loaded_library', None)
    if not loaded:
        return None
    return {**{k: os.path.basename(v) if v else v for k, v in loaded.items()},
            'options': dict(getattr(ms_frame, 'search_options', None) or {}),
            'mz_shift': getattr(getattr(ms_frame, 'ms_toolkit', None), 'mz_shift', 0)}


class ExportManager:
    """Centralized manager for handling automatic exports with user settings."""
    
    def __init__(self, app_instance=None):
        """Initialize the export manager.
        
        Args:
            app_instance: Reference to the main application instance
        """
        self.app = app_instance
        self.settings = QSettings("CalebCoatney", "ChromaKit")
        
    def current_method_record(self) -> Optional[dict]:
        """method_provenance() of the method in effect: a batch row's method file while a
        batch applies one, else the file the user loaded or saved."""
        method = getattr(self.app, 'current_method', None)
        if method is None:
            return None
        from logic.json_exporter import method_provenance
        path = (getattr(self.app, '_batch_method_path', None)
                or getattr(self.app, 'current_method_path', None))
        return method_provenance(method, path)

    def should_export_json(self, trigger_type: str) -> bool:
        """Check if JSON export should be triggered for the given event type.
        
        Args:
            trigger_type: One of 'integration', 'ms_search', 'assignment', 'batch'
            
        Returns:
            bool: True if JSON export should happen
        """
        # Check if JSON format is enabled at all
        if not self.settings.value("export/json_enabled", True, type=bool):
            return False
            
        # Check trigger-specific settings
        if trigger_type == 'integration':
            return self.settings.value("export/after_integration", True, type=bool)
        elif trigger_type == 'ms_search':
            return self.settings.value("export/after_ms_search", True, type=bool)
        elif trigger_type == 'assignment':
            return self.settings.value("export/after_assignment", True, type=bool)
        elif trigger_type == 'batch':
            return self.settings.value("export/during_batch", True, type=bool)
        return True
        
    def should_export_csv(self, trigger_type: str) -> bool:
        """Check if CSV export should be triggered for the given event type.
        
        Args:
            trigger_type: One of 'integration', 'ms_search', 'assignment', 'batch'
            
        Returns:
            bool: True if CSV export should happen
        """
        # Check if CSV format is enabled at all
        if not self.settings.value("export/csv_enabled", True, type=bool):
            return False
            
        # Check trigger-specific settings (different defaults to maintain current behavior)
        if trigger_type == 'integration':
            return self.settings.value("export/after_integration", False, type=bool)  # Default: OFF
        elif trigger_type == 'ms_search':
            return self.settings.value("export/after_ms_search", True, type=bool)    # Default: ON
        elif trigger_type == 'assignment':
            return self.settings.value("export/after_assignment", False, type=bool)  # Default: OFF
        elif trigger_type == 'batch':
            return self.settings.value("export/during_batch", True, type=bool)       # Default: ON
        return False
        
    def export_results(self, peaks: List[Any], d_path: str, trigger_type: str,
                      detector: Optional[str] = None, is_update: bool = False,
                      quantitation_settings: Optional[dict] = None,
                      processing_params: Optional[dict] = None) -> dict:
        """Export results in the configured formats based on trigger type and settings.

        Args:
            peaks: List of Peak objects
            d_path: Path to the .D directory
            trigger_type: Type of trigger ('integration', 'ms_search', 'assignment', 'batch')
            detector: Detector name (if None, will get from app.data_handler)
            is_update: True if this is an update to existing results, False for new export
            quantitation_settings: Optional quantitation settings to include in export
            processing_params: Optional processing parameters to include in JSON metadata

        Returns:
            dict: Status of exports {'json': bool, 'csv': bool, 'messages': list}
        """
        result = {'json': False, 'csv': False, 'messages': []}

        # Get processing params from app if not provided
        if processing_params is None and self.app and hasattr(self.app, 'parameters_frame'):
            try:
                processing_params = self.app.parameters_frame.get_parameters()
            except Exception:
                pass

        # Get scaling factors from app
        scaling_factors = None
        if self.app:
            sf = {}
            if hasattr(self.app, 'signal_factor'):
                sf['signal_factor'] = self.app.signal_factor
            if hasattr(self.app, 'area_factor'):
                sf['area_factor'] = self.app.area_factor
            if sf:
                scaling_factors = sf

        # RF-table quantitation: record what the amount is (its unit) and whether
        # it was normalized, so exports can label it. Nothing else passes settings.
        if quantitation_settings is None and self.app is not None:
            quantitation_settings = _rf_quant_block(self.app)

        # Get detector name if not provided
        if detector is None and self.app and hasattr(self.app, 'data_handler'):
            detector = getattr(self.app.data_handler, 'current_detector', 'Unknown')
        elif detector is None:
            detector = 'Unknown'

        ms_time_offset = 0.0
        ms_time_offset_source = None
        if self.app and hasattr(self.app, 'data_handler'):
            ms_time_offset = float(getattr(self.app.data_handler, 'ms_time_offset', 0.0))
            try:
                from logic.sidecar_offsets import DEFAULT_SIDECAR_PATH, load_offset
                data_path = getattr(self.app.data_handler, 'current_directory_path', None)
                if data_path:
                    entry = load_offset(str(data_path), sidecar_path=DEFAULT_SIDECAR_PATH)
                    ms_time_offset_source = entry.source if entry else None
            except Exception:
                ms_time_offset_source = None

        # Export JSON if enabled for this trigger
        if self.should_export_json(trigger_type):
            try:
                if is_update:
                    # Updates keep the method record from integration: the method governs
                    # integration, and the user may have loaded another since.
                    from logic.json_exporter import update_json_with_ms_search_results
                    ms_search = None
                    if trigger_type == 'ms_search' and hasattr(self.app, 'ms_frame'):
                        ms_search = ms_search_provenance(self.app.ms_frame)
                    success = update_json_with_ms_search_results(
                        peaks, d_path, detector, quantitation_settings, processing_params,
                        scaling_factors, ms_time_offset, ms_time_offset_source,
                        ms_search=ms_search,
                    )
                else:
                    from logic.json_exporter import export_integration_results_to_json
                    success = export_integration_results_to_json(
                        peaks, d_path, detector, quantitation_settings, processing_params,
                        scaling_factors, ms_time_offset, ms_time_offset_source,
                        chromakit_method=self.current_method_record(),
                    )
                
                result['json'] = success
                if success:
                    result['messages'].append(f"JSON exported successfully")
                else:
                    result['messages'].append(f"JSON export failed")
            except Exception as e:
                result['messages'].append(f"JSON export error: {str(e)}")
        else:
            result['messages'].append(f"JSON export disabled for {trigger_type}")
        
        # Export CSV if enabled for this trigger
        if self.should_export_csv(trigger_type):
            try:
                from logic.csv_exporter import export_results_to_csv
                if d_path.endswith('.C'):
                    results_dir = os.path.join(d_path, "results")
                    os.makedirs(results_dir, exist_ok=True)
                    csv_filename = os.path.join(results_dir, "RESULTS.CSV")
                else:
                    csv_filename = os.path.join(d_path, "RESULTS.CSV")
                success = export_results_to_csv(peaks, csv_filename)
                result['csv'] = success
                if success:
                    result['messages'].append(f"CSV exported to RESULTS.CSV")
                else:
                    result['messages'].append(f"CSV export failed")
            except Exception as e:
                result['messages'].append(f"CSV export error: {str(e)}")
        else:
            result['messages'].append(f"CSV export disabled for {trigger_type}")
        
        return result
    
    def export_after_integration(self, peaks: List[Any], d_path: str, detector: str = None, 
                                quantitation_settings: dict = None) -> dict:
        """Export results after peak integration."""
        return self.export_results(peaks, d_path, 'integration', detector, is_update=False, 
                                  quantitation_settings=quantitation_settings)
    
    def export_after_ms_search(self, peaks: List[Any], d_path: str, detector: str = None,
                              quantitation_settings: dict = None) -> dict:
        """Export results after MS library search."""
        return self.export_results(peaks, d_path, 'ms_search', detector, is_update=True,
                                  quantitation_settings=quantitation_settings)
    
    def export_after_assignment(self, peaks: List[Any], d_path: str, detector: str = None,
                               quantitation_settings: dict = None) -> dict:
        """Export results after manual peak assignment."""
        return self.export_results(peaks, d_path, 'assignment', detector, is_update=True,
                                  quantitation_settings=quantitation_settings)
    
    def export_during_batch(self, peaks: List[Any], d_path: str, detector: str = None,
                           quantitation_settings: dict = None) -> dict:
        """Export results during batch processing."""
        return self.export_results(peaks, d_path, 'batch', detector, is_update=False,
                                  quantitation_settings=quantitation_settings)
    
    def get_export_summary(self) -> str:
        """Get a summary of current export settings.
        
        Returns:
            str: Human-readable summary of export settings
        """
        json_triggers = []
        csv_triggers = []
        
        triggers = ['integration', 'ms_search', 'assignment', 'batch']
        trigger_names = ['Integration', 'MS Search', 'Manual Assignment', 'Batch Processing']
        
        for trigger, name in zip(triggers, trigger_names):
            if self.should_export_json(trigger):
                json_triggers.append(name)
            if self.should_export_csv(trigger):
                csv_triggers.append(name)
        
        summary = []
        if json_triggers:
            summary.append(f"JSON: {', '.join(json_triggers)}")
        if csv_triggers:
            summary.append(f"CSV: {', '.join(csv_triggers)}")
            
        return "; ".join(summary) if summary else "No automatic exports enabled"


def _rf_quant_block(app) -> Optional[dict]:
    """The RF-table quantitation the app's current method applied, or None."""
    method = getattr(app, "current_method", None)
    frame = getattr(app, "quantitation_frame", None)
    if method is None or method.quant_strategy != "rf_table" or frame is None or not frame.is_enabled():
        return None
    from logic.rf_quantitation import RF_UNITS
    return {
        "strategy": "rf_table",
        "rf_unit": method.rf_unit,
        "amount_unit": RF_UNITS.get(method.rf_unit),   # e.g. "mol%"; None when unspecified
        "normalized": method.rf_normalize,
    }
