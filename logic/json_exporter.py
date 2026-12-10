"""
JSON export functionality for integration results.

This module provides functions to automatically export integration results
to JSON format, including metadata scraped from the .D directory using
the rainbow API.
"""

import os
import json
import hashlib
import datetime
import rainbow as rb
import numpy as np
from typing import Dict, List, Any, Optional


def scrape_metadata_from_d_directory(d_path: str, detector: str = "FID1A") -> Dict[str, Any]:
    """
    Scrape metadata from an Agilent .D directory using the rainbow API.
    
    Args:
        d_path: Path to the .D directory
        detector: Detector name (usually auto-detected, fallback "FID1A")
        
    Returns:
        Dictionary containing metadata fields
    """
    try:
        # Read the .D directory with rainbow
        data_dir = rb.read(d_path)
        
        # Extract basic metadata
        sample_id = getattr(data_dir, 'name', os.path.basename(d_path))
        
        # Try to get detector-specific metadata
        try:
            # Get the detector file (e.g., FID1A.ch)
            detector_files = [f for f in data_dir.datafiles if f.name.startswith(detector)]
            if detector_files:
                detector_file = detector_files[0]
                detector_metadata = detector_file.metadata
                
                # Extract metadata from detector file
                timestamp = detector_metadata.get('date', data_dir.metadata.get('date', 
                    datetime.datetime.now().strftime("%d %b %y  %I:%M %p")))
                method = detector_metadata.get('method', data_dir.metadata.get('method', 'Unknown'))
                notebook = detector_metadata.get('notebook', data_dir.metadata.get('notebook', sample_id))
                
            else:
                # Fallback to directory metadata
                timestamp = data_dir.metadata.get('date', datetime.datetime.now().strftime("%d %b %y  %I:%M %p"))
                method = data_dir.metadata.get('method', 'Unknown')
                notebook = data_dir.metadata.get('notebook', sample_id)
                
        except Exception as e:
            print(f"Warning: Could not get detector-specific metadata: {e}")
            # Fallback to directory metadata
            timestamp = data_dir.metadata.get('date', datetime.datetime.now().strftime("%d %b %y  %I:%M %p"))
            method = data_dir.metadata.get('method', 'Unknown')
            notebook = data_dir.metadata.get('notebook', sample_id)
        
        # Clean up method name if it contains .M extension
        if method and '.M' in method:
            method = method.split('.M')[0]
        
        # Construct signal path
        signal = f"Signal: {notebook}\\{detector}.ch"
        
        return {
            'sample_id': sample_id,
            'timestamp': timestamp,
            'method': method,
            'detector': detector,
            'signal': signal,
            'notebook': notebook
        }
        
    except Exception as e:
        print(f"Error scraping metadata from {d_path}: {e}")
        # Return fallback metadata
        sample_id = os.path.basename(d_path)
        return {
            'sample_id': sample_id,
            'timestamp': datetime.datetime.now().strftime("%d %b %y  %I:%M %p"),
            'method': 'Unknown',
            'detector': detector,
            'signal': f"Signal: {sample_id}\\{detector}.ch",
            'notebook': sample_id
        }


def _build_processing_metadata(processing_params: Optional[Dict],
                               scaling_factors: Optional[Dict] = None) -> Optional[Dict]:
    """Build a serialisable record of the processing parameters.

    Records every configurable parameter for full reproducibility.
    """
    if not processing_params:
        return None

    meta: Dict[str, Any] = {}

    # --- Smoothing ---
    sm = processing_params.get('smoothing', {})
    sm_info: Dict[str, Any] = {'enabled': sm.get('enabled', False)}
    if sm.get('enabled'):
        sm_info['method'] = sm.get('method', 'whittaker')
        sm_info['median_prefilter'] = sm.get('median_enabled', False)
        if sm.get('median_enabled'):
            sm_info['median_kernel'] = sm.get('median_kernel')
        if sm.get('method') == 'whittaker':
            sm_info['lambda'] = sm.get('lambda')
            sm_info['diff_order'] = sm.get('diff_order')
        elif sm.get('method') == 'savgol':
            sm_info['savgol_window'] = sm.get('savgol_window')
            sm_info['savgol_polyorder'] = sm.get('savgol_polyorder')
    meta['smoothing'] = sm_info

    # --- Baseline ---
    bl = processing_params.get('baseline', {})
    bl_info: Dict[str, Any] = {
        'method': bl.get('method', 'arpls'),
        'lambda': bl.get('lambda'),
        'asymmetry': bl.get('asymmetry'),
        'baseline_offset': bl.get('baseline_offset', 0.0),
    }
    if bl.get('method') == 'fastchrom':
        fc = bl.get('fastchrom', {})
        bl_info['fastchrom_half_window'] = fc.get('half_window')
        bl_info['fastchrom_smooth_half_window'] = fc.get('smooth_half_window')
    break_points = bl.get('break_points', [])
    if break_points:
        bl_info['break_points'] = break_points
    meta['baseline'] = bl_info

    # --- Peak detection ---
    pk = processing_params.get('peaks', {})
    pk_info: Dict[str, Any] = {
        'enabled': pk.get('enabled', False),
    }
    if pk.get('enabled'):
        pk_info['mode'] = pk.get('mode', 'classical')
        pk_info['min_prominence'] = pk.get('min_prominence')
        pk_info['min_height'] = pk.get('min_height')
        pk_info['min_width'] = pk.get('min_width')
        range_filters = pk.get('range_filters', [])
        if range_filters:
            pk_info['range_filters'] = range_filters
    windows = processing_params.get('peak_windows')
    if windows:
        pk_info['peak_windows'] = windows
        pk_info['outside_windows'] = processing_params.get('outside_windows', 'ignore')
    meta['peak_detection'] = pk_info

    # --- Deconvolution (when mode == deconvolution) ---
    if pk.get('mode') == 'deconvolution':
        dc = processing_params.get('deconvolution', {})
        dc_info: Dict[str, Any] = {
            'splitting_method': dc.get('splitting_method', 'geometric'),
            'heatmap_threshold': dc.get('heatmap_threshold'),
            'pre_fit_signal_threshold': dc.get('pre_fit_signal_threshold'),
            'min_area_frac': dc.get('min_area_frac'),
            'valley_threshold_frac': dc.get('valley_threshold_frac'),
        }
        windows = dc.get('windows', [])
        if windows:
            dc_info['windows'] = windows
        method = dc.get('splitting_method', 'geometric')
        if method == 'emg':
            dc_info['mu_bound_factor'] = dc.get('mu_bound_factor')
            dc_info['fat_threshold_frac'] = dc.get('fat_threshold_frac')
            dc_info['dedup_sigma_factor'] = dc.get('dedup_sigma_factor')
        else:
            dc_info['dedup_rt_tolerance'] = dc.get('dedup_rt_tolerance')
        meta['deconvolution'] = dc_info

    # --- Negative peaks ---
    np_params = processing_params.get('negative_peaks', {})
    np_info: Dict[str, Any] = {'enabled': np_params.get('enabled', False)}
    if np_params.get('enabled'):
        np_info['min_prominence'] = np_params.get('min_prominence')
    meta['negative_peaks'] = np_info

    # --- Shoulder detection ---
    sh = processing_params.get('shoulders', {})
    sh_info: Dict[str, Any] = {'enabled': sh.get('enabled', False)}
    if sh.get('enabled'):
        sh_info['sensitivity'] = sh.get('sensitivity')
    meta['shoulders'] = sh_info

    # --- Integration / grouping ---
    ig = processing_params.get('integration', {})
    peak_groups = ig.get('peak_groups', [])
    if peak_groups:
        meta['integration'] = {'peak_groups': peak_groups}

    # --- Scaling factors (passed separately from app state) ---
    if scaling_factors:
        meta['scaling'] = scaling_factors

    # Strip None values for cleanliness
    def _strip_none(d):
        return {k: (_strip_none(v) if isinstance(v, dict) else v)
                for k, v in d.items() if v is not None}
    return _strip_none(meta) or None


def method_provenance(method: Any, path: Optional[str] = None) -> Dict[str, Any]:
    """Identify the method that produced a result, for the results JSON.

    ``sha256`` hashes the method's settings that differ from their defaults (not
    the file bytes, and not ``name``, ``version`` or ``created_at``, which are
    metadata; ``name`` is recorded beside the hash). So it is equal for every
    copy of the same method, a renamed copy with identical settings hashes the
    same, and a file keeps its hash across releases that add schema fields at
    their default. The cost: a release that changes a default no longer shows
    in the hash; ``chromakit_version`` covers that. ``file`` is
    the name of the file it was loaded from, without its directory (paths carry
    user names into shared results), or None if it was never saved;
    ``file_matches`` says whether that file still holds these settings (False
    once the method was edited after loading, None with no file).
    """
    from logic.method import ChromaMethod

    def _digest(m) -> str:
        settings = m.model_dump(mode="json", by_alias=True, exclude_defaults=True,
                              exclude={"name", "version", "created_at"})
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()

    digest = _digest(method)
    file_matches = None
    if path is not None:
        try:
            file_matches = _digest(ChromaMethod.from_file(path)) == digest
        except (OSError, ValueError):
            file_matches = False   # moved, deleted or no longer a valid method
    return {"name": method.name, "sha256": digest,
            "file": os.path.basename(path) if path is not None else None, "file_matches": file_matches}


def _record_provenance(result_data: dict, chromakit_method: Optional[dict],
                       ms_search: Optional[dict]) -> None:
    """Stamp the ChromaKit version; set method/search records when given, else keep any already there."""
    from chromakit_version import __version__
    result_data['chromakit_version'] = __version__
    if chromakit_method is not None:
        result_data['chromakit_method'] = chromakit_method
    if ms_search is not None:
        result_data['ms_search'] = ms_search


def _serialize_peak(peak: Any) -> dict:
    """Serialize a Feature subclass to a JSON-safe dict via as_dict()."""
    raw = peak.as_dict()
    result = {}
    for k, v in raw.items():
        if isinstance(v, np.integer):
            result[k] = int(v)
        elif isinstance(v, np.floating):
            result[k] = float(v)
        elif isinstance(v, np.ndarray):
            result[k] = v.tolist()
        else:
            result[k] = v
    return result


def export_integration_results_to_json(peaks: List[Any], d_path: str,
                                      detector: str = "FID1A",
                                      quantitation_settings: Optional[Dict] = None,
                                      processing_params: Optional[Dict] = None,
                                      scaling_factors: Optional[Dict] = None,
                                      ms_time_offset: float = 0.0,
                                      ms_time_offset_source: Optional[str] = None,
                                      chromakit_method: Optional[Dict] = None) -> bool:
    """
    Export integration results to JSON file with metadata.

    Args:
        peaks: List of Peak objects from integration
        d_path: Path to the .D or .C directory
        detector: Detector name (usually auto-detected, fallback "FID1A")
        quantitation_settings: Optional dict with quantitation settings and results
        processing_params: Optional dict of processing parameters
        chromakit_method: Optional ``method_provenance()`` record of the method used

    Returns:
        True if successful, False otherwise
    """
    try:
        metadata, result_file_path = _resolve_export_context(d_path, detector)

        # Build the result data structure
        result_data = {
            'sample_id': metadata['sample_id'],
            'timestamp': metadata['timestamp'],
            'method': metadata['method'],
            'detector': metadata['detector'],
            'signal': metadata['signal'],
            'notebook': metadata['notebook'],
            'ms_time_offset': float(ms_time_offset),
            'ms_time_offset_source': ms_time_offset_source,
            'peaks': []
        }

        # Add processing parameters metadata
        proc_meta = _build_processing_metadata(processing_params, scaling_factors)
        if proc_meta:
            result_data['processing_parameters'] = proc_meta
        _record_provenance(result_data, chromakit_method, None)

        # Add quantitation settings if provided
        if quantitation_settings:
            result_data['quantitation'] = quantitation_settings
        
        # Add peaks data
        for peak in peaks:
            result_data['peaks'].append(_serialize_peak(peak))
        
        # Write JSON file
        with open(result_file_path, 'w') as f:
            json.dump(result_data, f, indent=4)
        
        print(f"Integration results exported to: {result_file_path}")
        return True
        
    except Exception as e:
        print(f"Error exporting integration results to JSON: {e}")
        return False


def update_json_with_ms_search_results(peaks: List[Any], d_path: str,
                                     detector: str = "FID1A",
                                     quantitation_settings: Optional[Dict] = None,
                                     processing_params: Optional[Dict] = None,
                                     scaling_factors: Optional[Dict] = None,
                                     ms_time_offset: float = 0.0,
                                     ms_time_offset_source: Optional[str] = None,
                                     chromakit_method: Optional[Dict] = None,
                                     ms_search: Optional[Dict] = None) -> bool:
    """
    Update existing JSON file with MS search results.

    Args:
        peaks: List of Peak objects with MS search results
        d_path: Path to the .D or .C directory
        detector: Detector name (usually auto-detected, fallback "FID1A")
        quantitation_settings: Optional quantitation settings to include in export
        processing_params: Optional dict of processing parameters
        chromakit_method: Optional ``method_provenance()`` record; kept from the file when None
        ms_search: Optional record of the library and search settings; kept from the file when None

    Returns:
        True if successful, False otherwise
    """
    try:
        metadata, result_file_path = _resolve_export_context(d_path, detector)
        
        if os.path.exists(result_file_path):
            # Load existing data
            with open(result_file_path, 'r') as f:
                result_data = json.load(f)
        else:
            # Create new structure if file doesn't exist
            result_data = {
                'sample_id': metadata['sample_id'],
                'timestamp': metadata['timestamp'],
                'method': metadata['method'],
                'detector': metadata['detector'],
                'signal': metadata['signal'],
                'notebook': metadata['notebook'],
                'ms_time_offset': float(ms_time_offset),
                'ms_time_offset_source': ms_time_offset_source,
                'peaks': []
            }
        result_data['ms_time_offset'] = float(ms_time_offset)
        result_data['ms_time_offset_source'] = ms_time_offset_source
        
        # Update peaks with MS search results
        updated_peaks = [_serialize_peak(peak) for peak in peaks]
        
        # Update the peaks data
        result_data['peaks'] = updated_peaks

        # Add or update processing parameters
        proc_meta = _build_processing_metadata(processing_params, scaling_factors)
        if proc_meta:
            result_data['processing_parameters'] = proc_meta
        _record_provenance(result_data, chromakit_method, ms_search)

        # Add or update quantitation settings if provided
        if quantitation_settings:
            result_data['quantitation'] = quantitation_settings

        # Write updated JSON file
        with open(result_file_path, 'w') as f:
            json.dump(result_data, f, indent=4)
        
        print(f"JSON file updated with MS search results: {result_file_path}")
        return True
        
    except Exception as e:
        print(f"Error updating JSON file with MS search results: {e}")
        return False


def metadata_from_manifest(manifest: dict) -> dict:
    """Build export metadata dict from a .C folder manifest.

    For .C-based workflows this replaces scrape_metadata_from_d_directory().
    The existing scrape function remains for any legacy call sites.
    """
    return {
        "sample_id":    manifest.get("sample_id", ""),
        "instrument":   manifest.get("instrument", ""),
        "signal_type":  manifest.get("signal_type", ""),
        "created":      manifest.get("created", ""),
        "source_format": manifest.get("source_format", ""),
    }


def _resolve_export_context(path: str, detector: str) -> tuple:
    """Return (metadata_dict, json_output_path) for either a .D or .C folder.

    For .D folders: scrapes metadata via rainbow, writes JSON inside the .D dir.
    For .C folders: reads manifest.json, writes JSON into <.C>/results/.
    """
    if path.endswith('.C') and os.path.isfile(os.path.join(path, 'manifest.json')):
        with open(os.path.join(path, 'manifest.json')) as f:
            manifest = json.load(f)
        sample_id = manifest.get('sample_id', '') or os.path.splitext(os.path.basename(path))[0]

        # Try to scrape rich metadata from the .D folder inside data/
        data_dir = os.path.join(path, 'data')
        d_folders = [
            os.path.join(data_dir, name)
            for name in os.listdir(data_dir)
            if name.endswith('.D') and os.path.isdir(os.path.join(data_dir, name))
        ] if os.path.isdir(data_dir) else []

        if d_folders:
            meta = scrape_metadata_from_d_directory(d_folders[0], detector)
            # Prefer the manifest sample_id over whatever rainbow returns
            meta['sample_id'] = sample_id
        else:
            meta = {
                'sample_id': sample_id,
                'timestamp': manifest.get('created', datetime.datetime.now().isoformat()),
                'method': '',
                'detector': detector,
                'signal': '',
                'notebook': sample_id,
            }

        results_dir = os.path.join(path, 'results')
        os.makedirs(results_dir, exist_ok=True)
        json_path = os.path.join(results_dir, f"{sample_id} - {detector}.json")
        return meta, json_path

    # Legacy .D path
    meta = scrape_metadata_from_d_directory(path, detector)
    json_path = os.path.join(path, f"{meta['notebook']} - {meta['detector']}.json")
    return meta, json_path
