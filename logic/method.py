"""Method file format for ChromaKit processing pipelines.

A ChromaMethod is a named, persisted snapshot of all processing parameters.
It is the single source of truth for parameter models — imported by api/ and
read/written by the GUI's Save/Load Method buttons.

File format: JSON with .chromethod extension.

Layer rule: this module is in logic/ and must NOT import from api/ or ui/.
"""
from __future__ import annotations
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

from logic.rf_quantitation import RF_UNITS


logger = logging.getLogger(__name__)


# ── Processing Parameter Sub-Models ────────────────────────────────────────────
# These are the canonical definitions. api/models.py imports from here.


class SmoothingParams(BaseModel):
    enabled: bool = False
    method: str = Field(default="whittaker", description="'whittaker' or 'savgol'")
    median_enabled: bool = Field(default=False, description="Apply median pre-filter")
    median_kernel: int = Field(default=5, ge=3, description="Median filter kernel (odd)")
    lambda_: float = Field(default=1e-1, alias="lambda", description="Whittaker lambda")
    diff_order: int = Field(default=1, ge=1, le=2, description="Whittaker difference order")
    savgol_window: int = Field(default=3, ge=3, description="Savitzky-Golay window (odd)")
    savgol_polyorder: int = Field(default=1, ge=1, description="Savitzky-Golay poly order")

    model_config = {"populate_by_name": True}


class SmoothingOverrides(BaseModel):
    """Per-window smoothing overrides: None means inherit the global value."""
    enabled: Optional[bool] = None
    method: Optional[str] = None
    median_enabled: Optional[bool] = None
    median_kernel: Optional[int] = Field(default=None, ge=3)
    lambda_: Optional[float] = Field(default=None, alias="lambda")
    diff_order: Optional[int] = Field(default=None, ge=1, le=2)
    savgol_window: Optional[int] = Field(default=None, ge=3)
    savgol_polyorder: Optional[int] = Field(default=None, ge=1)

    model_config = {"populate_by_name": True, "extra": "forbid"}


class PeakOverrides(BaseModel):
    model_config = {"extra": "forbid"}

    min_prominence: Optional[float] = None
    min_width: Optional[float] = None
    min_height: Optional[float] = None  # no-op: the processor ignores peaks.min_height too


class ShoulderOverrides(BaseModel):
    model_config = {"extra": "forbid"}

    enabled: Optional[bool] = None
    sensitivity: Optional[int] = Field(default=None, ge=1, le=10)
    window_length: Optional[int] = None
    polyorder: Optional[int] = None
    apex_distance: Optional[int] = None


class NegativePeakOverrides(BaseModel):
    model_config = {"extra": "forbid"}

    enabled: Optional[bool] = None
    min_prominence: Optional[float] = None


class BaselineOverrides(BaseModel):
    enabled: Optional[bool] = None
    method: Optional[str] = None
    lambda_: Optional[float] = Field(default=None, alias="lambda")
    baseline_offset: Optional[float] = None
    fastchrom: Optional["FastchromParams"] = None
    asymmetry: Optional[float] = None  # no-op: the processor ignores baseline.asymmetry too

    model_config = {"populate_by_name": True, "extra": "forbid"}


class RiderOverrides(BaseModel):
    """Per-window overrides of RiderParams; None inherits the global value."""
    model_config = {"extra": "forbid"}

    rider_integration: Optional[Literal["auto", "skim", "split"]] = None
    skim_model: Optional[Literal["exponential", "tangent"]] = None
    skim_height_ratio: Optional[float] = Field(None, ge=1)
    skim_max_valley_frac: Optional[float] = Field(None, gt=0, le=1)
    skim_valley_ratio: Optional[float] = Field(None, ge=1)
    skim_tail_bend: Optional[float] = Field(None, gt=0)
    skim_chain_min_tail: Optional[float] = Field(None, ge=0, le=1)
    skim_flag_band: Optional[float] = Field(None, ge=0)


class WindowAnchor(BaseModel):
    model_config = {"extra": "forbid"}

    window_id: str
    edge: Literal["start", "end"]


class PeakWindow(BaseModel):
    """An RT window with optional per-section parameter overrides."""
    model_config = {"extra": "forbid"}

    id: str
    label: str = ""
    start: float
    end: float
    smoothing: SmoothingOverrides = Field(default_factory=SmoothingOverrides)
    peaks: PeakOverrides = Field(default_factory=PeakOverrides)
    shoulders: ShoulderOverrides = Field(default_factory=ShoulderOverrides)
    negative_peaks: NegativePeakOverrides = Field(default_factory=NegativePeakOverrides)
    rider: RiderOverrides = Field(default_factory=RiderOverrides)
    events: List[dict] = Field(default_factory=list)

    @field_validator("events")
    @classmethod
    def _validate_events(cls, v):
        from logic.window_events import validate_event
        return [validate_event(e) for e in v]


class BreakPoint(BaseModel):
    time: float = Field(..., description="Break point time in minutes")
    tolerance: float = Field(default=0.1, description="Tolerance window around break point")
    overrides: BaselineOverrides = Field(default_factory=BaselineOverrides)
    anchor: Optional[WindowAnchor] = None


class FastchromParams(BaseModel):
    half_window: Optional[int] = None
    smooth_half_window: Optional[int] = None


BaselineOverrides.model_rebuild()


class BaselineParams(BaseModel):
    enabled: bool = Field(default=True, description="Run baseline correction. False integrates raw signal.")
    show_corrected: bool = False
    method: str = Field(
        default="arpls",
        description="asls|arpls|airpls|imodpoly|modpoly|snip|mixture_model|irsqr|fastchrom",
    )
    lambda_: float = Field(default=1e4, alias="lambda")
    asymmetry: float = 0.01
    baseline_offset: float = Field(default=0.0)
    break_points: Optional[List[BreakPoint]] = Field(default=None)
    fastchrom: Optional[FastchromParams] = Field(default=None)

    model_config = {"populate_by_name": True}


class AreaRejectEvent(BaseModel):
    """Timed Area Reject: from ``time`` on, peaks with a smaller area are not reported."""
    model_config = {"extra": "forbid"}

    time: float = Field(ge=0)
    value: float = Field(ge=0)


class PeakParams(BaseModel):
    enabled: bool = False
    mode: str = Field(default="classical", description="'classical' or 'deconvolution'")
    window_length: int = 41
    polyorder: int = 3
    peak_prominence: float = 0.05
    peak_width: int = 5
    min_prominence: float = Field(default=1e5, description="Prominence threshold. Must be non-null; values <=1 are treated as a fraction of signal range.")
    area_reject: float = Field(default=0.0, ge=0,
                               description="Peaks with a smaller reported area are not reported. 0 = off.")
    area_reject_events: List[AreaRejectEvent] = Field(
        default_factory=list, description="Timed Area Reject changes (time in min, new value).")
    area_reject_before_grouping: bool = Field(
        default=False,
        description="Judge each peak against Area Reject before peak groups are summed. "
                    "Off: a group is judged by its summed area, as in methods saved before this option.")

    @field_validator("min_prominence")
    @classmethod
    def _min_prominence_not_null(cls, v):
        if v is None:
            raise ValueError(
                "min_prominence must not be null; use a fractional value "
                "(e.g. 0.02) for spectroscopy or a large value for chromatography."
            )
        return v
    min_height: Optional[float] = 0.0
    min_width: Optional[float] = 0.0
    range_filters: Optional[List[List[float]]] = Field(default=None)


class DeconvolutionParams(BaseModel):
    splitting_method: str = Field(default="geometric", description="'geometric' or 'emg'")
    windows: Optional[List[List[float]]] = Field(default=None)
    heatmap_threshold: float = 0.36
    pre_fit_signal_threshold: float = 0.001
    min_area_frac: float = 0.15
    valley_threshold_frac: float = 0.48
    mu_bound_factor: float = 0.68
    fat_threshold_frac: float = 0.44
    dedup_sigma_factor: float = 1.32
    dedup_rt_tolerance: float = 0.005


class NegativePeakParams(BaseModel):
    enabled: bool = False
    min_prominence: float = 1e5


class ShoulderParams(BaseModel):
    # Methods saved before the fit-verified detector (logic/shoulders.py) also
    # carry window_length, polyorder and apex_distance; they are ignored on load.
    enabled: bool = False
    sensitivity: int = Field(default=5, ge=1, le=10, description="Detection sensitivity 1-10")


class RiderParams(BaseModel):
    """Tail-skim settings: how a small peak riding on a bigger peak's tail is integrated."""
    rider_integration: Literal["auto", "skim", "split"] = "auto"
    skim_model: Literal["exponential", "tangent"] = "exponential"
    skim_height_ratio: float = Field(2.0, ge=1)
    skim_max_valley_frac: float = Field(0.5, gt=0, le=1)
    skim_valley_ratio: float = Field(20.0, ge=1)
    skim_tail_bend: float = Field(1.10, gt=0)
    skim_chain_min_tail: float = Field(0.15, ge=0, le=1)
    skim_flag_band: float = Field(0.05, ge=0)


class IntegrationSubParams(BaseModel):
    peak_groups: Optional[List[List[float]]] = Field(
        default=None,
        description="[start, end] time windows for peak grouping",
    )


class RTTableEntry(BaseModel):
    compound: str
    start: float          # RT window start (min)
    apex: float           # expected apex (min)
    end: float            # RT window end (min)


class RFTableEntry(BaseModel):
    compound: str
    response_factor: float    # response factor; output basis is set by the method's rf_unit


class BandWindow(BaseModel):
    """A named fixed x-window for spectroscopy band integration.

    x_min/x_max are in the signal profile's native x-units (cm-1 for FTIR,
    nm for UV-Vis). Bounds are stored ascending regardless of axis direction.
    """
    name: str = Field(..., description="Band name -> SpectralFeature.band_assignment")
    x_min: float = Field(..., description="Window lower bound (native x-units)")
    x_max: float = Field(..., description="Window upper bound (native x-units)")

    @field_validator("x_max")
    @classmethod
    def _check_bounds(cls, v: float, info) -> float:
        x_min = info.data.get("x_min")
        if x_min is not None and v <= x_min:
            raise ValueError(f"x_max ({v}) must be greater than x_min ({x_min})")
        return v


class RTMatchingWeights(BaseModel):
    start: float = 0.25
    apex: float = 0.50
    end: float = 0.25


class RTMatchingParams(BaseModel):
    enabled: Optional[bool] = Field(
        default=None,
        description="Apply RT matching. None (files saved before this field) "
                    "= on when the method has an RT table.",
    )
    matching_mode: int = Field(
        default=0, ge=0, le=2,
        description="0=Simple Window, 1=Closest Apex, 2=Weighted Distance",
    )
    tolerance: float = 0.1          # min; Closest Apex mode
    window_expansion: float = 0.0   # min; Simple Window mode
    weights: RTMatchingWeights = Field(default_factory=RTMatchingWeights)
    allow_duplicates: bool = True
    high_priority: bool = False
    guided_detection: bool = False


class GCxGCParams(BaseModel):
    """GCxGC layout, detection and spectrum settings (spec 2026-10-09)."""
    modulation_period_s: Optional[float] = Field(default=None, description="None = from the run's files")
    phase_shift_s: Optional[float] = Field(default=None, description="None = ChromSpace's saved view, else 0")
    detection_signal: Literal["fid", "dbc_tic", "tic"] = "fid"
    baseline_enabled: bool = True
    baseline_lambda: float = 1e5
    baseline_diff_order: int = Field(default=2, ge=1, le=3)
    peaks_enabled: bool = True
    min_prominence: Optional[float] = 1e4
    rt2_grouping_tolerance: int = Field(default=2, ge=1, le=20, description="scans")
    min_modulations: int = Field(default=2, ge=1, le=10)
    remove_bands: bool = Field(default=True, description="TIC detection: ignore signal persisting along 1tR (air, bleed)")
    solvent_end_min: Optional[float] = Field(default=None, ge=0.0, description="ignore peaks with an apex before this 1tR")
    use_dbc_spectra: bool = True
    apex_window_scans: int = Field(default=10, ge=1, le=50,
                                   description="TOF scans searched each side of an FID peak's mapped apex")
    offset_mode: Literal["auto", "fixed"] = "auto"
    offset_scans: float = Field(default=0.0, description="used when offset_mode == 'fixed'")
    export_min_snr: float = Field(default=5.0, ge=0.0, le=100.0,
                                  description="MGF/MSP export: keep ions above this S/N; 0 = off")


# ── ChromaMethod ────────────────────────────────────────────────────────────────

_METADATA_FIELDS = frozenset({
    "name", "version", "signal_type", "created_at",
    "signal_factor", "area_factor", "detector",
})


class ChromaMethod(BaseModel):
    """Named snapshot of all ChromaKit processing parameters.

    Usage:
        ChromaMethod.from_file("run.chromethod")   # load from disk
        method.to_file("run.chromethod")            # save to disk
        method.to_processor_params()                # dict for convert_params_for_processor()
        ChromaMethod.from_gui_params(params, ...)   # build from ParametersFrame.current_params
        method.to_gui_params()                      # restore to ParametersFrame.current_params
    """

    name: str
    version: str = "2"
    signal_type: str = Field(..., description="Registered SignalProfileRegistry name")
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    smoothing: SmoothingParams = Field(default_factory=SmoothingParams)
    baseline: BaselineParams = Field(default_factory=BaselineParams)
    peaks: PeakParams = Field(default_factory=PeakParams)
    deconvolution: DeconvolutionParams = Field(default_factory=DeconvolutionParams)
    negative_peaks: NegativePeakParams = Field(default_factory=NegativePeakParams)
    shoulders: ShoulderParams = Field(default_factory=ShoulderParams)
    rider: RiderParams = Field(default_factory=RiderParams)
    gcxgc: GCxGCParams = Field(default_factory=GCxGCParams)
    integration: IntegrationSubParams = Field(default_factory=IntegrationSubParams)
    peak_windows: List[PeakWindow] = Field(default_factory=list)
    outside_windows: Literal["ignore", "global"] = "ignore"
    rt_table: List[RTTableEntry] = Field(default_factory=list)
    rf_table: List[RFTableEntry] = Field(default_factory=list)
    bands: List[BandWindow] = Field(
        default_factory=list,
        description="Fixed-window bands for spectroscopy integration. When "
                    "non-empty, band integration replaces peak detection.",
    )
    rt_matching: RTMatchingParams = Field(default_factory=RTMatchingParams)
    quant_strategy: Optional[str] = Field(
        default=None,
        description="Quantitation strategy: None | 'rf_table' | 'internal_standard'. "
                    "Phase 1a implements 'rf_table' only.",
    )
    rf_unit: str = Field(
        default="unspecified",
        description="RF response-factor unit code (see logic.rf_quantitation.RF_UNITS)",
    )
    rf_normalize: bool = Field(
        default=False,
        description="RF-table quant: also normalize the quantitated peaks to 100 % "
                    "(composition_percent / mol_percent). Off by default: one detector "
                    "channel closed to 100 % on its own is rarely a composition. False "
                    "reports raw_amount (area / RF) only. A method file without this "
                    "key normalizes, as it did when it was written (see from_file).",
    )
    signal_factor: Optional[float] = Field(
        default=None,
        description="Multiplier on raw detector signal at load. None or 0 => x1 (no scaling).",
    )
    area_factor: Optional[float] = Field(
        default=None,
        description="Multiplier on integrated peak area. None or 0 => x1 (no scaling). "
                    "Use 1.0 to leave areas unaltered.",
    )
    detector: Optional[str] = Field(
        default=None,
        description="Intended acquisition channel (e.g. 'TCD3C'). None => auto-detect.",
    )

    @model_validator(mode="before")
    @classmethod
    def _migrate_rider(cls, data):
        """Methods saved before tail-skim existed keep splitting riders as before."""
        if not isinstance(data, dict) or "rider" in data:
            return data
        logger.info("Method migration: no tail-skim settings; riders are split as before")
        return {**data, "rider": {"rider_integration": "split"}}

    @model_validator(mode="before")
    @classmethod
    def _migrate_v1(cls, data):
        """Methods without peak_windows (v1 files, GUI dicts) get windows from range_filters."""
        if not isinstance(data, dict) or "peak_windows" in data:
            return data
        from logic.windows import dedupe_v1_break_points, windows_from_range_filters
        data = dict(data)
        baseline = data.get("baseline")
        if isinstance(baseline, dict) and baseline.get("break_points"):
            deduped, bp_messages = dedupe_v1_break_points(baseline["break_points"])
            for msg in bp_messages:
                logger.warning("Method migration: %s", msg)
            data["baseline"] = {**baseline, "break_points": deduped}
        peaks = data.get("peaks")
        if isinstance(peaks, dict):
            filters = peaks.get("range_filters")
        elif isinstance(peaks, PeakParams):
            filters = peaks.range_filters
        else:
            filters = None
        windows, messages = windows_from_range_filters(filters)
        for msg in messages:
            logger.warning("Method migration: %s", msg)
        data["peak_windows"] = windows
        data.setdefault("outside_windows", "ignore")
        if data.get("version") in (None, "1"):
            data["version"] = "2"
        return data

    @model_validator(mode="after")
    def _sync_windows(self):
        from logic.windows import resolve_break_points, validate_windows
        self.peak_windows.sort(key=lambda w: w.start)
        dumps = [w.model_dump(by_alias=True) for w in self.peak_windows]
        validate_windows(dumps)
        bps = self.baseline.break_points
        if bps:
            resolved = resolve_break_points(
                dumps, [b.model_dump(by_alias=True) for b in bps])
            # resolve_break_points returns the sorted, anchor-resolved list; the
            # tolerance in each dump is the model's own value (never None).
            self.baseline.break_points = [BreakPoint.model_validate(r) for r in resolved]
        if self.outside_windows == "ignore":
            self.peaks.range_filters = [[w.start, w.end] for w in self.peak_windows]
        else:
            self.peaks.range_filters = []
        return self

    @field_validator("signal_type")
    @classmethod
    def _validate_signal_type(cls, v: str) -> str:
        from logic.signal_profiles import SignalProfileRegistry
        try:
            SignalProfileRegistry.get(v)
        except KeyError as exc:
            raise ValueError(str(exc)) from exc
        return v

    @field_validator("rf_unit")
    @classmethod
    def _validate_rf_unit(cls, v: str) -> str:
        if v not in RF_UNITS:
            raise ValueError(f"Unknown rf_unit '{v}'; expected one of {sorted(RF_UNITS)}")
        return v

    @classmethod
    def from_file(cls, path: str | Path) -> "ChromaMethod":
        """Load a .chromethod JSON file.

        A file without ``rf_normalize`` predates the key or was written by hand
        when normalizing was the default (the C1 controller's methods), so it
        keeps normalizing; methods built in the app default to not normalizing.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        if isinstance(data, dict) and "rf_normalize" not in data:
            data["rf_normalize"] = True
        return cls.model_validate(data)

    def to_file(self, path: str | Path) -> None:
        """Write this method to a .chromethod JSON file."""
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.model_dump_json(indent=2, by_alias=True))

    def to_processor_params(self) -> dict:
        """Return a params dict ready for convert_params_for_processor().

        Excludes all method metadata (name, signal_type, etc.) and
        serializes lambda fields using their 'lambda' alias so the
        processor receives the expected key names.
        """
        params = self.model_dump(by_alias=True, exclude=_METADATA_FIELDS)
        params["rt_guided"] = {
            "enabled": self.rt_matching.guided_detection,
            "entries": [entry.model_dump() for entry in self.rt_table],
        }
        return params

    def rt_table_as_dataframe(self) -> "pd.DataFrame":
        """Return the embedded RT table as a DataFrame with the GUI's column
        names (Compound, Start, Apex, End) that logic/rt_matching expects.

        The empty frame is constructed with explicit dtypes so the numeric
        columns are float64 on both the empty and populated paths (downstream
        RT matching does float comparisons on Start/Apex/End)."""
        if not self.rt_table:
            return pd.DataFrame({
                "Compound": pd.Series([], dtype="object"),
                "Start": pd.Series([], dtype="float64"),
                "Apex": pd.Series([], dtype="float64"),
                "End": pd.Series([], dtype="float64"),
            })
        return pd.DataFrame(
            [[e.compound, e.start, e.apex, e.end] for e in self.rt_table],
            columns=["Compound", "Start", "Apex", "End"],
        )

    @classmethod
    def from_gui_params(
        cls,
        params: dict,
        name: str,
        signal_type: str,
    ) -> "ChromaMethod":
        """Build a ChromaMethod from ParametersFrame.current_params.

        The GUI stores deconvolution params under the key 'peak_splitting'.
        This method renames that key to 'deconvolution' for the method schema.
        """
        d = dict(params)
        d["deconvolution"] = d.pop("peak_splitting", d.get("deconvolution", {}))
        return cls(
            name=name,
            signal_type=signal_type,
            **d,
        )

    def to_gui_params(self) -> dict:
        """Return a dict compatible with ParametersFrame.current_params.

        Renames 'deconvolution' back to 'peak_splitting' for GUI compatibility.
        Excludes all method metadata fields.
        """
        d = self.model_dump(by_alias=True, exclude=_METADATA_FIELDS)
        d["peak_splitting"] = d.pop("deconvolution", {})
        return d
