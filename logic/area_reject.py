"""Area Reject: drop integrated peaks whose area is below a threshold that can change over the run.

An initial value applies from t=0; each timed event ``{'time', 'value'}`` replaces it from
its time on (the ChemStation "Area Reject" timed event). 0 rejects nothing.

The value that judges a peak is the one in effect at the peak's end, so an event anywhere
inside a peak applies to the whole peak. A tail-skim parent is judged at its retention time
instead: an event after its apex leaves the parent on the old value while its riders, which
end later, get the new one.
"""

# Result lists that run parallel to ``peaks`` and are filtered with it
_PARALLEL_KEYS = ('x_peaks', 'y_peaks', 'baseline_peaks', 'retention_times', 'integrated_areas',
                  'integration_bounds', 'shade_top_peaks', 'shade_floor_peaks')


def _sorted_events(events):
    out = []
    for ev in events or []:
        time, value = (ev.get('time'), ev.get('value')) if isinstance(ev, dict) else (ev.time, ev.value)
        if time is not None and value is not None:
            out.append((float(time), float(value)))
    return sorted(out)


def area_reject_at(time, initial, events):
    """The Area Reject value in effect at ``time``."""
    value = float(initial or 0.0)
    for t, v in _sorted_events(events):
        if t > time:
            break
        value = v
    return value


def _judging_time(peak):
    if getattr(peak, 'skim_children', None):
        return peak.retention_time
    end = getattr(peak, 'end_time', None)
    return peak.retention_time if end is None else end


def apply_area_reject(results, initial=0.0, events=None):
    """Remove peaks below Area Reject from an integration result dict, in place, and renumber.

    Kept peaks are renumbered 1..n and their tail-skim references follow; a reference to a
    rejected peak is dropped. The rejected peaks' retention times go in
    ``results['area_rejected_rts']`` (so the plot can drop their markers). Returns ``results``.
    """
    if not results or not results.get('peaks'):
        return results
    if not float(initial or 0.0) and not any(v for _, v in _sorted_events(events)):
        return results
    peaks = results['peaks']
    keep = [i for i, p in enumerate(peaks)
            if abs(p.area or 0.0) >= area_reject_at(_judging_time(p), initial, events)]
    kept = set(keep)
    results['area_rejected_rts'] = [p.retention_time for i, p in enumerate(peaks) if i not in kept]
    if len(keep) == len(peaks):
        return results

    renumber = {}
    for new_number, i in enumerate(keep, start=1):
        peak = peaks[i]
        if getattr(peak, 'peak_number', None) is not None:
            renumber[peak.peak_number] = new_number
            peak.peak_number = new_number
        if hasattr(peak, 'feature_id'):
            peak.feature_id = new_number
    kept_peaks = [peaks[i] for i in keep]
    for peak in kept_peaks:
        if getattr(peak, 'skim_parent', None) is not None:
            peak.skim_parent = renumber.get(peak.skim_parent)
        if getattr(peak, 'skim_children', None):
            peak.skim_children = [renumber[n] for n in peak.skim_children if n in renumber]
        decision = getattr(peak, 'skim_decision', None)
        if isinstance(decision, dict) and decision.get('parent') is not None:
            decision['parent'] = renumber.get(decision['parent'])

    for key in _PARALLEL_KEYS:
        values = results.get(key)
        if values is not None and len(values) == len(peaks):
            results[key] = [values[i] for i in keep]
    results['peaks'] = kept_peaks
    if 'peaks_list' in results:
        results['peaks_list'] = kept_peaks
    return results
