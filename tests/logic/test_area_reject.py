from types import SimpleNamespace

from logic.area_reject import apply_area_reject, area_reject_at
from logic.method import ChromaMethod


def _peak(n, rt, area, start=None, end=None, skim_parent=None, skim_children=None):
    return SimpleNamespace(peak_number=n, feature_id=n, retention_time=rt, area=area,
                           start_time=rt - 0.05 if start is None else start,
                           end_time=rt + 0.05 if end is None else end,
                           skim_parent=skim_parent, skim_children=skim_children)


def _results(peaks):
    return {'peaks': peaks, 'peaks_list': peaks,
            'retention_times': [p.retention_time for p in peaks],
            'integrated_areas': [p.area for p in peaks],
            'x_peaks': [f'x{p.peak_number}' for p in peaks]}


def test_area_reject_at_uses_latest_event_not_after_time():
    events = [{'time': 5.0, 'value': 100.0}, {'time': 2.0, 'value': 10.0}]
    assert area_reject_at(1.0, 1.0, events) == 1.0
    assert area_reject_at(2.0, 1.0, events) == 10.0
    assert area_reject_at(7.0, 1.0, events) == 100.0


def test_initial_and_timed_values_reject_small_peaks_and_renumber():
    peaks = [_peak(1, 1.0, 5), _peak(2, 2.0, 50), _peak(3, 6.0, 80), _peak(4, 7.0, 500)]
    res = apply_area_reject(_results(peaks), 10.0, [{'time': 5.0, 'value': 100.0}])
    assert [p.retention_time for p in res['peaks']] == [2.0, 7.0]
    assert [p.peak_number for p in res['peaks']] == [1, 2]
    assert res['integrated_areas'] == [50, 500]
    assert res['x_peaks'] == ['x2', 'x4']
    assert res['peaks_list'] is res['peaks']


def test_event_inside_peak_applies_to_whole_peak():
    # The event at 2.02 falls between start (1.95) and end (2.05) of the peak at 2.0
    res = apply_area_reject(_results([_peak(1, 2.0, 50)]), 0.0, [{'time': 2.02, 'value': 100.0}])
    assert res['peaks'] == []


def test_skim_parent_judged_at_retention_time_and_references_follow_renumbering():
    parent = _peak(2, 3.0, 150, start=2.8, end=4.0, skim_children=[3, 4])
    peaks = [_peak(1, 1.0, 5), parent,
             _peak(3, 3.4, 20, skim_parent=2), _peak(4, 3.7, 300, skim_parent=2)]
    # Event after the parent's apex: the parent keeps the old value, riders get the new one
    res = apply_area_reject(_results(peaks), 10.0, [{'time': 3.2, 'value': 200.0}])
    assert [p.retention_time for p in res['peaks']] == [3.0, 3.7]
    assert res['peaks'][0].skim_children == [2]
    assert res['peaks'][1].skim_parent == 1


def test_zero_area_reject_keeps_everything():
    peaks = [_peak(1, 1.0, 0.0), _peak(2, 2.0, 1.0)]
    assert len(apply_area_reject(_results(peaks), 0.0, [])['peaks']) == 2


def test_method_round_trips_area_reject():
    params = ChromaMethod(name='m', signal_type='gc').to_gui_params()
    params['peaks']['area_reject'] = 25.0
    params['peaks']['area_reject_events'] = [{'time': 4.5, 'value': 1000.0}]
    back = ChromaMethod.from_gui_params(params, 'm', 'gc').to_gui_params()['peaks']
    assert back['area_reject'] == 25.0
    assert back['area_reject_events'] == [{'time': 4.5, 'value': 1000.0}]
