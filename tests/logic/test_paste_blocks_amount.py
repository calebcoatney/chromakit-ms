"""The xlsx export can show RF-table amounts (raw_amount = area / RF)."""
from logic.paste_blocks import DEFAULT_FORMAT_CONFIG, get_peak_value


def test_amount_column_is_offered_and_off_by_default():
    col = next(c for c in DEFAULT_FORMAT_CONFIG['columns'] if c['key'] == 'raw_amount')
    assert col['enabled'] is False


def test_amount_keeps_trace_precision():
    assert get_peak_value({'raw_amount': 0.00006118650468}, 'raw_amount') == 0.00006118650468
    assert get_peak_value({}, 'raw_amount') == ""
