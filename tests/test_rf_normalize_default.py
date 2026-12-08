"""rf_normalize is off by default; a method file without the key keeps
normalizing; exports label the amount with the method's unit (2026-12-08)."""
import json

import openpyxl

from logic.method import ChromaMethod
from logic.paste_blocks import DEFAULT_FORMAT_CONFIG, write_channel_block

BASE = {'name': 't', 'signal_type': 'gc', 'quant_strategy': 'rf_table',
        'rf_unit': 'area_per_mol_pct',
        'rt_table': [{'compound': 'A', 'start': 1.0, 'apex': 1.1, 'end': 1.2}],
        'rf_table': [{'compound': 'A', 'response_factor': 2.0}]}


def test_a_new_method_does_not_normalize():
    assert ChromaMethod.model_validate(BASE).rf_normalize is False


def test_a_file_without_the_key_keeps_normalizing(tmp_path):
    path = tmp_path / 'old.chromethod'
    path.write_text(json.dumps(BASE))
    assert ChromaMethod.from_file(path).rf_normalize is True


def test_a_file_that_says_false_stays_false(tmp_path):
    path = tmp_path / 'm.chromethod'
    ChromaMethod.model_validate(BASE).to_file(path)          # writes the key
    assert ChromaMethod.from_file(path).rf_normalize is False


def _header(json_data, custom=''):
    cfg = json.loads(json.dumps(DEFAULT_FORMAT_CONFIG))
    for c in cfg['columns']:
        c['enabled'] = c['key'] == 'raw_amount'
        c['custom_name'] = custom if c['key'] == 'raw_amount' else ''
    cfg['header_fields'] = []
    ws = openpyxl.Workbook().active
    write_channel_block(ws, 1, 1, json_data, cfg)
    return ws.cell(row=1, column=1).value


def test_export_labels_the_amount_with_its_unit():
    peaks = [{'compound_id': 'A', 'raw_amount': 0.5}]
    assert _header({'peaks': peaks, 'quantitation': {'amount_unit': 'mol%'}}) == 'Amount (mol%)'
    assert _header({'peaks': peaks}) == 'Amount (area/RF)'
    assert _header({'peaks': peaks, 'quantitation': {'amount_unit': 'mol%'}}, custom='X') == 'X'
