from pathlib import Path

from src.mkp.check_tables import check_main_report


def test_main_report_tables_match_appendices():
    rows, errors = check_main_report()
    assert rows > 0 and errors == []


def test_changed_cell_and_untagged_table_are_reported():
    text = Path('docs/bao_cao.md').read_text()
    assert text.count('0.99231') == 1
    assert len(check_main_report(text.replace('0.99231', '0.99232'))[1]) == 1
    assert len(check_main_report(text + '\n| a |\n|---|\n| 1 |\n')[1]) == 1
