from utils import format_tables_to_string


def test_disabling_merge_preserves_each_table_context():
    tables = {
        "DB.A": {"table_name": "A", "columns": [{"name": "id", "type": "INT"}],
                 "sample_rows": [{"id": 42}]},
        "DB.B": {"table_name": "B", "columns": [{"name": "city", "type": "TEXT"}],
                 "sample_rows": [{"city": "Rome"}]},
    }
    expected = "".join(format_tables_to_string({key: value}) for key, value in tables.items())
    assert format_tables_to_string(tables, auto_merge=False) == expected
    assert format_tables_to_string(tables, auto_merge=False, sample_val_limit=2).count("(truncated)") == 1
