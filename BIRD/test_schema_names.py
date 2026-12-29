import unittest

from evaluate_schema_linking import (
    extract_golden_columns, extract_golden_tables,
    extract_predicted_columns, extract_predicted_tables,
)


class SchemaNamesTest(unittest.TestCase):
    def test_database_prefix_applies_once_to_tables_and_columns(self):
        gold = {
            "db_id": "shop",
            "schema": [{"table_name": "orders", "columns": ["id"]}],
        }
        for table in ("orders", "shop.orders", "shop.shop.orders"):
            with self.subTest(table=table):
                prediction = {
                    "db_id": "shop",
                    "result": {"refined_schema": {table: {"relevant_columns": ["id"]}}},
                }
                self.assertEqual(extract_predicted_tables(prediction), extract_golden_tables(gold))
                self.assertEqual(extract_predicted_columns(prediction), extract_golden_columns(gold))
