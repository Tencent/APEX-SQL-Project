import sqlite3
import io
import csv
from utils import hard_cut
import pandas as pd
from func_timeout import func_timeout, FunctionTimedOut

class SqlEnv:
    def __init__(self):
        self.conns = {}

    def get_csv(self, columns, rows):
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(columns)
        writer.writerows(rows)
        csv_content = output.getvalue()
        output.close()
        return csv_content

    def start_db_sqlite(self, sqlite_path):
        if not sqlite_path or sqlite_path == "":
            raise ValueError(f"sqlite_path is None or empty, cannot connect to database")
        if sqlite_path not in self.conns:
            uri = f"file:{sqlite_path}?mode=ro"
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            self.conns[sqlite_path] = conn

    def close_db(self):
        for key, conn in list(self.conns.items()):
            try:
                if conn:
                    conn.close()
                    del self.conns[key]
            except Exception as e:
                print(f"When closing DB for {key}: {e}")

    def exec_sql_sqlite(self, sql_query, save_path=None, max_len=30000, sqlite_path=None, return_row_num=False):
        cursor = self.conns[sqlite_path].cursor()
        try:
            cursor.execute(sql_query)
            column_info = cursor.description
            all_rows = cursor.fetchall()
            row_count = len(all_rows)
            rows = self.get_rows_from_list(all_rows, max_len)
            columns = [desc[0] for desc in column_info]
        except Exception as e:
            if return_row_num:
                return "##ERROR##"+str(e), -1
            return "##ERROR##"+str(e)
        finally:
            try:
                cursor.close()
            except Exception as e:
                print("Failed to close cursor:", e)

        csv_content = self.get_csv(columns, rows)
        if save_path:
            # Write all rows to file (not limited by max_len)
            full_csv_content = self.get_csv(columns, all_rows)
            with open(save_path, 'w', newline='') as f:
                f.write(full_csv_content)
            if return_row_num:
                return '0', row_count
            return '0'
        else:
            if return_row_num:
                return hard_cut(csv_content, max_len), row_count
            return hard_cut(csv_content, max_len)
    
    def get_rows_from_list(self, all_rows, max_len):
        """Get rows from a list, limited by max_len."""
        rows = []
        current_len = 0
        for row in all_rows:
            row_str = str(row)
            rows.append(row)
            if current_len + len(row_str) > max_len:
                break
            current_len += len(row_str)
        return rows
    
    def exec_sql_sqlite_df(self, sql_query, sqlite_path=None):
        """
        Execute SQL query and return DataFrame.
        
        Args:
            sql_query: SQL query string
            sqlite_path: Path to SQLite database
        
        Returns:
            tuple: (df, error_msg) where df is pandas DataFrame or None, error_msg is error string or None
        """
        cursor = self.conns[sqlite_path].cursor()
        try:
            cursor.execute(sql_query)
            all_rows = cursor.fetchall()
            columns = [desc[0] for desc in cursor.description]
            df = pd.DataFrame(all_rows, columns=columns)
            return df, None
        except Exception as e:
            return None, f"##ERROR## {str(e)}"
        finally:
            try:
                cursor.close()
            except Exception as e:
                print("Failed to close cursor:", e)

    def execute_sql_api(self, sql_query, sqlite_path, save_path=None, max_len=30000, timeout=600, return_row_num=False):
        """Execute SQL query. Only SQLite is supported for BIRD dataset."""
        if not sqlite_path or sqlite_path == "":
            error_msg = "sqlite_path is required for BIRD dataset"
            if return_row_num:
                return {"status": "error", "error_msg": f"##ERROR## {error_msg}\n"}, -1
            else:
                return {"status": "error", "error_msg": f"##ERROR## {error_msg}\n"}
        
        if sqlite_path not in self.conns.keys():
            self.start_db_sqlite(sqlite_path)
        result = self.execute_sqlite_with_timeout(sql_query, save_path, max_len, sqlite_path, timeout=timeout, return_row_num=return_row_num)

        if return_row_num:
            if isinstance(result, tuple):
                result_value, row_num = result
            else:
                result_value = result
                row_num = -1
            
            if "##ERROR##" in str(result_value):
                return {"status": "error", "error_msg": str(result_value)}, -1
            else:
                return str(result_value), row_num
        else:
            if isinstance(result, tuple):
                result_value = result[0]
            else:
                result_value = result
            
            if "##ERROR##" in str(result_value):
                return {"status": "error", "error_msg": str(result_value)}
            else:
                return str(result_value)

    def execute_sqlite_with_timeout(self, sql_query, save_path, max_len, sqlite_path, timeout=600, return_row_num=False):
        try:
            result = func_timeout(timeout, self.exec_sql_sqlite, args=(sql_query, save_path, max_len, sqlite_path, return_row_num))
            if return_row_num:
                return result  # Already a tuple (result, row_count)
            else:
                return str(result) if isinstance(result, tuple) else str(result)
        except FunctionTimedOut:
            print(f"##ERROR## {sql_query} Timed out")
            if return_row_num:
                return {"status": "error", "error_msg": f"##ERROR## {sql_query} Timed out\n"}, -1
            return {"status": "error", "error_msg": f"##ERROR## {sql_query} Timed out\n"}
        except Exception as e:
            print(f"##ERROR## {sql_query} Exception: {e}")
            if return_row_num:
                return {"status": "error", "error_msg": f"##ERROR## {sql_query} Exception: {e}\n"}, -1
            return {"status": "error", "error_msg": f"##ERROR## {sql_query} Exception: {e}\n"}
    
    def execute_sql_api_df(self, sql_query, sqlite_path, timeout=600):
        """
        Execute SQL query and return DataFrame.
        
        Args:
            sql_query: SQL query string
            sqlite_path: Path to SQLite database
            timeout: Timeout in seconds
        
        Returns:
            tuple: (df, error_msg) where df is pandas DataFrame or None, error_msg is error string or None
        """
        if not sqlite_path or sqlite_path == "":
            error_msg = "sqlite_path is required for BIRD dataset"
            return None, f"##ERROR## {error_msg}\n"
        
        if sqlite_path not in self.conns.keys():
            self.start_db_sqlite(sqlite_path)
        
        try:
            result = func_timeout(timeout, self.exec_sql_sqlite_df, args=(sql_query, sqlite_path))
            return result  # (df, error_msg)
        except FunctionTimedOut:
            print(f"##ERROR## {sql_query} Timed out")
            return None, f"##ERROR## {sql_query} Timed out\n"
        except Exception as e:
            print(f"##ERROR## {sql_query} Exception: {e}")
            return None, f"##ERROR## {sql_query} Exception: {e}\n"
