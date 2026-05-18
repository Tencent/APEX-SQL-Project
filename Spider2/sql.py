import sqlite3
import io
import csv
from utils import hard_cut, get_random_snowflake_credential
import snowflake.connector
import json
import pandas as pd
from func_timeout import func_timeout, FunctionTimedOut
import time

class SqlEnv:
    def __init__(self):
        self.conns = {}

    def get_rows(self, cursor, max_len):
        rows = []
        current_len = 0
        for row in cursor:
            row_str = str(row)
            rows.append(row)
            if current_len + len(row_str) > max_len:
                break
            current_len += len(row_str)
        return rows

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
            # print(f"sqlite_path: {sqlite_path}, (self.conns): {self.conns.keys()}")

    def start_db_sf(self, ex_id, db_id):
        if ex_id not in self.conns.keys():
            snowflake_credential = get_random_snowflake_credential()

            max_retries = 3
            retry_delay = 2  # seconds
            
            for attempt in range(max_retries):
                try:
                    self.conns[ex_id] = snowflake.connector.connect(database=db_id, **snowflake_credential)
                    # print(f"[Snowflake] Connected successfully for {ex_id}")
                    break
                except Exception as e:
                    if attempt < max_retries - 1:
                        # print(f"[Snowflake] Connection attempt {attempt + 1} failed for {ex_id}: {str(e)[:100]}")
                        # print(f"[Snowflake] Retrying in {retry_delay} seconds...")
                        import time
                        time.sleep(retry_delay)
                        retry_delay *= 2  # Exponential backoff
                    else:
                        print(f"[Snowflake] All {max_retries} connection attempts failed for {ex_id}: db_id {db_id}. credential {snowflake_credential}")
                        raise  # Re-raise the exception after all retries fail

    def close_db(self):
        # print("Close DB")
        for key, conn in list(self.conns.items()):
            try:
                if conn:
                    conn.close()
                    # print(f"Connection {key} closed.")
                    del self.conns[key]
            except Exception as e:
                print(f"When closing DB for {key}: {e}")

    def exec_sql_sqlite(self, sql_query, save_path=None, max_len=30000, sqlite_path=None):
        cursor = self.conns[sqlite_path].cursor()
        try:
            cursor.execute(sql_query)
            column_info = cursor.description
            rows = self.get_rows(cursor, max_len)
            columns = [desc[0] for desc in column_info]
        except Exception as e:
            return "##ERROR##"+str(e)
        finally:
            try:
                cursor.close()
            except Exception as e:
                print("Failed to close cursor:", e)

        if not rows:
            return "No data found for the specified query.\n"
        else:
            csv_content = self.get_csv(columns, rows)
            if save_path:
                with open(save_path, 'w', newline='') as f:
                    f.write(csv_content)
                return 0
            else:
                return hard_cut(csv_content, max_len)
            
    def exec_sql_sf(self, sql_query, save_path, max_len, ex_id, return_row_num=False):
        # Add retry mechanism, only retry on network errors (Max retries exceeded)
        max_retries = 5
        retry_delay = 1  # seconds
        
        for attempt in range(max_retries):
            try:
                with self.conns[ex_id].cursor() as cursor:
                    cursor.execute(sql_query)
                    column_info = cursor.description
                    
                    # rows = self.get_rows(cursor, max_len)
                    results = cursor.fetchall()
                    columns = [desc[0] for desc in column_info]
                # Break out of retry loop on successful execution
                break
            except Exception as e:
                error_str = "##ERROR##"+str(e)
                error_msg = str(e)
                
                # Only retry on errors containing "Max retries exceeded" (network or rate limit issues)
                # Other errors (e.g. SQL compilation errors) return immediately without retry
                should_retry = "Max retries exceeded" in error_msg
                
                if not should_retry or attempt == max_retries - 1:
                    # Not a retryable error, or max retries reached, return error directly
                    if return_row_num:
                        return error_str, -1
                    else:
                        return error_str
                
                # Wait before retrying
                time.sleep(retry_delay)
                retry_delay *= 1.5  # Exponential backoff
                # Optional: print retry info
                # print(f"[Snowflake] SQL execution attempt {attempt + 1} failed for {ex_id}: {str(e)[:100]}")
                # print(f"[Snowflake] Retrying in {retry_delay} seconds...")

        csv_content = pd.DataFrame(results, columns=columns)
        if save_path:
            csv_content.to_csv(save_path, index=False)
            if return_row_num:
                return 0, len(csv_content)
            else:
                return 0
        else:
            if return_row_num:
                return hard_cut(csv_content, max_len), len(csv_content)
            else:
                return hard_cut(csv_content, max_len)

    def execute_sql_api(self, sql_query, ex_id, db_id, save_path=None, api="snowflake", max_len=30000, sqlite_path=None, timeout=300, return_row_num=False):
        if api == "snowflake":
            if ex_id not in self.conns.keys():
                self.start_db_sf(ex_id, db_id)
            if return_row_num:
                result, row_num = self.exec_sql_sf(sql_query, save_path, max_len, ex_id, return_row_num=return_row_num)
            else:
                result = self.exec_sql_sf(sql_query, save_path, max_len, ex_id)
        elif api == "sqlite":
            if sqlite_path not in self.conns.keys():
                self.start_db_sqlite(sqlite_path)
            result = self.execute_sqlite_with_timeout(sql_query, save_path, max_len, sqlite_path, timeout=300)
            row_num = -1

        if "##ERROR##" in str(result):
            if return_row_num:
                return {"status": "error", "error_msg": str(result)}, -1
            else:
                return {"status": "error", "error_msg": str(result)}
        else:
            if return_row_num:
                return str(result), row_num
            else:
                return str(result)

    def execute_sqlite_with_timeout(self, sql_query, save_path, max_len, sqlite_path, timeout=300):
        try:
            result = func_timeout(timeout, self.exec_sql_sqlite, args=(sql_query, save_path, max_len, sqlite_path))
            return str(result)
        except FunctionTimedOut:
            print(f"##ERROR## {sql_query} Timed out")
            return {"status": "error", "error_msg": f"##ERROR## {sql_query} Timed out\n"}
        except Exception as e:
            print(f"##ERROR## {sql_query} Exception: {e}")
            return {"status": "error", "error_msg": f"##ERROR## {sql_query} Exception: {e}\n"}
