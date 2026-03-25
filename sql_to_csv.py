"""
SQL executor and CSV exporter — runs queries against MSSQL and optionally
exports results to CSV files.
"""

import os
import datetime
import pymssql
import pandas as pd
from config import DB_CONFIG, OUTPUT_DIR


def execute_query(sql: str) -> pd.DataFrame:
    """Execute a SELECT query and return results as a DataFrame."""
    conn = pymssql.connect(**DB_CONFIG)
    try:
        df = pd.read_sql(sql, conn)
    finally:
        conn.close()
    return df


def export_to_csv(df: pd.DataFrame, filename: str = None) -> str:
    """Export a DataFrame to CSV and return the file path."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if filename is None:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"query_{ts}.csv"

    if not filename.endswith(".csv"):
        filename += ".csv"

    path = os.path.join(OUTPUT_DIR, filename)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def run_and_export(sql: str, filename: str = None) -> tuple[pd.DataFrame, str]:
    """Execute query, export to CSV, return (DataFrame, csv_path)."""
    df = execute_query(sql)
    path = export_to_csv(df, filename)
    return df, path


if __name__ == "__main__":
    sql = input("SQL: ")
    df = execute_query(sql)
    print(f"\n{len(df)} rows returned:")
    print(df.to_string(max_rows=20))
