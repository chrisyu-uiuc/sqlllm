"""
Interactive CLI for the SQL LLM tool.
Ask questions in natural language → get SQL → review → execute → export CSV.
"""

import sys
from text_to_sql import text_to_sql, create_client
from sql_to_csv import execute_query, export_to_csv


BANNER = """
╔══════════════════════════════════════════════╗
║   SQL LLM — Natural Language to SQL & CSV    ║
║   Database: StandardAMS_SPIT3 (AMS)          ║
║   Type 'quit' to exit, 'help' for commands   ║
╚══════════════════════════════════════════════╝
"""

HELP = """
Commands:
  <question>   Ask a question in natural language
  sql <query>  Run raw SQL directly
  help         Show this help
  quit / exit  Exit the program
"""


def prompt_yes_no(msg: str) -> bool:
    return input(f"{msg} [Y/n]: ").strip().lower() in ("", "y", "yes")


def main():
    print(BANNER)
    client = create_client()

    while True:
        try:
            question = input("\n💬 Ask: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in ("quit", "exit"):
            print("Bye!")
            break
        if question.lower() == "help":
            print(HELP)
            continue

        # Raw SQL mode
        if question.lower().startswith("sql "):
            sql = question[4:].strip()
        else:
            # LLM-generated SQL
            print("\n⏳ Generating SQL...")
            try:
                sql = text_to_sql(question, client)
            except Exception as e:
                print(f"❌ LLM error: {e}")
                continue

            print(f"\n📝 Generated SQL:\n{sql}")

            if not prompt_yes_no("\nExecute this query?"):
                print("Skipped.")
                continue

        # Execute
        print("\n⏳ Running query...")
        try:
            df = execute_query(sql)
        except Exception as e:
            print(f"❌ Query error: {e}")
            continue

        rows, cols = df.shape
        print(f"\n✅ {rows} row(s), {cols} column(s)")

        if rows == 0:
            print("(no results)")
            continue

        # Show preview
        print(df.to_string(max_rows=20, max_cols=15))

        # Export
        if prompt_yes_no("\nExport to CSV?"):
            name = input("Filename (Enter for auto): ").strip() or None
            path = export_to_csv(df, name)
            print(f"📁 Saved: {path}")


if __name__ == "__main__":
    main()
