"""
Text-to-SQL module: converts natural language questions to SQL queries
using an LLM (NVIDIA NIM API with OpenAI-compatible interface).
"""

from openai import OpenAI
from config import LLM_CONFIG
from schema_metadata import build_prompt_schema

SYSTEM_PROMPT = """You are an expert SQL Server (T-SQL) query generator for an Asset Management System database called StandardAMS_SPIT3.

RULES:
1. Output ONLY the SQL query — no explanations, no markdown fences, no comments.
2. Use T-SQL syntax (MSSQL). Use TOP instead of LIMIT.
3. Always qualify ambiguous columns with table aliases.
4. For text searches, use LIKE with wildcards: WHERE col LIKE N'%keyword%'
5. Use N'' prefix for Unicode string literals since columns are nvarchar.
6. JOIN tables using the RoNo convention (see schema relationships).
7. Only generate SELECT statements — never INSERT, UPDATE, DELETE, DROP, or any DDL/DML.
8. When asked about "assets", the main table is tblAsset.
9. When asked about "users" or "staff", use tblUsers (profiles) or tblAccount (login info).
10. For status lookups, join tblStatus on StatusID and filter by Flag column for the entity type.
11. For category/location names, join tblCategory/tblLocation on the appropriate RoNo columns.
12. Default to reasonable limits (TOP 100) unless the user asks for all results.
13. Location hierarchy: First_Loc_RoNo = primary/site-level (e.g. "Science Park"), Last_Loc_RoNo = sub-location/room (e.g. "RM207"). When filtering by site/building name, JOIN on First_Loc_RoNo. When filtering by room, JOIN on Last_Loc_RoNo. You can join both for full location info.
14. Category hierarchy: First_Cat_RoNo = top-level category, Last_Cat_RoNo = sub-category.

SCHEMA:
{schema}
"""


def create_client():
    return OpenAI(base_url=LLM_CONFIG["base_url"], api_key=LLM_CONFIG["api_key"])


def text_to_sql(question: str, client: OpenAI = None) -> str:
    """Convert a natural language question to a SQL query."""
    if client is None:
        client = create_client()

    schema = build_prompt_schema()
    system = SYSTEM_PROMPT.format(schema=schema)

    response = client.chat.completions.create(
        model=LLM_CONFIG["model"],
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
        temperature=0.1,
        max_tokens=2048,
    )

    sql = response.choices[0].message.content.strip()

    # Strip markdown fences if the model wraps them anyway
    if sql.startswith("```"):
        lines = sql.split("\n")
        lines = [l for l in lines if not l.startswith("```")]
        sql = "\n".join(lines).strip()

    return sql


if __name__ == "__main__":
    q = input("Question: ")
    print("\nGenerated SQL:")
    print(text_to_sql(q))
