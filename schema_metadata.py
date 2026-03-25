"""
Schema metadata for StandardAMS_SPIT3 — an Asset Management System (AMS).

This module provides rich metadata about all 44 tables including:
- Table descriptions and business purpose
- Column details (type, nullability)
- Implicit relationships (via RoNo convention — no formal FKs exist)
- Sample row counts for query planning

The RoNo pattern: most tables use a GUID-like `RoNo` (nvarchar(50)) as a
business key. Cross-table references use columns like ARoNo (asset RoNo),
URoNo (user RoNo), TRoNo (operational type RoNo), etc.
"""

import pymssql
from config import DB_CONFIG

# ── Table descriptions ──────────────────────────────────────────────────────

TABLE_DESCRIPTIONS = {
    "DateFlag": "System date range flags controlling enabled/disabled periods.",
    "tblAccount": "User login accounts with credentials, status, and password history.",
    "tblAlert": "Alert configurations per user (e.g. expiry reminders).",
    "tblAsset": "Core asset register — every physical asset with details like name, brand, model, serial number, cost, location, category, purchase info, and status.",
    "tblAssetNoFormat": "Asset number format sections (prefix codes for auto-numbering).",
    "tblAsset_Doc": "Documents attached to assets (certificates, files with validity dates).",
    "tblAsset_Pic": "Photos/images attached to assets (up to 3 pictures plus thumbnail).",
    "tblAsset_Selected": "Assets selected for batch operations (disposal, work orders).",
    "tblAsset_Transfer": "Asset transfer history — tracks location changes with dates and users.",
    "tblAsset_log": "Audit log of all changes made to assets.",
    "tblAutoAssetNo": "Auto-numbering sequences for generating asset numbers.",
    "tblBorrow": "Individual asset borrow records linked to borrow orders.",
    "tblCategory": "Hierarchical asset categories (tree structure via FatherRoNo). Includes depreciation settings.",
    "tblCategory_Cert": "Certificate/document type requirements per category.",
    "tblCompanyPreStatement": "Company/subsidiary pre-statement configuration.",
    "tblDataVersion": "Data version tracking for inventory, location, and category sync.",
    "tblDiscountRate": "Depreciation discount rate lookup table.",
    "tblDisposalApproval": "Individual asset disposal approval records.",
    "tblDisposalModel": "Disposal method types (e.g. scrap, donate, sell).",
    "tblFilePath": "System file path configuration.",
    "tblFundingSource": "Funding sources for asset purchases.",
    "tblGroup": "User groups with hierarchical structure and permission assignments.",
    "tblLabel": "Asset labels (QR codes, barcodes, RFID tags) linked to assets.",
    "tblLabelType": "Label type definitions.",
    "tblLabel_printing": "Label print job records.",
    "tblLocation": "Hierarchical locations (tree structure via FatherRoNo) where assets are placed.",
    "tblMaintenance_history": "Asset maintenance history records.",
    "tblNewsInfo": "System notifications/news items.",
    "tblOperation_log": "System operation audit log (user actions).",
    "tblOperational_Type": "Operation type definitions (multilingual names).",
    "tblOrderNo_Borrow": "Borrow order headers — each order can contain multiple borrowed assets.",
    "tblOrderNo_Disposal": "Disposal order headers — each order can contain multiple disposed assets.",
    "tblPermissionsSubsidiary": "User permission assignments to subsidiaries/units.",
    "tblPrintSetting": "Label printer configuration settings.",
    "tblReturn": "Asset return records (after borrowing) with overdue tracking.",
    "tblRightNo": "Permission/role definitions.",
    "tblStatus": "Status lookup table (used across multiple entities via StatusID/Flag).",
    "tblStockTakeDetails": "Stock-take scan details — individual asset scan results.",
    "tblStockTakeDetailsHistory": "Historical stock-take scan details.",
    "tblStockTake_No": "Stock-take order headers with date ranges and status.",
    "tblSuppliers": "Supplier/vendor master data.",
    "tblUsers": "User profiles (staff name, email, phone, position).",
    "tblVersion": "Application version history.",
    "tbl_Depreciation_rate": "Depreciation rate calculations per asset.",
}

# ── Implicit relationships (no formal FKs in the DB) ───────────────────────

RELATIONSHIPS = [
    # Asset → lookup tables
    ("tblAsset.First_Loc_RoNo", "tblLocation.RoNo", "Asset primary/site-level location (e.g. 'Science Park'). Use this for site/building searches."),
    ("tblAsset.Last_Loc_RoNo", "tblLocation.RoNo", "Asset sub-location / room (e.g. 'RM207'). Use this for room-level searches."),
    ("tblAsset.First_Cat_RoNo", "tblCategory.RoNo", "Asset primary/top-level category"),
    ("tblAsset.Last_Cat_RoNo", "tblCategory.RoNo", "Asset sub-category (more specific)"),
    ("tblAsset.Supplier_RoNo", "tblSuppliers.RoNo", "Asset supplier"),
    ("tblAsset.FundingSource_RoNo", "tblFundingSource.RoNo", "Asset funding source"),
    ("tblAsset.StatusID", "tblStatus.StatusID", "Asset status (join on StatusID, filter Flag='Asset')"),
    ("tblAsset.URoNo", "tblUsers.RoNo", "Asset responsible user"),
    ("tblAsset.UNRoNo", "tblCompanyPreStatement.RoNo", "Asset owning unit/company"),
    ("tblAsset.TRoNo", "tblOperational_Type.RoNo", "Last operation type on asset"),

    # Account → Users/Groups
    ("tblAccount.RoNo", "tblUsers.RoNo", "Account ↔ User profile (same RoNo)"),
    ("tblAccount.GRoNo", "tblGroup.RoNo", "Account group membership"),

    # Labels → Assets
    ("tblLabel.ARoNo", "tblAsset.RoNo", "Label belongs to asset"),
    ("tblLabel.LabelRoNo", "tblLabelType.RoNo", "Label type"),

    # Asset documents/pictures → Assets
    ("tblAsset_Doc.ARoNo", "tblAsset.RoNo", "Document belongs to asset"),
    ("tblAsset_Pic.ARoNo", "tblAsset.RoNo", "Picture belongs to asset"),

    # Borrow flow
    ("tblBorrow.ARoNo", "tblAsset.RoNo", "Borrowed asset"),
    ("tblBorrow.OrderNo", "tblOrderNo_Borrow.OrderNo", "Borrow order (join on OrderNo)"),
    ("tblOrderNo_Borrow.Borrower_RoNo", "tblUsers.RoNo", "Borrower user"),
    ("tblOrderNo_Borrow.Operator_RoNo", "tblUsers.RoNo", "Borrow operator user"),

    # Return flow
    ("tblReturn.ARoNo", "tblAsset.RoNo", "Returned asset"),
    ("tblReturn.OrderNo", "tblOrderNo_Borrow.OrderNo", "Original borrow order"),
    ("tblReturn.BRoNo", "tblBorrow.RoNo", "Original borrow record"),

    # Disposal flow
    ("tblDisposalApproval.ARoNo", "tblAsset.RoNo", "Disposed asset"),
    ("tblDisposalApproval.OrderNo", "tblOrderNo_Disposal.OrderNo", "Disposal order (join on OrderNo)"),
    ("tblDisposalApproval.DisposalModel_RoNo", "tblDisposalModel.RoNo", "Disposal method"),

    # Transfer
    ("tblAsset_Transfer.ARoNo", "tblAsset.RoNo", "Transferred asset"),
    ("tblAsset_Transfer.First_Loc_RoNo", "tblLocation.RoNo", "Transfer from location"),
    ("tblAsset_Transfer.Last_Loc_RoNo", "tblLocation.RoNo", "Transfer to location"),
    ("tblAsset_Transfer.TransferUser_RoNo", "tblUsers.RoNo", "User who performed transfer"),

    # Stock take
    ("tblStockTakeDetails.OrderNo", "tblStockTake_No.OrderNo", "Stock-take order (join on OrderNo)"),
    ("tblStockTakeDetails.ARoNo", "tblAsset.RoNo", "Scanned asset"),
    ("tblStockTakeDetailsHistory.OrderNo", "tblStockTake_No.OrderNo", "Historical stock-take order"),
    ("tblStockTakeDetailsHistory.ARoNo", "tblAsset.RoNo", "Historically scanned asset"),

    # Audit logs
    ("tblAsset_log.ARoNo", "tblAsset.RoNo", "Logged asset"),
    ("tblAsset_log.URoNo", "tblUsers.RoNo", "User who made the change"),
    ("tblOperation_log.URoNo", "tblUsers.RoNo", "User who performed operation"),

    # Category hierarchy
    ("tblCategory.FatherRoNo", "tblCategory.RoNo", "Parent category (self-join)"),

    # Location hierarchy
    ("tblLocation.FatherRoNo", "tblLocation.RoNo", "Parent location (self-join)"),

    # Group hierarchy
    ("tblGroup.FatherGRoNo", "tblGroup.RoNo", "Parent group (self-join)"),

    # Depreciation
    ("tbl_Depreciation_rate.ARoNo", "tblAsset.RoNo", "Depreciation for asset"),

    # Maintenance
    ("tblMaintenance_history.ARoNo", "tblAsset.RoNo", "Maintained asset"),

    # Permissions
    ("tblPermissionsSubsidiary.AccountRoNo", "tblAccount.RoNo", "Permission for account"),
]

# ── Row counts (approximate, for query planning) ───────────────────────────

ROW_COUNTS = {
    "DateFlag": 2, "tblAccount": 10, "tblAlert": 3, "tblAsset": 160,
    "tblAssetNoFormat": 8, "tblAsset_Doc": 3, "tblAsset_Pic": 86,
    "tblAsset_Selected": 4, "tblAsset_Transfer": 141, "tblAsset_log": 4943,
    "tblAutoAssetNo": 4, "tblBorrow": 43, "tblCategory": 26,
    "tblCategory_Cert": 0, "tblCompanyPreStatement": 2, "tblDataVersion": 1,
    "tblDiscountRate": 0, "tblDisposalApproval": 50, "tblDisposalModel": 2,
    "tblFilePath": 3, "tblFundingSource": 5, "tblGroup": 9, "tblLabel": 160,
    "tblLabel_printing": 0, "tblLabelType": 5, "tblLocation": 13,
    "tblMaintenance_history": 21, "tblNewsInfo": 466, "tblOperation_log": 641,
    "tblOperational_Type": 36, "tblOrderNo_Borrow": 97,
    "tblOrderNo_Disposal": 31, "tblPermissionsSubsidiary": 8,
    "tblPrintSetting": 0, "tblReturn": 111, "tblRightNo": 36,
    "tblStatus": 63, "tblStockTakeDetails": 3452,
    "tblStockTakeDetailsHistory": 14351, "tblStockTake_No": 174,
    "tblSuppliers": 4, "tblUsers": 10, "tblVersion": 1,
    "tbl_Depreciation_rate": 56,
}


def get_live_schema():
    """Fetch full column metadata from the database."""
    conn = pymssql.connect(**DB_CONFIG)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT t.TABLE_NAME, c.COLUMN_NAME, c.DATA_TYPE, c.IS_NULLABLE,
               c.CHARACTER_MAXIMUM_LENGTH
        FROM INFORMATION_SCHEMA.TABLES t
        JOIN INFORMATION_SCHEMA.COLUMNS c
          ON t.TABLE_NAME = c.TABLE_NAME AND t.TABLE_SCHEMA = c.TABLE_SCHEMA
        WHERE t.TABLE_TYPE = 'BASE TABLE'
        ORDER BY t.TABLE_NAME, c.ORDINAL_POSITION
    """)
    rows = cursor.fetchall()
    conn.close()

    tables = {}
    for table, col, dtype, nullable, max_len in rows:
        if table not in tables:
            tables[table] = []
        type_str = dtype
        if max_len and max_len > 0:
            type_str += f"({max_len})"
        tables[table].append({
            "name": col,
            "type": type_str,
            "nullable": nullable == "YES",
        })
    return tables


def build_prompt_schema():
    """Build a concise schema description string for the LLM prompt."""
    tables = get_live_schema()
    lines = []

    lines.append("=== DATABASE: StandardAMS_SPIT3 (Asset Management System) ===")
    lines.append("Convention: RoNo = business key (GUID). ARoNo = asset RoNo, URoNo = user RoNo, TRoNo = operation type RoNo.")
    lines.append("")

    for table_name in sorted(tables.keys()):
        desc = TABLE_DESCRIPTIONS.get(table_name, "")
        count = ROW_COUNTS.get(table_name, "?")
        lines.append(f"TABLE {table_name}  -- {desc} (~{count} rows)")

        for col in tables[table_name]:
            null_str = "NULL" if col["nullable"] else "NOT NULL"
            lines.append(f"  {col['name']:40s} {col['type']:20s} {null_str}")
        lines.append("")

    lines.append("=== KEY RELATIONSHIPS (implicit, via RoNo columns) ===")
    for src, dst, desc in RELATIONSHIPS:
        lines.append(f"  {src} -> {dst}  -- {desc}")

    return "\n".join(lines)


if __name__ == "__main__":
    print(build_prompt_schema())
