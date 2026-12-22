"""CSV-based expense recording, validation, categorization and reporting."""
from __future__ import annotations

import argparse
import csv
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")  # Generate charts without requiring a desktop display.
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIELDS = ["transaction_id", "date", "description", "amount", "category"]
RULES = {
    "Food": ("grocery", "groceries", "restaurant", "lunch", "dinner", "breakfast", "coffee", "swiggy", "zomato"),
    "Transport": ("metro", "bus", "cab", "uber", "ola", "fuel", "petrol", "train", "parking"),
    "Housing": ("rent", "maintenance"),
    "Utilities": ("electricity", "water bill", "internet", "mobile recharge", "gas bill"),
    "Shopping": ("clothing", "shoes", "shopping", "amazon"),
    "Health": ("doctor", "pharmacy", "medicine", "hospital"),
    "Education": ("course", "book", "exam fee", "tuition"),
    "Entertainment": ("movie", "cinema", "netflix", "concert"),
}
CATEGORIES = [*RULES, "Other"]


def categorize(description: str) -> str:
    """Suggest the first category matching a keyword; otherwise use Other."""
    import re
    for category, words in RULES.items():
        if any(re.search(r"\b" + re.escape(word) + r"\b", description.lower()) for word in words):
            return category
    return "Other"


def normalize(row: dict) -> dict:
    """Validate and standardize one row; raise ValueError for invalid data."""
    txid = str(row.get("transaction_id", "")).strip()
    description = str(row.get("description", "")).strip()
    if not txid or not description:
        raise ValueError("Missing transaction ID or description")
    raw_date = str(row.get("date", "")).strip()
    try:
        parsed_date = date.fromisoformat(raw_date)
        if raw_date != parsed_date.isoformat() or not 1678 <= parsed_date.year <= 2261:
            raise ValueError
    except ValueError:
        raise ValueError("Date must be a valid YYYY-MM-DD date (year 1678–2261)") from None
    try:
        amount = Decimal(str(row.get("amount", "")).strip())
        if not amount.is_finite() or amount <= 0 or amount != amount.quantize(Decimal("0.01")):
            raise ValueError
        # Limit unusually large amounts so integer-based summaries stay safe.
        if amount > Decimal("999999999.99"):
            raise ValueError
    except (InvalidOperation, ValueError):
        raise ValueError("Amount must be positive with no more than two decimal places") from None
    raw_category = str(row.get("category", "")).strip()
    category_map = {c.lower(): c for c in CATEGORIES}
    if raw_category and raw_category.lower() not in category_map:
        raise ValueError("Unknown category: " + raw_category)
    category = category_map.get(raw_category.lower(), categorize(description))
    return {"transaction_id": txid, "date": parsed_date.isoformat(),
            "description": description, "amount": f"{amount:.2f}", "category": category}


def write_csv(path: Path, rows: list[dict], fields: list[str] = FIELDS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_and_clean(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize CSV rows, retain first valid transaction ID, report rejections."""
    valid, rejected, seen = [], [], set()
    if path.exists():
        raw = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        missing = set(FIELDS) - set(raw.columns)
        if missing:
            raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
        for i, row in enumerate(raw.to_dict("records"), start=2):
            try:
                record = normalize(row)
                if record["transaction_id"] in seen:
                    raise ValueError("Duplicate transaction ID")
                seen.add(record["transaction_id"])
                valid.append(record)
            except ValueError as exc:
                rejected.append({**row, "csv_line": i, "reason": str(exc)})
    clean = pd.DataFrame(valid, columns=FIELDS)
    clean["date"] = pd.to_datetime(clean["date"], format="%Y-%m-%d", errors="raise")
    # Integer paise prevents rounding drift when aggregating currency.
    clean["paise"] = clean["amount"].map(lambda v: int(Decimal(v) * 100)).astype("int64")
    clean["amount"] = clean["paise"] / 100
    return clean.sort_values(["date", "transaction_id"]).reset_index(drop=True), pd.DataFrame(
        rejected, columns=[*FIELDS, "csv_line", "reason"])


def add_expense(path: Path, when: str, description: str, amount: str, category: str = "") -> dict:
    record = normalize({"transaction_id": uuid4().hex[:12], "date": when,
                        "description": description, "amount": amount, "category": category})
    if path.exists():
        # Check schema without rewriting or discarding previous raw rows.
        with path.open(newline="", encoding="utf-8-sig") as file:
            if next(csv.reader(file), []) != FIELDS:
                raise ValueError("CSV header must match " + ", ".join(FIELDS))
        with path.open("a", newline="", encoding="utf-8") as file:
            csv.DictWriter(file, fieldnames=FIELDS).writerow(record)
    else:
        write_csv(path, [record])
    return record


def filter_expenses(frame: pd.DataFrame, month: str | None = None,
                    category: str | None = None) -> pd.DataFrame:
    result = frame.copy()
    if month:
        try:
            parsed = date.fromisoformat(month + "-01")
            if month != parsed.strftime("%Y-%m"):
                raise ValueError
        except ValueError:
            raise ValueError("Month must be YYYY-MM") from None
        result = result[result["date"].dt.strftime("%Y-%m") == month]
    if category:
        if category not in CATEGORIES:
            raise ValueError("Invalid category")
        result = result[result["category"] == category]
    return result


def summaries(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    category = frame.groupby("category", as_index=False)["paise"].sum().sort_values(
        "paise", ascending=False)
    category["amount_inr"] = category["paise"] / 100
    total = int(frame["paise"].sum())
    category["share_percent"] = (category["paise"] * 100 / total).round(2) if total else 0.0
    monthly = frame.assign(month=frame["date"].dt.to_period("M").astype(str)).groupby(
        "month", as_index=False)["paise"].sum().sort_values("month")
    monthly["amount_inr"] = monthly["paise"] / 100
    return category.drop(columns="paise"), monthly.drop(columns="paise")


def build_report(frame: pd.DataFrame, rejected: pd.DataFrame, output: Path) -> dict:
    """Export CSV summaries and a chart; return key metrics."""
    output.mkdir(parents=True, exist_ok=True)
    categories, monthly = summaries(frame)
    frame[FIELDS].to_csv(output / "cleaned_expenses.csv", index=False, float_format="%.2f")
    rejected.to_csv(output / "rejected_rows.csv", index=False)
    categories.to_csv(output / "category_summary.csv", index=False, float_format="%.2f")
    monthly.to_csv(output / "monthly_summary.csv", index=False, float_format="%.2f")
    total = int(frame["paise"].sum()) / 100
    metrics = {"transactions": len(frame), "total_inr": total, "rejected_rows": len(rejected),
               "largest_category": str(categories.iloc[0]["category"]) if len(categories) else "N/A"}
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#CBD5E1",
                         "text.color": "#172B4D", "axes.labelcolor": "#475569",
                         "xtick.color": "#475569", "ytick.color": "#475569"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7), facecolor="#F8FAFC")
    fig.subplots_adjust(left=.14, right=.97, bottom=.17, top=.73, wspace=.37)
    fig.text(.06, .94, "Expense analysis", fontsize=25, weight="bold")
    fig.text(.06, .86, f"{len(frame)} transactions  |  INR {total:,.2f} total  |  {len(rejected)} rejected rows",
             fontsize=12, color="#475569")
    for ax in axes:
        ax.set_facecolor("#F8FAFC")
        ax.set_axisbelow(True)
    ax = axes[0]
    ax.set_title("Spending by category", loc="left", weight="bold", pad=15)
    if len(categories):
        plot = categories.iloc[::-1]
        ax.barh(plot["category"], plot["amount_inr"], color="#187B87")
        ax.set_xlabel("Amount (INR)")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="x", color="#E2E8F0")
    else:
        ax.text(.5, .5, "No matching records", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    ax = axes[1]
    ax.set_title("Monthly spending", loc="left", weight="bold", pad=15)
    if len(monthly):
        ax.plot(monthly["month"], monthly["amount_inr"], color="#4659A8", marker="o", linewidth=2.5)
        ax.fill_between(monthly["month"], monthly["amount_inr"], color="#4659A8", alpha=.10)
        ax.set_ylabel("Amount (INR)")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_ylim(bottom=0)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", color="#E2E8F0")
    else:
        ax.text(.5, .5, "No matching records", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    fig.savefig(output / "expense_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=ROOT / "data" / "expenses.csv",
                        help="Path to expense CSV (default: data/expenses.csv)")
    commands = parser.add_subparsers(dest="command", required=True)
    add = commands.add_parser("add", help="Record a new expense")
    add.add_argument("--date", default=date.today().isoformat())
    add.add_argument("--description", required=True)
    add.add_argument("--amount", required=True, help="Positive amount in INR")
    add.add_argument("--category", choices=CATEGORIES)
    listing = commands.add_parser("list", help="View validated transactions")
    report = commands.add_parser("report", help="Export CSV reports and charts")
    for command in (listing, report):
        command.add_argument("--month", help="Filter by YYYY-MM")
        command.add_argument("--category", choices=CATEGORIES)
    report.add_argument("--output", type=Path, default=ROOT / "reports")
    demo = commands.add_parser("demo", help="Run analysis of included synthetic sample")
    demo.add_argument("--output", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    try:
        if args.command == "add":
            record = add_expense(args.file, args.date, args.description, args.amount, args.category or "")
            print("Expense recorded:", record)
            return
        path = ROOT / "data" / "sample_expenses.csv" if args.command == "demo" else args.file
        if not path.exists():
            parser.error(f"Expense file does not exist: {path}. Use the add command or demo first.")
        frame, rejected = load_and_clean(path)
        if args.command != "demo":
            frame = filter_expenses(frame, args.month, args.category)
        if args.command == "list":
            print(frame[FIELDS].to_string(index=False) if len(frame) else "No matching expenses.")
            print(f"Rejected rows in source file: {len(rejected)}")
            return
        result = build_report(frame, rejected, args.output)
        print(f"Transactions: {result['transactions']} | Total: INR {result['total_inr']:,.2f}")
        print(f"Largest category: {result['largest_category']} | Rejected source rows: {result['rejected_rows']}")
        print("Reports saved to:", args.output.resolve())
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
