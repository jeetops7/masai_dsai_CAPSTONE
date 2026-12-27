"""Part A, Task 4: a small schema validator. It only reports; it never fixes or normalises a value."""

MISSING = {"", "NA", "null", "None"}

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def is_missing(value):
    return value is None or str(value).strip() in MISSING


def safe_int(value):
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def safe_float(value):
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


CONVERT = {"int": safe_int, "float": safe_float, "str": lambda v: v}


def validate_record(record, schema):
    """Return the list of (field, rule) pairs that the record breaks."""
    problems = []
    for field, rules in schema.items():
        value = record.get(field)
        if is_missing(value):
            if rules.get("required"):
                problems.append((field, "required"))
            continue
        value = CONVERT[rules["type"]](value)
        if value is None:
            problems.append((field, "type"))
            continue
        if "min" in rules and value < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and value > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems


def summarise(records, schema, stage):
    """Count violations per (field, rule) and the rows with at least one, as report rows."""
    counts, bad_rows = {}, 0
    for record in records:
        problems = validate_record(record, schema)
        bad_rows += bool(problems)
        for pair in problems:
            counts[pair] = counts.get(pair, 0) + 1
    rows = [(stage, field, rule, n) for (field, rule), n in sorted(counts.items())]
    rows.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return rows
