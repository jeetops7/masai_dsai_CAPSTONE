"""Part E1: the extraction contract. CONTRACT is the single definition; the prompt and the checker both read it."""
import json

CONTRACT = {
    "reasoning": {"type": "string", "note": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean"},
    "amount_inr": {"type": "number", "nullable": True},
}

TYPE_TESTS = {
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),    # True is an int in Python
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, contract, optional feedback, and always MESSAGE: as the last line."""
    lines = ["Write only valid JSON following this contract", json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    """Strict: the reply is a JSON object or it is a ValueError. Nothing is stripped or repaired."""
    result = json.loads(raw)             # json.JSONDecodeError is a ValueError
    if not isinstance(result, dict):
        raise ValueError("expected a JSON object, got %s" % type(result).__name__)
    return result


def check(result):
    """Return the list of problems; an empty list means the reply keeps the contract."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None and rule.get("nullable"):
            continue
        if not TYPE_TESTS[rule["type"]](value):
            problems.append("%s must be a %s" % (key, rule["type"]))
        elif "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s" % (key, ", ".join(rule["allowed"])))
    return problems
