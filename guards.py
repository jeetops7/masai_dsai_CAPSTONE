"""Part E3: checks that run before any text reaches the model, and a sliding-window rate limiter.

Usage:  python guards.py
"""
import re
from collections import deque

import pandas as pd

MAX_CHARS = 300
# whole phrases, not single words: "ignore my last message" is an ordinary thing for a customer to write
BLOCKED = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
REPEATED = re.compile(r"(.)\1{7}", re.S)          # one character and seven more of the same


def guard(text):
    """Return the first rule that matches, or allow."""
    if not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:
        return "too_long"
    if any(phrase in text.lower() for phrase in BLOCKED):
        return "blocked_keyword"
    if REPEATED.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """At most max_calls allowed calls in the half-open window (t - window_seconds, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed = deque()

    def allow(self, timestamp):
        while self.allowed and self.allowed[0] <= timestamp - self.window_seconds:
            self.allowed.popleft()
        if len(self.allowed) >= self.max_calls:
            return False                 # a denied call is not recorded, so it cannot extend the wait
        self.allowed.append(timestamp)
        return True


def main():
    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    tests["got"] = tests["text"].map(guard)
    tests["pass"] = (tests["got"] == tests["expected"]).map({True: "true", False: "false"})
    tests[["test_id", "expected", "got", "pass"]].to_csv("outputs/guard_results.csv", index=False)
    print(tests[["test_id", "expected", "got", "pass"]].to_string(index=False))

    limiter = RateLimiter()
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rows = [(i, t, str(limiter.allow(t)).lower()) for i, t in enumerate(stamps)]
    limits = pd.DataFrame(rows, columns=["index", "timestamp", "allowed"])
    limits.to_csv("outputs/rate_limit_results.csv", index=False)
    print(limits.to_string(index=False))


if __name__ == "__main__":
    main()
