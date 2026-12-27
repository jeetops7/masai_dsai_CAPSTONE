"""Part A, Task 2: pull every ticket out of the paginated, rate-limited ticket service.

Usage:  python part_a_ingest.py        -> writes outputs/ingest_report.json
part_a_clean.py imports fetch_all() from here, so tickets always arrive through the API.
"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_FAILURES = 5     # consecutive failures allowed on one page


def auth_headers():
    # the token is only ever read here; it is never printed or stored in stats
    return {"Authorization": "Bearer " + os.environ.get("CARE_API_TOKEN", "demo-key")}


def new_stats():
    return {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0, "waits": []}


def get_page(api, page, per_page, headers, sleep, stats):
    """Return the rows of one page. Retries 429 and timeouts, never retries 400 or 401."""
    failures = 0
    while True:
        stats["api_calls"] += 1
        retry_after = None
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
        else:
            if resp.ok:
                return resp.json()
            if resp.status_code != 429:
                # 400 / 401 mean the request itself is wrong, so asking again cannot help
                raise RuntimeError("ticket API answered HTTP %d on page %d" % (resp.status_code, page))
            stats["rate_limited_429"] += 1
            retry_after = resp.headers.get("Retry-After")

        failures += 1
        if failures >= MAX_FAILURES:
            raise RuntimeError("page %d failed %d times in a row" % (page, failures))
        wait = float(retry_after) if retry_after is not None else 2 ** (failures - 1)
        stats["waits"].append(wait)
        sleep(wait)


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Walk the pages until the first empty one. Returns (unique rows, stats)."""
    stats = new_stats()
    headers = auth_headers()
    raw, page = [], 1
    while True:
        batch = get_page(api, page, per_page, headers, sleep, stats)
        if not batch:
            break
        stats["pages_with_data"] += 1
        raw.extend(batch)
        page += 1

    # records inserted while paging are delivered twice: keep the first copy of each id
    unique = {}
    for row in raw:
        unique.setdefault(row["ticket_id"], row)
    rows = list(unique.values())

    stats["raw_rows_fetched"] = len(raw)
    stats["unique_tickets"] = len(rows)
    stats["duplicates_removed"] = len(raw) - len(rows)
    stats["simulated_wait_seconds"] = sum(stats["waits"])
    return rows, stats


def probe_auth_failure():
    """Call a fresh API without the header and see what our own error handling does with the 401."""
    stats = new_stats()
    try:
        get_page(MockTicketAPI(), 1, 50, None, lambda s: None, stats)
    except RuntimeError as err:
        status = int(str(err).split("HTTP ")[1].split()[0])
        return status, stats["api_calls"] > 1
    raise AssertionError("a call without a token should have been refused")


def main():
    _, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    status, retried = probe_auth_failure()
    keys = ["raw_rows_fetched", "unique_tickets", "duplicates_removed", "api_calls", "pages_with_data",
            "rate_limited_429", "timeouts"]
    report = {k: stats[k] for k in keys}
    report["simulated_wait_seconds"] = int(stats["simulated_wait_seconds"])
    report["auth_failure_status"] = status
    report["auth_failure_retried"] = retried
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(report)


if __name__ == "__main__":
    main()
