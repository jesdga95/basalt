#!/usr/bin/env python3
"""Publish the community run files as the snapshot the landing page serves (stdlib only).

    community_sync.py [DIR]       DIR is docs/community by default

Validates the run files, builds the whole answer of the landing page's /api/runs, {"preset", "runs"} with the runs
ordered by date and then id, and writes it as one object (SNAPSHOT_KEY in the R2 bucket SNAPSHOT_BUCKET), which the
landing Worker serves. It is rebuilt from the files on every run, so there is no drift and no diff logic. An object put
replaces the old one whole, so a reader gets one snapshot or the other, and R2 objects have no practical size limit.

It reads two settings from the environment and fails without them: CLOUDFLARE_R2_TOKEN (an R2 token with Object Read &
Write on the SNAPSHOT_BUCKET bucket) and CLOUDFLARE_ACCOUNT_ID. Nothing it prints holds the token.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_benchmarks as cb  # noqa: E402

R2_API = "https://api.cloudflare.com/client/v4/accounts/{account}/r2/buckets/{bucket}/objects/{key}"
SNAPSHOT_BUCKET = "basalt-community"          # the landing Worker's R2 binding points at this bucket and key
SNAPSHOT_KEY = "runs.json"
ENV = ("CLOUDFLARE_R2_TOKEN", "CLOUDFLARE_ACCOUNT_ID")
RETRIES = 4


def stored_row(row):
    """The row as the snapshot holds it: the registry's label for a pack it could not identify is "Unknown", and a run
    file from before that wrote it in lower case."""
    return {**row, "quant": "Unknown"} if row.get("quant") == "unknown" else row


def run_rows(runs):
    """[(id, model, data)] for the (relative path, row) pairs of check_benchmarks.check_dir: data is the row as compact JSON
    (stored_row's)."""
    return [(Path(rel).stem, row["model"], json.dumps(stored_row(row), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
            for rel, row in runs]


def snapshot(preset, rows):
    """The bytes the landing Worker serves for /api/runs: {"preset", "runs"}, the runs ordered by date and then id. Each
    run is its stored JSON, unchanged."""
    ordered = sorted(rows, key=lambda r: (json.loads(r[2]).get("date") or "", r[0]))
    return ('{"preset":' + json.dumps(preset, ensure_ascii=False) + ',"runs":[' + ",".join(r[2] for r in ordered) + "]}").encode("utf-8")


class R2:
    """Object writes through the R2 REST API, retried on 429, 5xx and network errors."""

    def __init__(self, account, token, opener=None, sleep=time.sleep):
        self.account, self.token = account, token
        self.opener, self.sleep = opener or urllib.request.urlopen, sleep

    def put(self, bucket, key, body, content_type="application/json; charset=utf-8"):
        """Anything but success raises RuntimeError with Cloudflare's own error messages (never the request's headers)."""
        url = R2_API.format(account=self.account, bucket=bucket, key=urllib.parse.quote(key, safe=""))
        for attempt in range(RETRIES + 1):
            req = urllib.request.Request(url, data=body, method="PUT",
                                         headers={"Authorization": "Bearer " + self.token, "Content-Type": content_type})
            try:
                with self.opener(req, timeout=60) as resp:
                    answer = json.load(resp)
            except urllib.error.HTTPError as e:
                try:
                    answer = json.load(e)
                except ValueError:
                    answer = {}
                finally:
                    e.close()
                if e.code in (429, 500, 502, 503, 504) and attempt < RETRIES:
                    self.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"R2 answered HTTP {e.code}: {self.errors(answer)}") from None
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                if attempt < RETRIES:
                    self.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"R2 request failed: {getattr(e, 'reason', e)}") from None
            if not answer.get("success"):
                raise RuntimeError(f"R2 refused the request: {self.errors(answer)}")
            return
        raise RuntimeError("R2 request failed")

    @staticmethod
    def errors(answer):
        msgs = [str(e.get("message", e)) if isinstance(e, dict) else str(e) for e in answer.get("errors") or []]
        return "; ".join(msgs) or "no error message"


def sync(r2, preset, rows, log=print):
    """Write the snapshot. Returns its size in bytes."""
    body = snapshot(preset, rows)
    r2.put(SNAPSHOT_BUCKET, SNAPSHOT_KEY, body)
    log(f"community snapshot: {SNAPSHOT_BUCKET}/{SNAPSHOT_KEY} written, {len(rows)} runs, {len(body)} bytes")
    return len(body)


def main(argv):
    root = argv[1] if len(argv) > 1 else cb.DEFAULT_DIR
    missing = [k for k in ENV if not os.environ.get(k)]
    if missing:
        print("missing setting(s): " + ", ".join(missing))
        return 2
    problems, runs = cb.check_dir(root)
    if problems:
        print("\n".join(problems))
        print("the run files are not valid; nothing was synced")
        return 1
    preset = cb.loads_strict(cb.read_text(os.path.join(root, cb.PRESET_FILE)))["preset"]
    r2 = R2(os.environ["CLOUDFLARE_ACCOUNT_ID"], os.environ["CLOUDFLARE_R2_TOKEN"])
    try:
        sync(r2, preset, run_rows(runs))
    except RuntimeError as e:
        print(f"sync failed: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
