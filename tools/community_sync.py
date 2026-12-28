#!/usr/bin/env python3
"""Publish the community run files as the snapshot the landing page serves (stdlib and Git, full checkout).

    community_sync.py [DIR]       DIR is docs/community by default

Validates the run files, builds the whole answer of the landing page's /api/runs, {"preset", "runs"} with the runs
ordered by date and then id, and writes it as one object (SNAPSHOT_KEY in the R2 bucket SNAPSHOT_BUCKET), which the
landing Worker serves. It is rebuilt from the files on every run, so there is no drift and no diff logic. An object put
replaces the old one whole, so a reader gets one snapshot or the other, and R2 objects have no practical size limit.

It writes through R2's S3-compatible API, the one a bucket-scoped R2 token works with, signing the request itself (AWS
Signature Version 4). It reads three settings from the environment and fails without them: R2_ACCESS_KEY_ID and
R2_SECRET_ACCESS_KEY (the S3 credentials of an R2 token with Object Read & Write on the SNAPSHOT_BUCKET bucket) and
CLOUDFLARE_ACCOUNT_ID. Nothing it prints holds the secret.
"""
import datetime
import hashlib
import hmac
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_benchmarks as cb  # noqa: E402

R2_HOST = "{account}.r2.cloudflarestorage.com"
SNAPSHOT_BUCKET = "basalt-community"          # the landing Worker's R2 binding points at this bucket and key
SNAPSHOT_KEY = "runs.json"
ENV = ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "CLOUDFLARE_ACCOUNT_ID")
RETRIES = 4


def run_sources(root):
    """Map each path relative to the community folder to its repo path and last change on main."""
    def git(*args):
        try:
            return subprocess.run(["git", "-C", root, *args], capture_output=True, check=True, encoding="utf-8", timeout=60).stdout
        except (OSError, subprocess.SubprocessError) as e:
            raise RuntimeError(f"cannot read community run history: {e}") from e

    shallow, prefix = git("rev-parse", "--is-shallow-repository", "--show-prefix").splitlines()
    if shallow == "true":
        raise RuntimeError("community sync needs full Git history; a shallow boundary looks like a submission")
    if git("status", "--porcelain", "--", cb.RUNS_DIR):
        raise RuntimeError("community run files have uncommitted changes")

    # One newest-first walk for the whole folder. A rename adds the file at its new path.
    history = git("log", "--first-parent", "--no-renames", "--relative", "--format=:%H", "--name-only", "--", cb.RUNS_DIR)
    sources = {}
    for line in history.splitlines():
        if line.startswith(":"):
            sha = line[1:]
        elif line.startswith(cb.RUNS_DIR + "/") and line not in sources:
            sources[line] = (prefix + line, sha)
    return sources


def run_rows(runs, sources):
    """Keep the benchmark's build commit. The filename identifies the setup, even for an older GPU layout."""
    rows = []
    for rel, row in runs:
        if rel not in sources:
            raise RuntimeError(f"no submission commit for {rel}")
        path, sha = sources[rel]
        data = {**row, "run_id": Path(rel).stem, "run_path": path, "submission_commit": sha}
        if data.get("quant") == "unknown":
            data["quant"] = "Unknown"
        rows.append(data)
    return rows


def snapshot(preset, rows):
    """The bytes the landing Worker serves for /api/runs, ordered by date and then setup id."""
    ordered = sorted(rows, key=lambda r: (r.get("date") or "", r["run_id"]))
    return json.dumps({"preset": preset, "runs": ordered}, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _hmac(key, msg):
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def sigv4_headers(method, host, path, headers, body, access_key, secret_key, now, region="auto", service="s3"):
    """The request's headers with x-amz-date, x-amz-content-sha256 and the AWS Signature Version 4 Authorization added.
    `path` is already URI-encoded; there is no query string. Every header given is signed."""
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    day = amz_date[:8]
    out = {**headers, "host": host, "x-amz-date": amz_date, "x-amz-content-sha256": hashlib.sha256(body).hexdigest()}
    canon = {k.lower(): " ".join(str(v).split()) for k, v in out.items()}
    names = sorted(canon)
    signed = ";".join(names)
    request = "\n".join([method, path, "", "".join(f"{k}:{canon[k]}\n" for k in names), signed, canon["x-amz-content-sha256"]])
    scope = f"{day}/{region}/{service}/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amz_date, scope, hashlib.sha256(request.encode("utf-8")).hexdigest()])
    key = _hmac(_hmac(_hmac(_hmac(("AWS4" + secret_key).encode("utf-8"), day), region), service), "aws4_request")
    signature = hmac.new(key, to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    out["Authorization"] = f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, SignedHeaders={signed}, Signature={signature}"
    del out["host"]   # urllib sends it from the URL; it is signed all the same
    return out


class R2:
    """Object writes through R2's S3 API, retried on 429, 5xx and network errors."""

    def __init__(self, account, access_key, secret_key, opener=None, sleep=time.sleep, clock=None):
        self.host = R2_HOST.format(account=account)
        self.access_key, self.secret_key = access_key, secret_key
        self.opener, self.sleep = opener or urllib.request.urlopen, sleep
        self.clock = clock or (lambda: datetime.datetime.now(datetime.timezone.utc))

    def put(self, bucket, key, body, content_type="application/json; charset=utf-8"):
        """Anything but success raises RuntimeError with R2's own error code and message (never the request's headers)."""
        path = "/" + urllib.parse.quote(bucket, safe="") + "/" + urllib.parse.quote(key, safe="/")
        for attempt in range(RETRIES + 1):
            headers = sigv4_headers("PUT", self.host, path, {"content-type": content_type}, body, self.access_key, self.secret_key,
                                    self.clock())
            req = urllib.request.Request(f"https://{self.host}{path}", data=body, method="PUT", headers=headers)
            try:
                with self.opener(req, timeout=60) as resp:
                    resp.read()
                return
            except urllib.error.HTTPError as e:
                try:
                    detail = self.errors(e.read())
                except (OSError, ValueError):
                    detail = "no error message"
                finally:
                    e.close()
                if e.code in (429, 500, 502, 503, 504) and attempt < RETRIES:
                    self.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"R2 answered HTTP {e.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                if attempt < RETRIES:
                    self.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"R2 request failed: {getattr(e, 'reason', e)}") from None
        raise RuntimeError("R2 request failed")

    @staticmethod
    def errors(body):
        """The Code and Message of an S3 XML error body."""
        text = body.decode("utf-8", "replace") if isinstance(body, bytes) else str(body)
        parts = [m.group(1).strip() for tag in ("Code", "Message") for m in [re.search(f"<{tag}>(.*?)</{tag}>", text, re.S)] if m]
        return ": ".join(parts) or "no error message"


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
    r2 = R2(os.environ["CLOUDFLARE_ACCOUNT_ID"], os.environ["R2_ACCESS_KEY_ID"], os.environ["R2_SECRET_ACCESS_KEY"])
    try:
        sync(r2, preset, run_rows(runs, run_sources(root)))
    except RuntimeError as e:
        print(f"sync failed: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
