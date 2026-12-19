"""Local ComfyUI API client for ACE Music · https://acemusic.ai"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
from urllib.error import HTTPError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


class Client:
    def __init__(self, url, user):
        self.url = url.rstrip("/") + "/api/amf/api/"
        self.headers = {"Comfy-User": user} if user else {}

    def call(self, route, body=None, *, target=None, headers=None):
        if target is not None:
            target = Path(target)
            if target.exists():
                raise FileExistsError(f"Export already exists: {target}")
        h = {**self.headers, **(headers or {})}
        if body is not None and not isinstance(body, bytes):
            h["Content-Type"] = "application/json"
            body = json.dumps(body, allow_nan=False).encode()
        try:
            with urlopen(Request(self.url + route, data=body, headers=h), timeout=3600) as response:
                if target is not None:
                    if getattr(response, "status", 200) != 200:
                        raise OSError("Incomplete ACE download")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    stream = target.open("xb")
                    try:
                        with stream as f:
                            shutil.copyfileobj(response, f)
                            length = response.headers.get("Content-Length")
                            if not f.tell() or (length is not None and f.tell() != int(length)):
                                raise OSError("Incomplete ACE download")
                    except BaseException:
                        target.unlink(missing_ok=True)
                        raise
                    return {"path": str(target)}
                return json.load(response)
        except HTTPError as exc:
            raise SystemExit(f"HTTP {exc.code} · " + exc.read().decode("utf-8", "replace")) from exc

    def wait(self, ids):
        while True:
            jobs = [self.call("sessions/" + sid) for sid in ids]
            print(
                " | ".join(f"{j['id']} {j['status']} {j['samples'] / 48000:.2f} s" for j in jobs), file=sys.stderr
            )
            if all(j["status"] in ("complete", "stopped", "paused", "failed") for j in jobs):
                return jobs
            time.sleep(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default=os.getenv("COMFY_URL", "http://127.0.0.1:8188"))
    p.add_argument("--user", default=os.getenv("COMFY_USER"))
    sub = p.add_subparsers(dest="op", required=True)
    for cmd in ("info", "startup", "diagnostics", "wake", "release", "check-cover", "history"):
        sub.add_parser(cmd)
    sub.add_parser("list").add_argument("--query", default="")
    sub.add_parser("submit").add_argument("request", type=Path, help="Song parameters in JSON (UTF-8)")
    sub.choices["submit"].add_argument("--wait", action="store_true")
    sub.add_parser("upload").add_argument("file", type=Path)
    for cmd in ("get", "score", "pause", "stop", "resume", "retake", "events", "export"):
        sub.add_parser(cmd).add_argument("id")
    sub.choices["retake"].add_argument("--seed", type=int, default=-1)
    g = sub.choices["retake"].add_mutually_exclusive_group(required=True)
    g.add_argument("--seconds", type=float)
    g.add_argument("--abc-prefix", type=Path)
    sub.choices["events"].add_argument("--since", type=int, default=0)
    sub.choices["export"].add_argument("format", choices=("wav", "flac", "mp3", "abc", "json", "midi", "musicxml"))
    sub.choices["export"].add_argument("destination", type=Path)
    sub.add_parser("wait").add_argument("ids", nargs="+")
    a = p.parse_args()
    c = Client(a.url, a.user)
    op = a.op
    if op == "submit":
        value = c.call("sessions", json.loads(a.request.read_text("utf-8-sig")))
        if a.wait:
            value = c.wait(value["batch"])
    elif op == "wait":
        value = c.wait(a.ids)
    elif op == "list":
        value = c.call("sessions?" + urlencode({"q": a.query}))
    elif op == "upload":
        value = c.call("library/upload", a.file.read_bytes(), headers={"X-Filename": quote(a.file.name)})
    elif hasattr(a, "id"):
        base = "sessions/" + quote(a.id, safe="")
        if op == "get":
            value = c.call(base)
        elif op == "export":
            value = c.call(base + "/" + a.format, target=a.destination)
        elif op == "events":
            value = c.call(base + "/events?since=" + str(a.since))
        else:
            data = {}
            if op == "retake":
                data["seed"] = a.seed
                if a.abc_prefix:
                    data["abc_prefix"] = a.abc_prefix.read_text("utf-8-sig")
                else:
                    data["seconds"] = a.seconds
            value = c.call(base + "/" + op, data)
    else:
        endpoint = {
            "wake": "model/wake",
            "release": "shutdown",
            "check-cover": "cover",
            "history": "profile/history",
        }.get(op, op)
        value = c.call(endpoint, {} if op in ("wake", "release") else None)
    print(json.dumps(value, ensure_ascii=False, indent=2))
    if isinstance(value, list) and any(isinstance(j, dict) and j.get("status") == "failed" for j in value):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
