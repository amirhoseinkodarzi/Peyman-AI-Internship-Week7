from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def request(url, method="GET", data=None, key=""):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = None if data is None else json.dumps(data, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=180) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--api-key", default="")
    args = p.parse_args()
    models = request(args.base_url + "/models", key=args.api_key)
    completion = request(args.base_url + "/chat/completions", "POST", {
        "model": "peymanlm-1b",
        "messages": [{"role": "user", "content": "خودت را در یک جمله معرفی کن."}],
        "max_tokens": 60,
        "stream": False,
    }, args.api_key)
    print(json.dumps({"models": models, "completion": completion}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
