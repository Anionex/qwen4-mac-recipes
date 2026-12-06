"""Send two short local requests and check the engine's width-two decode counter."""

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.request import ProxyHandler, Request, build_opener


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}"

    def request(path, payload=None):
        body = None if payload is None else json.dumps(payload).encode()
        req = Request(base + path, data=body, headers={"Content-Type": "application/json"})
        with build_opener(ProxyHandler({})).open(req, timeout=120) as response:
            return json.load(response)

    def batches(status):
        return status["scheduler"]["decode_batches_by_width"].get("b2", 0)

    before = request("/status")
    if before["memory_plan"]["budget"]["concurrent_requests"] != 2:
        raise SystemExit("The running server must have two concurrent request slots.")
    if before["active_requests"]:
        raise SystemExit("Run this check when the server is idle.")
    model = request("/v1/models")["data"][0]["id"]
    gate = threading.Barrier(2)

    def generate(prompt):
        gate.wait(timeout=10)
        response = request("/v1/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": 96, "priority": "background",
            "chat_template_kwargs": {"enable_thinking": False},
        })
        return response["usage"]["completion_tokens"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        counts = list(pool.map(generate, (
            "从一开始，用中文依次列出自然数，直到六十。",
            "用英文按顺序写出从一到六十的数字单词。",
        )))
    delta = batches(request("/status")) - batches(before)
    print(f"Generated tokens: {counts}. New width-two decode batches: {delta}.")
    if min(counts) <= 0 or delta <= 0:
        raise SystemExit("Concurrent decode was not observed.")


if __name__ == "__main__":
    main()
