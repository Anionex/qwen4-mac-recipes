"""Measure a repeated, fixed-token workload on an idle Splash server."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from urllib.request import ProxyHandler, Request, build_opener
import uuid


def client(url, timeout):
    opener = build_opener(ProxyHandler({}))

    def request(path, payload=None):
        body = None if payload is None else json.dumps(payload).encode()
        with opener.open(
            Request(url.rstrip("/") + path, data=body, headers={"Content-Type": "application/json"}),
            timeout=timeout,
        ) as response:
            return json.load(response)

    return request


def idle(status):
    if not status["ready"] or status["active_requests"] or status["admission"]["waiting"]:
        raise ValueError("Splash must be ready with no active or waiting requests.")


def measure(request, tokens, output_tokens, seed):
    before = request("/status")
    idle(before)
    reply = request("/v1/completions", {
        "model": request("/v1/models")["data"][0]["id"],
        "prompt": tokens,
        "temperature": 0,
        "seed": seed,
        "max_tokens": output_tokens,
        "ignore_eos": True,
        "cache_salt": uuid.uuid4().hex,
    })
    after = request("/status")
    idle(after)
    before_widths = before["scheduler"]["decode_batches_by_width"]
    after_widths = after["scheduler"]["decode_batches_by_width"]
    if any(key != "b1" and count != before_widths.get(key, 0) for key, count in after_widths.items()):
        raise ValueError("A concurrent decode batch ran during the sample.")

    [choice] = reply["choices"]
    timings = reply["timings"]
    metrics = reply["metrics"]
    cycles = metrics["speculation"]["cycles"]
    decode_tokens = metrics["decode"]["tokens"]
    if (
        choice["finish_reason"] != "length"
        or timings["prompt_n"] != len(tokens)
        or timings["cache_n"] != 0
        or timings["predicted_n"] != output_tokens
        or reply["usage"]["completion_tokens"] != output_tokens
        or decode_tokens != output_tokens - 1
        or cycles <= 0
        or timings["predicted_ms"] <= 0
        or timings["prompt_ms"] <= 0
    ):
        raise ValueError("Splash did not complete the expected cold, fixed-length workload.")
    return {
        "input_tokens": len(tokens),
        "output_tokens": output_tokens,
        "output_sha256": hashlib.sha256(choice["text"].encode()).hexdigest(),
        "prefill_ms": timings["prompt_ms"],
        "decode_ms": timings["predicted_ms"],
        "decode_tokens": decode_tokens,
        "cycles": cycles,
        "thermal_state": [s["thermal_state"] for s in (before, after)],
        "memory_pressure": [s["memory_pressure"] for s in (before, after)],
    }


def summarize(samples):
    inputs = samples[0]["input_tokens"]
    decode_ms = sum(s["decode_ms"] for s in samples)
    decode_tokens = sum(s["decode_tokens"] for s in samples)
    cycles = sum(s["cycles"] for s in samples)
    return {
        "prefill_tok_s": 1000 * inputs / median(s["prefill_ms"] for s in samples),
        "decode_tok_s": 1000 * decode_tokens / decode_ms,
        "ms_per_cycle": decode_ms / cycles,
        "tokens_per_cycle": decode_tokens / cycles,
    }


def run(request, token_ids, lengths, output_tokens, warmups, repeats, seed):
    status = request("/status")
    idle(status)
    if status["verify_rows"] != "all":
        raise ValueError("Start Splash with --verify-rows all for this benchmark.")
    if len(set(lengths)) != len(lengths) or any(
        length <= 0 or length > len(token_ids)
        or length + output_tokens > status["maximum_context_tokens"]
        for length in lengths
    ):
        raise ValueError("Input lengths must be distinct and fit both the fixture and the context.")

    samples = {length: [] for length in lengths}
    expected_work = {}
    for rep in range(warmups + repeats):
        for length in lengths:
            sample = measure(request, token_ids[:length], output_tokens, seed)
            work = sample["output_sha256"], sample["cycles"]
            if expected_work.setdefault(length, work) != work:
                raise ValueError(f"Generated text or cycle count changed for {length} input tokens.")
            if rep >= warmups:
                samples[length].append(sample)
    return {
        "identity": status["identity"],
        "verify_rows": status["verify_rows"],
        "concurrency_limit": status["memory_plan"]["budget"]["concurrent_requests"],
        "context": status["maximum_context_tokens"],
        "fixture_sha256": hashlib.sha256(json.dumps(token_ids, separators=(",", ":")).encode()).hexdigest(),
        "output_tokens": output_tokens,
        "seed": seed,
        "warmups_per_length": warmups,
        "samples": samples,
        "summary": {length: summarize(results) for length, results in samples.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--tokens", type=Path, required=True, help="whitespace-separated input token IDs")
    parser.add_argument("--lengths", type=int, nargs="+", default=[4096, 12288])
    parser.add_argument("--output-tokens", type=int, default=256)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120)
    args = parser.parse_args()
    if args.output_tokens < 2 or args.warmups < 0 or args.repeats < 1 or args.timeout <= 0:
        parser.error("Require at least two output tokens, one repeat and a positive timeout.")
    try:
        result = run(client(args.url, args.timeout), [int(token) for token in args.tokens.read_text().split()],
                     args.lengths, args.output_tokens, args.warmups, args.repeats, 917)
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
