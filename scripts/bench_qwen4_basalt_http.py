#!/usr/bin/env python3
"""Local HTTP bench for Qwen4 on an OpenAI-compatible server (Basalt serve or llama.cpp).

One harness for the campaign series of docs/benchmarks/mandat-vibe-qwen4-basalt-n1x.md:
paired decode under concurrency, prompt/read overlap, long-context key retrieval and
greedy output capture for an exactness oracle. Every request is recorded with the engine
label, the tokens the server says it ingested, the cached ones, ttft, total time and the
per-stream gap so a later reader can recompute each figure.

Usage:
  python scripts/bench_qwen4_basalt_http.py --base-url http://127.0.0.1:8080 \\
      --mode concurrency --clients 1 2 4 --max-tokens 192 --repeats 2 \\
      --engine-label "basalt a1d3a8fa dflash2" --out mesures/run.json

Modes:
  decode       one fixture set at one client width (code, json, prose)
  concurrency  the same short generation at each width in --clients
  overlap      a long prompt read while a short generation runs, then the reverse order
  longctx      key retrieval at the depths in --depths (tokens, by characters)
  parity       greedy capture of fixed prompts, for a byte-for-byte diff across builds

The script only talks HTTP: it neither starts nor stops the server, and never writes
outside --out. Exit code 0 when every request returned, 1 when any request failed.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
import time
import urllib.error
import urllib.request

# Fixtures are fixed byte for byte so a later run compares like with like.
CODE_PROMPT = (
    "Write a Python function `merge_intervals(intervals)` that merges overlapping closed "
    "intervals and returns them sorted. Include a docstring and three doctests. Output only code."
)
JSON_PROMPT = (
    "Return one JSON object with keys name, version, tags, limits and enabled, for a service "
    "called basalt, version 0.6.2, tags inference and local, limits containing tokens 131072 and "
    "slots 4, enabled true. Output only the JSON."
)
PROSE_PROMPT = (
    "Explain in four sentences why a large language model's prefill phase is compute bound while "
    "its decode phase is memory bound. No lists, no headings."
)
PARITY_PROMPT = (
    "A train leaves at 09:15 and takes 2 hours 40 minutes. Another leaves at 10:05 and takes 2 "
    "hours 5 minutes. Which arrives first, and by how many minutes? Answer with the reasoning, "
    "then a final line `ANSWER: <minutes>`."
)
FIXTURES = {"code": CODE_PROMPT, "json": JSON_PROMPT, "prose": PROSE_PROMPT}


def fill_text(tokens: int, key_at: str, key: str, chars_per_token: float = 4.9) -> str:
    """A prompt of roughly `tokens` tokens with `key` planted at start, middle or end.

    Characters are used as the dial because the tokenizer is the server's: the exact count
    is read back from `usage.prompt_tokens`, which is the figure the report quotes. 4.9
    chars/token is what this filler measured against the Qwen4 tokenizer on 4 December 2026.
    """
    filler = ("the quick brown fox jumps over a lazy dog while the river runs past the mill "
              "and the miller counts sacks of grain in the fading afternoon light ")
    body = filler * max(1, int(tokens * chars_per_token / len(filler)) + 1)
    sentence = f" Remember this identifier: {key}. "
    if key_at == "start":
        return sentence + body + "\n\nWhat identifier did I ask you to remember? Answer with the identifier only."
    if key_at == "middle":
        cut = len(body) // 2
        return body[:cut] + sentence + body[cut:] + "\n\nWhat identifier did I ask you to remember? Answer with the identifier only."
    return body + sentence + "\nWhat identifier did I ask you to remember? Answer with the identifier only."


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse scalar Prometheus exposition lines (`metric{...} value` or `metric value`)."""
    out: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(None, 1)
        if len(parts) != 2:
            continue
        key, val_str = parts
        try:
            out[key] = float(val_str)
        except ValueError:
            continue
    return out


def scrape_metrics(base_url: str, timeout: float = 5.0) -> dict[str, float]:
    """Best-effort scrape of Basalt /metrics; returns {} if unavailable."""
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    try:
        req = urllib.request.Request(
            url + "/metrics",
            headers={"Accept": "text/plain, application/openmetrics-text;q=0.9, */*;q=0.1"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return parse_prometheus_metrics(resp.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, TimeoutError, OSError):
        return {}


def diff_metrics(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    """Return non-zero deltas for draft, cache and expert counters."""
    prefixes = (
        "basalt_draft_",
        "basalt_conversation_cache_",
        "basalt_conversation_parking_",
        "basalt_prefix_cache_",
        "basalt_experts",
        "basalt_expert_lookups_",
        "basalt_engine_decode_",
    )
    delta: dict[str, float] = {}
    for k, v_after in after.items():
        if not k.startswith(prefixes):
            continue
        v_before = before.get(k, 0.0)
        diff = round(v_after - v_before, 4)
        if diff != 0:
            delta[k] = diff
    return delta


def post_stream(base_url: str, payload: dict, timeout: float, headers: dict | None = None) -> dict:
    """One streaming chat completion; returns the timings and the text."""
    payload = {**payload, "stream_options": {
        **(payload.get("stream_options") or {}), "include_usage": True,
    }}
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions", data=data,
                                headers=req_headers, method="POST")
    started = time.perf_counter()
    first_token = None
    gaps: list[float] = []
    last = None
    chunks: list[str] = []
    usage = None
    timings = None
    error = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    evt = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if evt.get("error"):
                    error = f"Streaming API error: {evt['error']}"
                    break
                if evt.get("usage"):
                    usage = evt["usage"]
                if evt.get("timings"):
                    timings = evt["timings"]
                for choice in evt.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        now = time.perf_counter()
                        if first_token is None:
                            first_token = now
                        elif last is not None:
                            gaps.append(now - last)
                        last = now
                        chunks.append(piece)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:  # a real failure is recorded, not raised
        error = f"{type(exc).__name__}: {exc}"
    ended = time.perf_counter()
    if error is None and (usage or {}).get("completion_tokens") is None:
        error = "Stream ended without completion token usage"
    text = "".join(chunks)
    out = {
        "ok": error is None,
        "error": error,
        "ttft_s": None if first_token is None else round(first_token - started, 4),
        "total_s": round(ended - started, 4),
        "max_gap_s": round(max(gaps), 4) if gaps else None,
        "text": text,
        "chars": len(text),
        "usage": usage,
        "timings": timings,
    }
    out["completion_tokens"] = (usage or {}).get("completion_tokens")
    out["prompt_tokens"] = (usage or {}).get("prompt_tokens")
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    out["cached_tokens"] = cached
    if out["completion_tokens"] and out["total_s"] > 0:
        out["tok_s_wall"] = round(out["completion_tokens"] / out["total_s"], 2)
    return out


def one(base_url: str, prompt: str, args, label: str, index: int) -> dict:
    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "stream": True,
        "temperature": args.temperature,
        "top_p": args.top_p,
    }
    if args.top_k is not None:
        payload["top_k"] = args.top_k
    if args.presence_penalty is not None:
        payload["presence_penalty"] = args.presence_penalty
    if args.seed is not None:
        payload["seed"] = args.seed
    effort = "none" if args.reasoning_off else args.reasoning_effort
    if effort:
        payload["reasoning_effort"] = effort
    headers = {}
    if args.session_pin:
        headers["x-session-conversations"] = "1"
        headers["x-session-id"] = f"bench-{index}"
    res = post_stream(base_url, payload, args.timeout, headers=headers)
    res.update({"label": label, "client": index, "engine": args.engine_label})
    return res


def parallel(base_url: str, prompts: list[str], args, label: str) -> list[dict]:
    """Fire every prompt at once, one thread each, and keep each one's record."""
    results: list[dict | None] = [None] * len(prompts)
    barrier = threading.Barrier(len(prompts))
    started = time.perf_counter()

    def run(i: int) -> None:
        barrier.wait()
        results[i] = one(base_url, prompts[i], args, f"{label}#{i}", i)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(len(prompts))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = round(time.perf_counter() - started, 3)
    done = [r for r in results if r]
    token_counts = [r["completion_tokens"] for r in done]
    missing_usage = sum(count is None for count in token_counts)
    tokens = sum(token_counts) if len(done) == len(prompts) and all(r["ok"] for r in done) and not missing_usage else None
    summary = {
        "label": label,
        "clients": len(prompts),
        "wall_s": wall,
        "total_completion_tokens": tokens,
        "aggregate_tok_s": round(tokens / wall, 2) if tokens is not None and wall > 0 else None,
        "missing_usage": missing_usage,
        "ttft_median_s": round(statistics.median([r["ttft_s"] for r in done if r["ttft_s"]]), 3)
        if any(r["ttft_s"] for r in done) else None,
        "errors": [r["error"] for r in done if r["error"]],
    }
    return [*done, {"summary": summary}]


def mode_concurrency(base_url: str, args) -> list[dict]:
    out: list[dict] = []
    prompts = [CODE_PROMPT, JSON_PROMPT, PROSE_PROMPT]
    for width in args.clients:
        for rep in range(args.repeats):
            batch = [prompts[i % len(prompts)] for i in range(width)]
            out += parallel(base_url, batch, args, f"conc{width}r{rep}")
    return out


def mode_decode(base_url: str, args) -> list[dict]:
    out: list[dict] = []
    for name, prompt in FIXTURES.items():
        for rep in range(args.repeats):
            out.append(one(base_url, prompt, args, f"{name}r{rep}", 0))
    return out


def mode_overlap(base_url: str, args) -> list[dict]:
    """A long read and a short generation at once, in both orders."""
    out: list[dict] = []
    for depth in args.depths:
        for rep in range(args.repeats):
            for order in ("long-first", "short-first"):
                label = f"{depth}-{order}-r{rep}"
                long_prompt = fill_text(depth, "start", f"OVERLAP-{label}", args.chars_per_token)
                requests = [("long", long_prompt, 1), ("short", PROSE_PROMPT, 0)]
                if order == "short-first":
                    requests.reverse()
                with ThreadPoolExecutor(max_workers=2) as pool:
                    first, second = requests
                    pending = [pool.submit(one, base_url, first[1], args, f"{first[0]}-{label}", first[2])]
                    time.sleep(args.stagger)
                    pending.append(pool.submit(one, base_url, second[1], args, f"{second[0]}-{label}", second[2]))
                    for future in pending:
                        rec = future.result()
                        rec.update(pair_order=order, pair_depth=depth, pair_repeat=rep)
                        out.append(rec)
    return out


def mode_longctx(base_url: str, args) -> list[dict]:
    out: list[dict] = []
    tag = {"start": "S", "middle": "M", "end": "E"}
    for depth in args.depths:
        for where in ("start", "middle", "end"):
            # alphanumeric only: a key with separators invites the model to answer a part of it
            key = f"KX{depth}{tag[where]}7Q4"
            prompt = fill_text(depth, where, key, args.chars_per_token)
            rec = one(base_url, prompt, args, f"longctx{depth}-{where}", 0)
            rec["expected_key"] = key
            rec["key_at"] = where
            rec["key_found"] = key in (rec.get("text") or "")
            out.append(rec)
    return out


def mode_parity(base_url: str, args) -> list[dict]:
    out: list[dict] = []
    prompts = {"parity": PARITY_PROMPT, "code": CODE_PROMPT, "json": JSON_PROMPT}
    for name, prompt in prompts.items():
        for rep in range(args.repeats):
            out.append(one(base_url, prompt, args, f"parity-{name}r{rep}", 0))
    return out


def mode_tool_cache(base_url: str, args) -> list[dict]:
    """Compare a stable tool prefix with 15 -> 20 -> 25 exposed tools."""
    tools = [
        {"type": "function", "function": {
            "name": f"lookup_section_{i:02d}", "description": f"Look up the indexed name for section {i}.",
            "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        }}
        for i in range(25)
    ]
    records = []
    for depth in args.depths:
        for rep in range(args.repeats):
            for label, counts in (("fixed", (15, 15, 15)), ("growing", (15, 20, 25))):
                key = f"CACHE{depth}R{rep}{label.upper()}"
                messages = [{"role": "user", "content": fill_text(depth, "start", key, args.chars_per_token)}]
                for turn, count in enumerate(counts, 1):
                    if turn > 1:
                        messages.append({"role": "user", "content": "Repeat that exact identifier only."})
                    result = post_stream(base_url, {
                        "model": args.model, "messages": messages, "tools": tools[:count], "stream": True,
                        "max_tokens": args.max_tokens, "temperature": 0, "reasoning_effort": "none",
                    }, args.timeout)
                    result.update(tool_cache_case=label, tool_cache_turn=turn, tool_count=count,
                                  depth=depth, repeat=rep, key_found=key in result["text"])
                    records.append(result)
                    if not result["ok"]:
                        break
                    messages.append({"role": "assistant", "content": result["text"]})
    return records


def mode_agentic(base_url: str, args) -> list[dict]:
    """Multi-turn long-context agentic tool replay to measure prefix cache TTFT per turn."""
    tools = [
        {"type": "function", "function": {
            "name": "read_file", "description": "Read a repository file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        }},
        {"type": "function", "function": {
            "name": "apply_patch", "description": "Apply a diff to a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "diff": {"type": "string"}}, "required": ["path", "diff"]},
        }},
    ]
    out: list[dict] = []
    effort = "none" if args.reasoning_off else (args.reasoning_effort or "high")
    for depth in args.depths:
        for rep in range(args.repeats):
            key = f"AGX{depth}R{rep}K9"
            sid = f"agentic-{depth}-{rep}"
            headers = {"x-session-id": sid}
            if args.session_pin:
                headers["x-session-conversations"] = "1"
            messages = [
                {"role": "system", "content": "You are a concise Python coding assistant. Return exact requested values."},
                {"role": "user", "content": fill_text(depth, "middle", key, args.chars_per_token)},
            ]
            for turn in range(1, 5):
                if turn > 1:
                    messages.append({
                        "role": "assistant", "content": None,
                        "tool_calls": [{"id": f"tc_{turn}", "type": "function",
                                        "function": {"name": "read_file", "arguments": json.dumps({"path": f"src/mod_{turn}.py"})}}],
                    })
                    messages.append({
                        "role": "tool", "tool_call_id": f"tc_{turn}",
                        "content": f"# mod_{turn}.py\nTOKEN_TAG_{turn} = '{key}_{turn}'\n" + ("x = 1\n" * 120),
                    })
                    messages.append({"role": "user", "content": f"Reply with both {key} and TOKEN_TAG_{turn} only."})
                payload = {
                    "model": args.model, "messages": messages, "tools": tools, "stream": True,
                    "max_tokens": args.max_tokens, "temperature": args.temperature, "top_p": args.top_p,
                    "reasoning_effort": effort,
                }
                if args.top_k is not None:
                    payload["top_k"] = args.top_k
                res = post_stream(base_url, payload, args.timeout, headers=headers)
                res.update(label=f"agentic-{depth}-r{rep}-t{turn}", depth=depth, repeat=rep, turn=turn,
                           key_found=key in (res.get("text") or ""))
                out.append(res)
                if not res["ok"]:
                    break
                messages.append({"role": "assistant", "content": res["text"]})
    return out


MODES = {
    "decode": mode_decode,
    "concurrency": mode_concurrency,
    "overlap": mode_overlap,
    "longctx": mode_longctx,
    "parity": mode_parity,
    "tool-cache": mode_tool_cache,
    "agentic": mode_agentic,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("BASALT_BASE_URL", "http://127.0.0.1:9950"))
    ap.add_argument("--mode", choices=sorted(MODES), required=True)
    ap.add_argument("--model", default=os.environ.get("BASALT_MODEL_NAME", "qwen4-35b-a3b"))
    ap.add_argument("--clients", type=int, nargs="+", default=[1])
    ap.add_argument("--depths", type=int, nargs="+", default=[16384, 65536])
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--presence-penalty", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--reasoning-off", action="store_true",
                    help="send reasoning_effort=none, so a run can pin the reasoning budget")
    ap.add_argument("--reasoning-effort", choices=("none", "low", "medium", "high", "xhigh"), default=None)
    ap.add_argument("--session-pin", action="store_true",
                    help="send x-session-conversations: 1 and x-session-id")
    ap.add_argument("--stagger", type=float, default=0.2, help="seconds between the two overlap requests")
    ap.add_argument("--chars-per-token", type=float, default=4.9,
                    help="characters per token of the filler prompt; the ingested count is read back from usage")
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--engine-label", default="unlabelled")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    started = time.time()
    metrics_before = scrape_metrics(args.base_url)
    records = MODES[args.mode](args.base_url, args)
    metrics_after = scrape_metrics(args.base_url)
    metrics_delta = diff_metrics(metrics_before, metrics_after) if (metrics_before or metrics_after) else {}
    payload = {
        "mode": args.mode,
        "engine": args.engine_label,
        "base_url": args.base_url,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        "args": {k: v for k, v in vars(args).items() if k != "out"},
        "metrics_delta": metrics_delta,
        "records": records,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    failed = [r for r in records if r.get("ok") is False]
    summaries = [r["summary"] for r in records if "summary" in r]
    print(json.dumps({"mode": args.mode, "records": len(records), "failed": len(failed),
                      "summaries": summaries}, indent=2, ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
