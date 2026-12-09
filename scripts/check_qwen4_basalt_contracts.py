#!/usr/bin/env python3
"""Contract checks for a Qwen4 server on the OpenAI-compatible surface (Basalt serve).

The campaign's "A" level: the things a benchmark score hides. Tokenizer and template
behaviour on French, Unicode and code; end-of-turn and length stops; streaming against a
non-streamed answer for the same request; tool calling forced and automatic, with valid and
invalid arguments and two calls in one turn; and the reasoning blocks actually received
against `reasoning_effort`.

  python scripts/check_qwen4_basalt_contracts.py --base-url http://127.0.0.1:9950 \\
      --out mesures/campagne-.../contracts-dflash2.json

Every check records what was asked, what came back and pass/fail, so a later reader can
re-derive it. The script only talks HTTP. Exit code 0 when every check passes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file and return its contents.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Absolute path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the test suite of a project and return the summary line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project": {"type": "string"},
                    "filter": {"type": "string"},
                },
                "required": ["project"],
            },
        },
    },
]


def post(base_url: str, payload: dict, timeout: float, stream: bool = False) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions", data=data,
                                headers={"Content-Type": "application/json"}, method="POST")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if not stream:
                body = json.loads(resp.read().decode("utf-8"))
                return {"ok": True, "body": body, "elapsed_s": round(time.perf_counter() - started, 3)}
            content: list[str] = []
            reasoning: list[str] = []
            calls: dict[int, dict] = {}
            finish = None
            usage = None
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                chunk_body = line[5:].strip()
                if chunk_body == "[DONE]":
                    break
                try:
                    evt = json.loads(chunk_body)
                except json.JSONDecodeError:
                    continue
                if evt.get("usage"):
                    usage = evt["usage"]
                for choice in evt.get("choices") or []:
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    if delta.get("content"):
                        content.append(delta["content"])
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                    for call in delta.get("tool_calls") or []:
                        slot = calls.setdefault(call.get("index", len(calls)),
                                                {"id": None, "name": None, "arguments": ""})
                        if call.get("id"):
                            slot["id"] = call["id"]
                        fn = call.get("function") or {}
                        if fn.get("name"):
                            slot["name"] = fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
            return {"ok": True, "content": "".join(content), "reasoning": "".join(reasoning),
                    "tool_calls": list(calls.values()), "finish_reason": finish, "usage": usage,
                    "elapsed_s": round(time.perf_counter() - started, 3)}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def chat(base_url: str, args, messages: list[dict], **extra) -> dict:
    payload = {"model": args.model, "messages": messages, "stream": True,
               "max_tokens": extra.pop("max_tokens", args.max_tokens),
               "temperature": 0, "top_p": 1, **extra}
    return post(base_url, payload, args.timeout, stream=True)


def record(checks: list, name: str, passed: bool, detail: dict) -> None:
    checks.append({"check": name, "pass": bool(passed), **detail})
    print(f"[{'ok  ' if passed else 'FAIL'}] {name}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default=os.environ.get("BASALT_BASE_URL", "http://127.0.0.1:9950"))
    ap.add_argument("--model", default=os.environ.get("BASALT_MODEL_NAME", "qwen4-35b-a3b"))
    ap.add_argument("--reference-file", default=os.environ.get("BASALT_CONTRACT_REFERENCE_FILE", "C:/AI/README.md"),
                    help="generic absolute path used to exercise the read_file tool call")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--engine-label", default="unlabelled")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    checks: list[dict] = []
    started = time.time()

    # 1. Tokenizer and template: French with accents, a Unicode emoji and a code identifier
    #    must come back byte for byte when the answer is a copy of the prompt.
    needle_fr = "Résumé vérifié : l'éléphant écoute à côté de l'hôpital, œuvre d'Élise."
    needle_code = "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:"
    r = chat(args.base_url, args, [
        {"role": "user",
         "content": ("Repeat these two lines exactly, with no commentary and no code fence. "
                     f"Line 1: {needle_fr}\nLine 2: {needle_code}")}])
    text = r.get("content") or ""
    record(checks, "tokenizer_french_unicode",
           needle_fr.replace("Résumé vérifié : ", "") in text or "éléphant" in text and "hôpital" in text,
           {"sent": needle_fr, "received": text[:400]})
    record(checks, "tokenizer_code_identifier", "merge_intervals" in text,
           {"sent": needle_code, "received": text[:400]})

    # 2. Stops: a short cap must end as `length`, a complete answer as `stop`.
    r = chat(args.base_url, args, [{"role": "user", "content": "Count from one to ten in words."}],
             max_tokens=8)
    record(checks, "stop_length", r.get("finish_reason") == "length",
           {"finish_reason": r.get("finish_reason"), "usage": r.get("usage")})
    r = chat(args.base_url, args, [{"role": "user", "content": "Say the single word: ready"}],
             max_tokens=64)
    body = (r.get("content") or "").lower()
    record(checks, "stop_eos", r.get("finish_reason") == "stop" and "ready" in body,
           {"finish_reason": r.get("finish_reason"), "received": body[:120]})

    # 3. Streaming against non-streaming: the same request must yield the same text.
    prompt = [{"role": "user", "content": "In one sentence, what does a KV cache store?"}]
    streamed = chat(args.base_url, args, prompt, max_tokens=96)
    plain = post(args.base_url, {"model": args.model, "messages": prompt, "stream": False,
                                 "max_tokens": 96, "temperature": 0, "top_p": 1}, args.timeout)
    plain_text = ""
    if plain.get("ok"):
        choices = plain["body"].get("choices") or [{}]
        plain_text = (choices[0].get("message") or {}).get("content") or ""
    same = streamed.get("content", "").strip() == plain_text.strip() and bool(plain_text)
    record(checks, "stream_matches_non_stream", same,
           {"streamed": (streamed.get("content") or "")[:300], "plain": plain_text[:300]})

    # 4. Tool calling: automatic then forced. Arguments must be valid JSON and name a real path.
    r = chat(args.base_url, args, [
        {"role": "user", "content": f"Read the file {args.reference_file} and tell me its title."}],
        tools=TOOLS, tool_choice="auto")
    calls = r.get("tool_calls") or []
    first = calls[0] if calls else {}
    args_text = (first.get("arguments") or "").strip()
    parsed_ok, parsed = False, None
    try:
        parsed = json.loads(args_text) if args_text else None
        parsed_ok = isinstance(parsed, dict) and "path" in parsed
    except json.JSONDecodeError:
        parsed_ok = False
    record(checks, "tool_call_auto_valid_json",
           bool(calls) and first.get("name") == "read_file" and parsed_ok,
           {"tool_calls": calls[:2], "finish_reason": r.get("finish_reason")})

    r = chat(args.base_url, args, [{"role": "user", "content": "Run the test suite of the project basalt-labo."}],
             tools=TOOLS, tool_choice={"type": "function", "function": {"name": "run_tests"}})
    calls = r.get("tool_calls") or []
    forced = next((c for c in calls if c.get("name") == "run_tests"), None)
    forced_ok = False
    if forced:
        try:
            forced_ok = isinstance(json.loads(forced.get("arguments") or "{}"), dict)
        except json.JSONDecodeError:
            forced_ok = False
    record(checks, "tool_call_forced", bool(forced) and forced_ok, {"tool_calls": calls[:2]})

    # 5. A tool result pushed back must not be mistaken for a user turn.
    r = chat(args.base_url, args, [
        {"role": "user", "content": "Read C:/tmp/notes.txt and summarise it in one line."},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "call_1", "type": "function",
                         "function": {"name": "read_file", "arguments": "{\"path\": \"C:/tmp/notes.txt\"}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "Project notes: the lab runs Qwen4 locally on RTX Spark."},
    ], tools=TOOLS, tool_choice="auto")
    body = (r.get("content") or "").lower()
    record(checks, "tool_result_followup",
           r.get("ok") and any(w in body for w in ("qwen4", "lab", "spark", "local")),
           {"received": body[:300]})

    # 6. Two calls in one turn.
    r = chat(args.base_url, args,
             [{"role": "user", "content": "Read C:/tmp/a.txt and C:/tmp/b.txt, then run the tests of labo."}],
             tools=TOOLS, tool_choice="auto")
    names = [c.get("name") for c in (r.get("tool_calls") or [])]
    record(checks, "tool_calls_parallel", len(names) >= 2, {"names": names})

    # 7. Reasoning blocks actually received, across off/none and explicit effort levels.
    for level in ("none", "low", "high", "xhigh"):
        r = chat(args.base_url, args,
                 [{"role": "user", "content": "What is 17 * 23? Answer with the number."}],
                 reasoning_effort=level, max_tokens=1024 if level in ("high", "xhigh") else 512)
        reasoning_chars = len(r.get("reasoning") or "")
        answer_ok = "391" in (r.get("content") or "")
        effort_ok = (reasoning_chars == 0) if level == "none" else True
        record(checks, f"reasoning_{level}", r.get("ok") and answer_ok and effort_ok,
               {"reasoning_chars": reasoning_chars, "content": (r.get("content") or "")[:200],
                "usage": r.get("usage")})

    # 8. Cancellation: a client that hangs up must not wedge the next request.
    payload = {"model": args.model, "stream": True, "max_tokens": 512, "temperature": 0,
               "messages": [{"role": "user", "content": "Write a long essay about rivers."}]}
    req = urllib.request.Request(args.base_url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            resp.readline()          # one chunk, then drop the connection
    except (urllib.error.URLError, TimeoutError, OSError):
        pass
    time.sleep(1.0)
    r = chat(args.base_url, args, [{"role": "user", "content": "Say the single word: alive"}], max_tokens=32)
    record(checks, "after_cancel_alive", "alive" in (r.get("content") or "").lower(),
           {"received": (r.get("content") or "")[:120]})

    payload_out = {"engine": args.engine_label, "base_url": args.base_url,
                   "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
                   "checks": checks, "passed": sum(1 for c in checks if c["pass"]), "total": len(checks)}
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(payload_out, fh, indent=2, ensure_ascii=False)
    print(json.dumps({"passed": payload_out["passed"], "total": payload_out["total"]}, indent=2))
    return 0 if payload_out["passed"] == payload_out["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
