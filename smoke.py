#!/usr/bin/env python3
"""Ask a model a short fixed list of questions and print, per question, the transcript, whether a lookup
happened, and how the article arrived. No score. A lookup is yes when the model chose an article from the offer and
was given its text, or ask_edgepedia returned one in full; those are the articles the harness lists.

    python3 smoke.py --model models/gemma-4-e4b.json [--online | --offline [INDEX]] [--runner NAME | --hosted] [--base-url URL --model-name NAME]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edgepedia.__main__ import add_chat_args, chat_from, run  # noqa: E402

QUESTIONS = [
    "When was the Treaty of Amiens signed?",
    "Who was Tewodros II?",
    "What do koalas eat?",
    "How tall is Mount Fuji?",
    "Which emperor founded the Ming dynasty?",
]


def short(text, n=300):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n] + " …"


def tool_summary(content):
    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        return short(content)
    if isinstance(result, dict) and "markdown" in result:
        more = "".join(f"; also {h['title']} ({h['url']})" for h in result.get("more") or [])
        if result["markdown"] is None:
            return f"article {result['title']} ({result['url']}), snippet only: the full text is not in the local copy{more}"
        return f"article {result['title']} ({result['url']}), {len(result['markdown'])} characters{'; cut' if result.get('truncated') else ''}{more}"
    return short(content)


def show(r, out):
    for m in r["messages"][1:]:
        if m["role"] == "tool":
            print(f"  [tool] {tool_summary(m['content'])}", file=out)
        elif m.get("tool_calls"):
            for c in m["tool_calls"]:
                fn = c.get("function") or {}
                print(f"  [assistant calls] {fn.get('name')} {fn.get('arguments')}", file=out)
        elif m["role"] == "user" and len(m["content"]) > 300:
            print(f"  [user] … {short(m['content'][-300:])}", file=out)
        else:
            print(f"  [{m['role']}] {m.get('content') or ''}", file=out)


FATAL_PREFIXES = (
    "Nothing answers at ",
    "the model endpoint answered 401:",
    "the model endpoint answered 403:",
)


def _is_fatal_endpoint_error(err):
    if not isinstance(err, RuntimeError):
        return False
    msg = str(err)
    return msg.startswith(FATAL_PREFIXES) or (msg.startswith("the model endpoint at ") and " cannot be reached:" in msg)


def main(argv=None, out=sys.stdout):
    p = argparse.ArgumentParser()
    add_chat_args(p)
    args = p.parse_args(argv)
    with chat_from(args, on_step=lambda line: print(f"  {line}", file=out)) as chat:
        model = chat.model
        print(f"{model.get('name') or chat.model_name} · {chat.model_name} at {chat.base_url} · mode {model['mode']} · lookups {chat.ep.mode}", file=out)
        rows = []
        for i, q in enumerate(QUESTIONS, 1):
            print(f"\n=== Q{i}. {q}", file=out)
            chat.history = chat.history[:1]  # each question opens a new conversation
            try:
                r = chat.ask(q)
            except Exception as e:  # an endpoint failure on one question is printed, and the next question runs unless fatal
                print(f"  ERROR {type(e).__name__}: {e}", file=out)
                rows.append((i, "error", "error"))
                if _is_fatal_endpoint_error(e):
                    why = "endpoint unauthorized" if str(e).startswith("the model endpoint answered 40") else "endpoint unavailable"
                    for j, rem_q in enumerate(QUESTIONS[i:], i + 1):
                        print(f"\n=== Q{j}. {rem_q}", file=out)
                        print(f"  SKIPPED: {why}", file=out)
                        rows.append((j, "error", "error"))
                    break
                continue
            show(r, out)
            ways = [way for way, tool in (("offer", "offer"), ("tool", "ask_edgepedia"))
                    if any(x["tool"] == tool and x["urls"] for x in r["lookups"])]
            lookup = "yes" if ways else "no"
            arrived = ", ".join(ways) or "none"
            for url in r["articles"]:
                print(f"  [Edgepedia article] {url}", file=out)
            print(f"  lookup: {lookup}\n  article from: {arrived}", file=out)
            rows.append((i, lookup, arrived))
    print("\nQ   lookup  article from", file=out)
    for i, lookup, arrived in rows:
        print(f"Q{i}  {lookup:<7} {arrived}", file=out)
    return rows


if __name__ == "__main__":
    run(lambda: 1 if any(row[1] == "error" for row in main()) else 0)
