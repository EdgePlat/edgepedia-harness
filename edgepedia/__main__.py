"""python3 -m edgepedia download <top50k | top100k | top200k | full> [--to FOLDER] [--from ADDRESS]
python3 -m edgepedia build-index [<release folder>] [--out <index.sqlite>]
python3 -m edgepedia ask "<question>" --model <models/x.json> [--online | --offline [INDEX]] [--runner NAME | --hosted] [--base-url URL] [--model-name NAME] [--api-key-env NAME]
python3 -m edgepedia chat --model <models/x.json> [the same flags]: one turn per line typed, until end of input

The model runs on this machine by default: llama.cpp at http://127.0.0.1:8080/v1, or the runner --runner names.
With neither --online nor --offline, lookups go to www.edgepedia.org when it answers, and to the local index when it does not."""
import argparse
import http.client
import os
import sqlite3
import sys

from .chat import RUNNERS, TIMEOUT
from .client import DEFAULT_INDEX, LANG_RE, Edgepedia
from .download import DEFAULT_FOLDER, SIZES


def add_chat_args(p):
    where = p.add_mutually_exclusive_group()
    where.add_argument("--online", action="store_true", help="always look up at www.edgepedia.org")
    where.add_argument("--offline", nargs="?", const="", metavar="INDEX", help="always look up in the local index (optionally its path)")
    p.add_argument("--index", default=None, help=f"the local index (default {DEFAULT_INDEX})")
    p.add_argument("--lang", default="en", help="the language for the automatic offer and default for ask_edgepedia when it names none (offline, the corpus is English)")
    p.add_argument("--model", help="a file in models/ (optional with --model-name, using --runner or --base-url)")
    p.add_argument("--runner", choices=list(RUNNERS), help="the local runner, at its usual address (default llama.cpp, http://127.0.0.1:8080/v1)")
    p.add_argument("--hosted", action="store_true", help="call the model file's hosted endpoint instead of a local runner")
    p.add_argument("--base-url", help="any OpenAI-style endpoint, e.g. http://127.0.0.1:8080/v1, instead of the model file's")
    p.add_argument("--model-name", help="the name that endpoint knows the model by")
    p.add_argument("--api-key-env", metavar="NAME", help="the environment variable holding the --base-url endpoint's key")
    p.add_argument("--timeout", type=float, default=TIMEOUT, help=f"seconds to wait for each model reply (default {TIMEOUT})")


def chat_from(args, on_step=None):
    """The chat for these flags; fails before any model call when no lookup could work. on_step: as Chat's."""
    from .chat import Chat, load_model
    lang = args.lang.strip().lower()
    if not LANG_RE.match(lang):
        raise ValueError(f"--lang takes a language code such as zh (Chinese) or fr (French), not {args.lang!r}")
    if args.offline and args.index and os.path.expanduser(args.offline) != os.path.expanduser(args.index):
        raise ValueError(f"pass the local index with either --offline INDEX or --index PATH, not two different paths ({args.offline!r} and {args.index!r})")
    mode = "live" if args.online else "offline" if args.offline is not None else "auto"
    if args.model:
        model = load_model(args.model)
    elif args.model_name:  # a model that is not one of the five, at --base-url or a runner's address: tools mode, the model files' limits
        model = {"name": args.model_name, "mode": "tools", "max_tokens": 8192, "read_max_chars": 16000}
    else:
        raise ValueError("pass --model with a file in models/, or --model-name (with --runner or --base-url) for any other model")
    ep = Edgepedia(mode=mode, index_path=args.offline or args.index or DEFAULT_INDEX)
    try:
        chat = Chat(model, ep, hosted=args.hosted, runner=args.runner, base_url=args.base_url, model_name=args.model_name,
                    api_key_env=args.api_key_env, lang=lang, timeout=args.timeout, on_step=on_step)
        ep.check()
    except BaseException:
        ep.close()
        raise
    return chat


def main(argv=None):
    p = argparse.ArgumentParser(prog="python3 -m edgepedia")
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("download", help="download a corpus size")
    d.add_argument("size", choices=SIZES)
    d.add_argument("--to", default=DEFAULT_FOLDER, help=f"the folder the release folder goes in (default {DEFAULT_FOLDER})")
    d.add_argument("--from", dest="source", metavar="ADDRESS", help="the address under which the release folders sit")
    b = sub.add_parser("build-index", help="build a local search index from a downloaded corpus release")
    b.add_argument("release", nargs="?", help=f"the release folder (default: the one download wrote in {DEFAULT_FOLDER})")
    b.add_argument("--out", default=DEFAULT_INDEX)
    a = sub.add_parser("ask", help="ask a model one question, with Edgepedia articles")
    a.add_argument("question", nargs="?")
    add_chat_args(a)
    c = sub.add_parser("chat", help="a conversation: one question per line, until end of input")
    add_chat_args(c)
    args = p.parse_args(argv)
    if args.command == "ask" and args.question is None:
        if args.offline and not os.path.exists(os.path.expanduser(args.offline)) and not args.offline.endswith(".sqlite"):
            args.question, args.offline = args.offline, ""
        else:
            p.error("the following arguments are required: question")

    if args.command == "download":
        from .download import download
        download(args.size, args.to, args.source)
        return 0
    if args.command == "build-index":
        from .offline import build_index, find_release
        build_index(args.release or find_release(DEFAULT_FOLDER), args.out)
        return 0
    with chat_from(args, on_step=lambda line: print(line, file=sys.stderr, flush=True)) as chat:
        if args.command == "ask":
            report(chat.ask(args.question))
            return 0
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
        if interactive:
            try:
                import readline  # noqa: F401
            except ImportError:
                pass
        while True:
            if interactive:
                try:
                    line = input("> ")
                except EOFError:
                    print(file=sys.stderr)
                    return 0
            else:
                if sys.stdin.isatty():
                    print("> ", end="", file=sys.stderr, flush=True)
                line = sys.stdin.readline()
                if not line:
                    if sys.stdin.isatty():
                        print(file=sys.stderr)
                    return 0
            prompt = line.rstrip("\r\n")
            if prompt.strip():
                try:
                    report(chat.ask(prompt))
                except FAILURES as e:  # a failed turn is said and skipped; the conversation is as it was before it
                    print(f"error: {e}", file=sys.stderr, flush=True)
                print(flush=True)


def report(result):
    print(result["answer"])
    if result["articles"]:  # the harness's own list, after the model's text
        print("\nEdgepedia articles:\n" + "\n".join(result["articles"]))


FAILURES = (ValueError, RuntimeError, LookupError, OSError, sqlite3.Error, http.client.HTTPException)


def run(fn):
    try:
        sys.exit(fn())
    except KeyboardInterrupt:
        if sys.stdin.isatty() or sys.stderr.isatty():
            print(file=sys.stderr)
        sys.exit(130)
    except FAILURES as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    run(main)
