"""The chat loop: a conversation with any OpenAI-style /chat/completions endpoint, answered with Edgepedia articles.

Each turn: up to 3 candidate articles for the prompt, found without the model (Edgepedia.candidates); their titles,
addresses, and snippets offered to the model in one call, whose reply names the ones it wants; then the answer, asked
from the conversation so far with the chosen articles in full ahead of the prompt, or the prompt alone. The
conversation keeps only prompts and answers. In mode "tools" both calls carry the one tool, ask_edgepedia (the offer
with calling forbidden), so every call opens with the same request, byte for byte, up to the newest user message.
"""
import http.client
import json
import math
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request

from .client import CREDIT, LANG_RE, SITE, USER_AGENT


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization when a redirect crosses scheme or host:port."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old = urllib.parse.urlsplit(req.full_url)
        new = urllib.parse.urlsplit(new_req.full_url)
        if (old.scheme.lower(), old.netloc.lower()) != (new.scheme.lower(), new.netloc.lower()):
            for hdrs in (new_req.headers, new_req.unredirected_hdrs):
                for key in list(hdrs):
                    if key.lower() == "authorization":
                        hdrs.pop(key, None)
        return new_req


_OPENER = urllib.request.build_opener(_SafeRedirectHandler())

FATAL_ENDPOINT_PREFIXES = (
    "Nothing answers at ",
    "the model endpoint answered 401:",
    "the model endpoint answered 403:",
    "the model endpoint answered 404:",
)


def is_fatal_endpoint_error(err, include_timeout=False):
    if not isinstance(err, RuntimeError):
        return False
    msg = str(err)
    if msg.startswith(FATAL_ENDPOINT_PREFIXES):
        return True
    if msg.startswith("the model endpoint at ") and " cannot be reached:" in msg:
        return True
    return include_timeout and msg.startswith("No reply from the model at ")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS = os.path.join(HERE, "prompts")
CANDIDATES = 3
MAX_LOOKUP_ROUNDS = 6
TIMEOUT = 600
NOT_LOCAL = "The full article is at {url}; it is not in the local copy, so only its snippet is here."

TOOLS = [
    {"type": "function", "function": {
        "name": "ask_edgepedia",
        "description": "Look something up in Edgepedia, an encyclopedia. Returns the best-matching article in full, "
                       "and the title, address, and snippet of up to 2 further matches.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "A subject's name or a short question"},
            "lang": {"type": "string", "description": "Optional: the user's language as a two-letter code, when it is not English"}},
            "required": ["query"]}}},
]

# Each local runner's usual address, and where the model file names the model for it.
RUNNERS = {
    "llama.cpp": ("http://127.0.0.1:8080/v1", ("weights", "gguf")),
    "ollama": ("http://127.0.0.1:11434/v1", ("runners", "ollama")),
    "lm-studio": ("http://127.0.0.1:1234/v1", ("runners", "lm_studio")),
    "vllm": ("http://127.0.0.1:8000/v1", ("weights", "huggingface")),
    "mlx": ("http://127.0.0.1:8080/v1", ("runners", "mlx")),
}


def load_model(path):
    expanded = os.path.expanduser(path)
    if not os.path.exists(expanded) and not os.path.isabs(expanded):
        candidate = os.path.join(HERE, path)
        if os.path.exists(candidate):
            expanded = candidate
    with open(expanded, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except ValueError as e:
            raise ValueError(f"{expanded} is not valid JSON: {e}") from None
    if not isinstance(data, dict):
        raise ValueError(f"{expanded} must contain a JSON object")
    return data


def _prompt(name):
    with open(os.path.join(PROMPTS, name), encoding="utf-8") as f:
        return f.read().strip()


def picks(reply, count):
    """The article numbers a reply to the offer names, in the order offered, each once: the numbers 1 to count in its
    visible text, which is what follows the last closing think/thought tag (with an unclosed thinking block dropped);
    "1-3" is 1, 2, and 3. A reply whose first word is "none" or "no" (other than "No. 1" or "No problem"), with no
    number, or empty: []."""
    text = re.split(r"<\|?/\|?(?:think|thought)\|?>|<channel\|>", reply or "", flags=re.I)[-1]
    text = re.sub(r"(?:<\|?(?:think|thought)\|?>|<\|channel>thought\b).*", "", text, flags=re.I | re.S)
    if re.match(r"\W*(?:none\b|no\b(?![ \t]*\.?[ \t]*\d|[ \t]+problem\b))", text, re.I):
        return []
    cleaned = re.sub(r"\b\d{1,3}(?:,\d{3})+\b|\d+(?:\.\d+)+\b|\b\d{4}-\d{1,2}-\d{1,2}\b", " ", text)
    named = set()
    for low, sep, high in re.findall(r"(?<![\w\u2013\u2212-])([1-9]\d{0,5})([ \t]*[-\u2013][ \t]*(\d+)(?!\w))?(?!\w)", cleaned):
        lo = int(low)
        if not high:
            if 1 <= lo <= count:
                named.add(lo)
            continue
        hi = count if len(high) > 6 else int(high)  # a range's end past 6 digits is the last one offered
        if (" " in sep or "\t" in sep) and hi > count:  # separator dash before a year/number (e.g. "2 - 1999")
            if 1 <= lo <= count:
                named.add(lo)
            continue
        named.update(range(lo, min(hi, count) + 1))  # clipped to 1..count first
    return sorted(named)


def _args(raw):
    """A tool call's arguments as a dict, or an error message for the model."""
    if isinstance(raw, dict):
        return raw, None
    try:
        args = json.loads(raw) if raw not in (None, "") else {}
    except (TypeError, ValueError):
        return None, "the arguments are not JSON; send a JSON object such as {\"query\": \"Tewodros II\"}"
    if not isinstance(args, dict):
        return None, "the arguments must be a JSON object such as {\"query\": \"Tewodros II\"}"
    return args, None


class Chat:
    def __init__(self, model, ep, hosted=False, runner=None, base_url=None, model_name=None, lang="en", timeout=TIMEOUT,
                 api_key_env=None, on_step=None):
        """By default the model runs on this machine: llama.cpp at its usual address, or the runner named.
        hosted: the model file's hosted endpoint instead. base_url and model_name: any OpenAI-style endpoint and
        the name it knows the model by, overriding the model file (such an endpoint gets a key only from the
        environment variable api_key_env names). on_step, if given, is called with one plain line per step of a turn
        as it happens (what Edgepedia offered, what the model chose, what it looked up); the library prints nothing."""
        if not isinstance(model, dict):
            raise ValueError("model must be a JSON object")
        if model.get("mode") not in ("tools", "prefetch"):
            raise ValueError("model mode must be 'tools' or 'prefetch'")
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a positive number of seconds")
        if hosted and runner:
            raise ValueError("pass either --hosted or a local runner (--runner), not both")
        max_tokens = model.get("max_tokens", 4096)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError("model max_tokens must be a positive integer")
        read_max = model.get("read_max_chars", 16000)
        min_read = len(CREDIT.format(url=SITE + "/" + "x" * 100)) + 1
        if read_max is not None and (isinstance(read_max, bool) or not isinstance(read_max, int) or read_max < min_read):
            raise ValueError(f"model read_max_chars must be null or an integer >= {min_read}")
        self.model = model
        self.ep = ep
        self.lang = lang
        self.timeout = timeout
        self.runner = None
        self._last_finish_reason = None
        self._tools_refused = False  # the endpoint answered 400 to the tool list on an answer call
        self._tool_choice_none_refused = False  # the endpoint answered 400 to tool_choice "none" only
        self.on_step = on_step
        label = model.get("name") or model_name or "model"
        if hosted:
            side = model.get("hosted") if isinstance(model.get("hosted"), dict) else {}
            where = "hosted"
        else:
            runner = runner or "llama.cpp"
            if runner not in RUNNERS:
                raise ValueError(f"the runner is one of: {', '.join(RUNNERS)}")
            address, (group, key) = RUNNERS[runner]
            group_cfg = model.get(group) if isinstance(model.get(group), dict) else {}
            side = {"base_url": address, "model": group_cfg.get(key)}
            where = runner
            self.runner = None if base_url else runner
        name = model_name or side.get("model")
        if not name:
            raise ValueError(f"{label}: the model file names no {where} model; pass --model-name, "
                             f"{'or a local runner with --runner' if where == 'hosted' else 'or --hosted'}")
        base = base_url or side.get("base_url")
        if not base:
            raise ValueError(f"{label}: the model file names no {where} base_url; pass --base-url")
        if not re.match(r"^https?://", base, re.I):
            raise ValueError(f"base_url must start with https:// or http://, not {base!r}")
        self.base_url = base.rstrip("/")
        self.model_name = name
        key_env = api_key_env or (None if base_url else side.get("api_key_env"))
        self.api_key = os.environ.get(key_env) if key_env else None
        if key_env and not self.api_key:
            raise ValueError(f"set {key_env} to the endpoint's key")
        self.system = _prompt("system.md")
        self.offer = _prompt("offer.md")
        self.heading = _prompt("articles.md")
        # The conversation: the system message, then each turn's prompt as typed and its answer. Never article text.
        self.history = [{"role": "system", "content": self.system}]

    def close(self):
        if hasattr(self.ep, "close"):
            self.ep.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def ask(self, prompt):
        """One turn of the conversation. Returns {"answer", "articles", "lookups", "messages"}: articles is the harness's
        own list of the addresses of the chosen articles whose full text was given to the model and of any article
        ask_edgepedia returned in full, in order, each once; lookups holds the offer ({"tool": "offer",
        "args": {"offered": [addresses]}, "urls": the chosen}) and each ask_edgepedia call; messages is what the answer
        call sent, with the answer at the end."""
        lookups = []
        chosen = self._choose(prompt, lookups)
        if chosen:
            texts = [a["markdown"] if a["markdown"] is not None
                     else f"# {a['title']}\n\n{a['snippet']}\n\n{NOT_LOCAL.format(url=a['url'])}\n" for a in chosen]
            content = self.heading + "\n\n" + "\n".join(texts) + "\n" + prompt
        else:
            content = prompt
        messages = self.history + [{"role": "user", "content": content}]
        answer = self._answer(messages, lookups)
        self.history += [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
        articles = list(dict.fromkeys(u for x in lookups for u in x["urls"]))
        return {"answer": answer, "articles": articles, "lookups": lookups, "messages": messages}

    def _step(self, line):
        if self.on_step:
            self.on_step(line)

    def _choose(self, prompt, lookups):
        """The candidates, offered to the model in one call that may not call a tool; the ones its reply names, read."""
        entry = {"tool": "offer", "args": {"offered": []}, "ok": False, "urls": [], "error": None}
        lookups.append(entry)
        try:
            found = self.ep.candidates(prompt, k=CANDIDATES, lang=self.lang)[:CANDIDATES]
        except Exception as e:
            if getattr(self.ep, "mode", None) in ("live", "offline"):
                raise
            entry["error"] = str(e) or type(e).__name__
            self._step(f"Edgepedia lookup failed ({entry['error']}); answering without preloaded articles.")
            return []
        entry["args"]["offered"] = [h["url"] for h in found]
        self._step("Edgepedia offered: " + (", ".join(h["title"] for h in found) or "none"))
        if not found:
            entry["ok"] = True
            return []
        listing = "\n\n".join(f"{i}. {h['title']}, {h['url']}\n{h['snippet']}" for i, h in enumerate(found, 1))
        offer = {"role": "user", "content": prompt + "\n\n" + self.offer.replace("{articles}", listing)}
        try:
            reply = self._no_calls(self.history + [offer]).get("content")  # a tool call with no text reads as none
        except Exception as e:
            if is_fatal_endpoint_error(e, include_timeout=True):
                raise
            entry["error"] = str(e) or type(e).__name__
            self._step(f"Offer skipped ({entry['error']}); answering without preloaded articles.")
            return []
        entry["ok"] = True
        chosen = []
        for i in picks(reply if isinstance(reply, str) else "", len(found)):
            try:
                a = self.ep.read(found[i - 1]["url"], max_chars=self.model.get("read_max_chars", 16000), lang=self.lang)
            except Exception as e:  # an article that cannot be read now is left out
                entry["error"] = str(e) or type(e).__name__
                continue
            chosen.append(a)
            if a["markdown"] is not None:  # listed only when its text was given to the model, not its snippet alone
                entry["urls"].append(a["url"])
        labels = [a["title"] if a["markdown"] is not None else f"{a['title']} (snippet only; not in local copy)" for a in chosen]
        self._step("The model chose: " + (", ".join(labels) or "none"))
        return chosen

    def _answer(self, messages, lookups):
        """The answer call; in mode "tools" with ask_edgepedia, its calls run for up to MAX_LOOKUP_ROUNDS rounds."""
        forced_retry = False
        tools = self.model["mode"] == "tools"
        for round_ in range(MAX_LOOKUP_ROUNDS + 1 if tools else 1):
            final = round_ == MAX_LOOKUP_ROUNDS
            message = self._no_calls(messages) if final else self._complete(messages, tools=tools)
            raw_calls = message.get("tool_calls") if tools else None
            calls = [c for c in raw_calls if isinstance(c, dict)] if isinstance(raw_calls, list) else []
            if final or not calls:  # a call on the last round is not run
                forced_retry = final and bool(calls)
                break
            normalized = []
            for idx, call in enumerate(calls):
                cid = call.get("id") if isinstance(call.get("id"), str) and call.get("id") else f"call_{round_}_{idx}"
                fn = call.get("function") if isinstance(call.get("function"), dict) else {}
                raw_args = fn.get("arguments")
                echo_fn = dict(fn)
                if isinstance(raw_args, dict):
                    echo_fn["arguments"] = json.dumps(raw_args, ensure_ascii=False)
                echo_call = dict(call)
                echo_call["id"] = cid
                echo_call["type"] = call.get("type") if isinstance(call.get("type"), str) and call.get("type") else "function"
                echo_call["function"] = echo_fn
                normalized.append((cid, fn, raw_args, echo_call))
            # the model's own reasoning fields go back with its tool calls, as thinking models ask
            echo_msg = {k: v for k, v in message.items()
                        if k in ("content", "tool_calls", "reasoning", "reasoning_content", "reasoning_details")
                        and (k == "content" or v is not None)}
            messages.append(echo_msg | {"role": "assistant", "tool_calls": [c for *_, c in normalized]})
            for cid, fn, raw_args, _ in normalized:
                args, problem = _args(raw_args)
                if problem:
                    lookups.append({"tool": fn.get("name"), "args": raw_args, "ok": False, "urls": [], "error": problem})
                    result = {"error": problem}
                else:
                    result = self._lookup(lookups, fn.get("name"), args)
                messages.append({"role": "tool", "tool_call_id": cid, "content": json.dumps(result, ensure_ascii=False)})
        if forced_retry or not (message.get("content") or "").strip():  # no answer: once more, with no tool called
            message = self._post(messages, False) if forced_retry else self._no_calls(messages)
            if not (message.get("content") or "").strip():
                note = " (the reply hit max_tokens, likely while reasoning)" if self._last_finish_reason == "length" else ""
                raise RuntimeError(f"the model at {self.base_url} gave no answer after {len(lookups) - 1} lookups{note}")
        answer = message.get("content") or ""
        messages.append({"role": "assistant", "content": answer})
        return answer

    def _no_calls(self, messages):
        """A reply that calls no tool. In mode "tools" the tool list still goes with it, calling forbidden
        (tool_choice "none"), so the request opens as the answer call's does."""
        return self._complete(messages, tools=self.model["mode"] == "tools", final=True)

    def _lookup(self, lookups, name, args):
        """ask_edgepedia: the best match read in full, and up to 2 further matches by title, address, and snippet."""
        entry = {"tool": name, "args": args, "ok": False, "urls": [], "error": None}
        lookups.append(entry)
        raw_lang = str(args.get("lang") or "").strip()
        lang = raw_lang.lower() or str(self.lang or "en").strip().lower() or "en"
        try:
            if not LANG_RE.match(lang):
                raise ValueError(f"lang is a language code such as zh (Chinese) or fr (French), not {raw_lang or self.lang!r}")
            if name != "ask_edgepedia":
                raise ValueError(f"no tool named {name}; the one tool is ask_edgepedia")
            query = str(args.get("query") or "").strip()
            if not query:
                raise ValueError("ask_edgepedia needs a query: a subject's name or a short question")
            hits = self.ep.search(query, k=CANDIDATES, lang=lang)
            if not hits:
                raise LookupError(f"Edgepedia has no article for this: {query}")
            if hits[0].get("match") == "misspelling":  # the live search guessed at other words: nothing is read
                raise LookupError(f"Edgepedia found no article for these words: {query}. Ask with the subject's name alone.")
            result = self.ep.read(hits[0]["url"], max_chars=self.model.get("read_max_chars", 16000), lang=lang)
            if result.get("markdown") is None:
                result["note"] = NOT_LOCAL.format(url=result["url"])
            else:
                entry["urls"] = [result["url"]]
            result["more"] = [{"title": h["title"], "url": h["url"], "snippet": h["snippet"]}
                              for h in hits[1:] if h.get("match") != "misspelling"][:CANDIDATES - 1]
        except Exception as e:  # any failure goes back to the model as an error result, never a crash
            entry["error"] = str(e) or type(e).__name__
            self._step(f"The model looked up: nothing found for: {args.get('query') or ''}")
            return {"error": entry["error"]}
        entry["ok"] = True
        label = result["title"] if result.get("markdown") is not None else f"{result['title']} (snippet only; not in local copy)"
        self._step(f"The model looked up: {label}")
        return result

    def _complete(self, messages, tools, final=False):
        """One chat completion. An endpoint that answers 400 to tool_choice "none" drops tools only on final/offer calls;
        one that answers 400 to tools on an answer call keeps tools off for the rest of the conversation."""
        if not tools or self._tools_refused or (final and self._tool_choice_none_refused):
            return self._post(messages, False)
        try:
            return self._post(messages, True, final)
        except RuntimeError as e:
            if not str(e).startswith("the model endpoint answered 400:"):
                raise
        message = self._post(messages, False)
        if final:
            self._tool_choice_none_refused = True
        else:
            self._tools_refused = True
            self._step("Note: endpoint refused tools; continuing without ask_edgepedia.")
        return message

    def _post(self, messages, tools, final=False):
        self._last_finish_reason = None
        body = {"model": self.model_name, "messages": messages, "max_tokens": self.model.get("max_tokens", 4096)}
        if tools:
            body["tools"] = TOOLS
            if final:
                body["tool_choice"] = "none"
        headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(body).encode("utf-8"), headers=headers)
        try:
            with _OPENER.open(req, timeout=self.timeout) as r:
                raw = r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as e:
            try:
                err_body = e.read().decode("utf-8", "replace")[:500]
            finally:
                e.close()
            raise RuntimeError(f"the model endpoint answered {e.code}: {err_body}") from None
        except (TimeoutError, socket.timeout):
            raise RuntimeError(self._waited()) from None
        except urllib.error.URLError as e:
            if isinstance(e.reason, (TimeoutError, socket.timeout)):
                raise RuntimeError(self._waited()) from None
            if self.runner and isinstance(e.reason, ConnectionRefusedError):
                example = {"llama.cpp": "llama-cpp", "lm-studio": "lm-studio"}.get(self.runner, self.runner)
                hosted_cfg = self.model.get("hosted") if isinstance(self.model.get("hosted"), dict) else {}
                hosted = ", or pass --hosted for the model file's hosted endpoint" if hosted_cfg.get("model") else ""
                raise RuntimeError(f"Nothing answers at {self.base_url}: start {self.runner} as examples/{example}.md says{hosted}.") from None
            raise RuntimeError(f"the model endpoint at {self.base_url} cannot be reached: {e.reason}") from None
        except (http.client.HTTPException, OSError) as e:
            raise RuntimeError(f"the model endpoint at {self.base_url} dropped the connection: {e}") from None
        try:
            answer = json.loads(raw)
        except ValueError:
            raise RuntimeError(f"the model endpoint at {self.base_url} did not return JSON: {raw[:200]}") from None
        if (not isinstance(answer, dict) or not isinstance(answer.get("choices"), list)
                or not answer["choices"] or not isinstance(answer["choices"][0], dict)):
            raise RuntimeError(f"the model endpoint gave no answer: {json.dumps(answer)[:500]}")
        choice = answer["choices"][0]
        self._last_finish_reason = choice.get("finish_reason")
        msg = choice.get("message")
        if not isinstance(msg, dict):
            return {}
        if isinstance(msg.get("content"), list):  # content as a list of parts: their text, joined
            msg = dict(msg, content="".join(p if isinstance(p, str) else p.get("text") or "" for p in msg["content"]
                                            if isinstance(p, (str, dict))))
        return msg

    def _waited(self):
        return (f"No reply from the model at {self.base_url} within {self.timeout:g} s (one chat completion); a local "
                "runner may still be loading the model. Try again, or pass --timeout with more seconds.")
