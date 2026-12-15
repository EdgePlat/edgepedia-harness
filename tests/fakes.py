"""Three local stand-ins on 127.0.0.1, each started and stopped by its own handle: an Edgepedia API that answers
from recorded responses, a scripted OpenAI-style chat endpoint, and a file server for downloads."""
import json
import os
import re
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LIVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "live")


def _recorded(name):
    with open(os.path.join(LIVE, name), encoding="utf-8") as f:
        return json.load(f)
URL_RE = re.compile(r"https://www\.edgepedia\.org/[a-z0-9-]+")
# Served after every recorded article, so the client's footer removal is exercised on text that is not real.
SYNTHETIC_FOOTER = "\n---\n\n*Topic: Example topic*\n\n*Copyright 2026 Example Publisher.*\n\nLicense: Example License 9.9, https://example.org/license\n"
# A translated article's footer has the site's shape (an italic line, then plain labeled lines), with example values.
SYNTHETIC_TRANSLATED_FOOTER = ("\n---\n*Initially written Jan 1, 2026 · Example review line*\n\nTopic: Example topic › Example subtopic\n\n"
                               "Copyright 2026 Example Publisher\n\nLicense: Example License 9.9, https://example.org/license\n\n"
                               "Source: https://example.org/zh/example\n\nEnglish original: https://example.org/example\n")


# An HTML comment at the end of the served text: the release's records have none, and a live read removes it.
COMMENT = "\n<!-- an editor's note -->\n"


class _Server:
    def __init__(self, handler):
        self.requests = []
        self.health = 200  # the status /api/v1/health answers
        self.health_body = None  # raw bytes for /api/v1/health instead of the recorded JSON (a portal or block page)
        self.lookup_status = None  # a status every search and read answers instead (429: too many requests)
        self.script = None  # for the chat fake: body -> the assistant message to send, or None for the default
        handler.owner = self
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    def stop(self):
        if not self.thread.is_alive():
            return
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(5)


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, obj, ctype="application/json"):
        body = obj if isinstance(obj, bytes) else json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class _SiteHandler(_Handler):
    ARTICLES = {"tewodros-ii", "epj2wbjn9y"}
    ZH = {"富士山", "mount-fuji", "epew8wpqdv"}

    def _article(self, name):
        a = _recorded(name)
        if a.get("section"):  # real API single-section answers carry no footer (web-clone/api/_fetchopts.js)
            return self._send(200, a | {"markdown": a["markdown"] + COMMENT})
        footer = SYNTHETIC_TRANSLATED_FOOTER if a.get("lang", "en") != "en" else SYNTHETIC_FOOTER
        return self._send(200, a | {"markdown": a["markdown"] + COMMENT + footer})

    def do_GET(self):
        u = urllib.parse.urlsplit(self.path)
        self.owner.requests.append({"path": self.path, "headers": dict(self.headers)})
        query = urllib.parse.parse_qs(u.query)
        q, lang = query.get("q", [""])[0], query.get("lang", ["en"])[0]
        if u.path == "/api/v1/health":
            if self.owner.health_body is not None:
                ctype = "application/json" if self.owner.health_body.lstrip().startswith((b"{", b"[")) else "text/html"
                return self._send(self.owner.health, self.owner.health_body, ctype)
            return self._send(self.owner.health, _recorded("health.json"))
        if self.owner.lookup_status:
            return self._send(self.owner.lookup_status, {"error": {"code": "rate_limited", "message": "Too many requests from this address right now."}})
        if u.path == "/api/v1/search" and self.owner.search_answer:  # a test's own answer to every search, or a status
            answer = self.owner.search_answer(q)
            return self._send(answer, {"error": {"message": "Refused."}}) if isinstance(answer, int) else self._send(200, answer)
        if u.path == "/api/v1/search":
            # the site's answers: a guess at a misspelling for the koala question and its run, the article for the word alone
            name = ("search_fuji_zh.json" if lang == "zh" else "search_tewodros_fr.json" if lang == "fr" else
                    "search_koalas_misspelling.json" if q.lower() in ("what do koalas eat?", "koalas eat") else
                    "search_koalas.json" if q.lower() == "koalas" else
                    "search_who_was_tewodros.json" if q.lower().startswith("who") else
                    "search_tewodros.json" if "tewodros" in q.lower() else None)
            return self._send(200, _recorded(name) if name else {"query": q, "results": []})  # nothing recorded: no hits
        if u.path == "/api/v1/articles" and "name" in query:
            name = query["name"][0]
            if name in self.owner.extra_articles:
                return self._send(200, self.owner.extra_articles[name])
            return self._send(404, {"error": {"code": "not_found", "message": "No such article."}})
        ref = urllib.parse.unquote(u.path.rsplit("/", 1)[1]) if u.path.startswith("/api/v1/articles/") else None
        if ref in self.owner.extra_articles:
            return self._send(200, self.owner.extra_articles[ref])
        if lang == "zh" and ref in self.ZH:
            return self._article("article_fuji_zh.json")
        if ref in self.ARTICLES:
            if "section" in query:  # the site's answers to section=reforms and to a heading it does not have
                if query["section"][0].lower() == "reforms":
                    return self._article("article_tewodros_section_reforms.json")
                return self._send(404, _recorded("article_tewodros_section_missing.json"))
            return self._article("article_tewodros_fr.json" if lang == "fr" else "article_tewodros.json")
        return self._send(404, {"error": {"code": "not_found", "message": "No such route."}})


OFFER_QUESTION = "Answer with their numbers"  # in prompts/offer.md: how the fake tells the offer call from the answer call


class _ChatHandler(_Handler):
    """By default: the offer call is answered "1"; the answer call names the first article address its messages hold
    (a credit block's Source line first). owner.script(body) may return a message, a status number, or None."""

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        body = json.loads(raw.decode("utf-8"))
        self.owner.requests.append({"body": body, "headers": dict(self.headers), "raw": raw})
        if self.owner.script:
            message = self.owner.script(body)
            if isinstance(message, int):
                return self._send(message, {"error": {"message": "scripted failure"}})
            if message is not None:
                return self._send(200, {"choices": [{"message": {"role": "assistant"} | message}]})
        msgs = body["messages"]
        if OFFER_QUESTION in (msgs[-1].get("content") or ""):
            return self._send(200, {"choices": [{"message": {"role": "assistant", "content": "1"}}]})
        text = "\n".join(m.get("content") or "" for m in msgs if m["role"] != "system")
        urls = re.findall(r"^Source: Edgepedia, (\S+)$", text, re.M) or URL_RE.findall(text)
        answer = f"According to Edgepedia ({urls[0]}), here is the answer." if urls else "I do not know."
        return self._send(200, {"choices": [{"message": {"role": "assistant", "content": answer}}]})


class _FileHandler(_Handler):
    """Serves the files under owner.root, honoring "Range: bytes=N-"; a path in owner.corrupt is served with
    one byte changed, a path in owner.cut stops after that many bytes (a dropped connection), a path in
    owner.override returns (status, bytes, ctype), and a path in owner.reject_range answers 416 to Range."""

    def do_GET(self):
        self.owner.requests.append({"path": self.path, "headers": dict(self.headers)})
        path = os.path.join(self.owner.root, *urllib.parse.unquote(urllib.parse.urlsplit(self.path).path).strip("/").split("/"))
        rel = os.path.relpath(path, self.owner.root).replace(os.sep, "/")
        if rel in self.owner.override:
            return self._send(*self.owner.override[rel])
        if not os.path.isfile(path):
            return self._send(404, b"not found", "text/plain")
        with open(path, "rb") as f:
            body = f.read()
        if rel in self.owner.corrupt:
            body = body[:-1] + bytes([body[-1] ^ 1])
        if rel in self.owner.endless:  # more than the file, with no length given: ends only when the connection closes
            self.send_response(200)
            self.end_headers()
            try:
                self.wfile.write(body + b"\0" * (4 << 20))
            except OSError:
                pass
            return
        m = re.match(r"bytes=(\d+)-$", self.headers.get("Range") or "")
        start = int(m.group(1)) if m else 0
        if m and (start >= len(body) or rel in self.owner.reject_range):
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{len(body)}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(206 if m else 200)
        if m:
            self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        self.send_header("Content-Length", str(len(body) - start))
        self.end_headers()
        self.wfile.write(body[start:start + self.owner.cut.get(rel, len(body))])


def file_server(root):
    server = _Server(type("FileHandler", (_FileHandler,), {}))
    server.root, server.corrupt, server.cut, server.override, server.reject_range = root, set(), {}, {}, set()
    server.endless = set()
    return server


def fake_site():
    server = _Server(type("SiteHandler", (_SiteHandler,), {}))
    server.extra_articles = {}
    server.search_answer = None
    return server


def fake_chat():
    return _Server(type("ChatHandler", (_ChatHandler,), {}))


def model_file(path, chat_url, mode, key_env=None):
    """A model file whose hosted endpoint is the fake."""
    model = {"name": f"Fake ({mode})", "mode": mode, "max_tokens": 256, "read_max_chars": 3000,
             "hosted": {"base_url": chat_url, "model": "fake-model", "api_key_env": key_env}}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(model, f)
    return path
