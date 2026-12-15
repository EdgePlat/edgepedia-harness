"""The lookup client: search Edgepedia and read an article, with the same shapes in every mode.

    ep = Edgepedia()                         # "auto": the live API when www.edgepedia.org answers, else the local index
    ep = Edgepedia(mode="live")              # always www.edgepedia.org's keyless API
    ep = Edgepedia(mode="offline", index_path="~/edgepedia/index.sqlite")
    ep.search("Tewodros II", k=5)  -> [{"id", "title", "url", "snippet", "where", "lang", "match"}]
    ep.read("tewodros-ii")         -> {"id", "title", "url", "snippet", "markdown", "truncated", "sections", "where", "lang"}
    ep.read("tewodros-ii", section="Reforms")    # one section
    ep.candidates("Who was Tewodros II?")        # up to 3 hits for a prompt, found without a model (the chat's offer)

"where" says where the article's full text is: "online" or "local". "match" is the live search's own word for how a
hit matched ("misspelling" when it guessed at other words), and None offline. An article the local copy does not hold
reads offline as its snippet with "markdown": None. A read over max_chars is cut at a section boundary, with
"truncated": True and "sections" naming the sections left out.
"""
import http.client
import json
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

SITE = "https://www.edgepedia.org"
USER_AGENT = os.environ.get("EDGEPEDIA_USER_AGENT") or "edgepedia-harness/0.1"
DEFAULT_INDEX = "~/edgepedia/index.sqlite"
ID_RE = re.compile(r"^ep[0-9a-z]{8}$")
LANG_RE = re.compile(r"^[a-z]{2,3}(?:-[a-z]{2,4})?$")
HEALTH_SECONDS = 60
NO_INDEX = ("www.edgepedia.org {} and there is no local index; download a size with "
            "'python3 -m edgepedia download top50k' and build one with: "
            "python3 -m edgepedia build-index <downloaded release folder> --out {}")


class Unreachable(OSError):
    """www.edgepedia.org did not answer: no network, a timeout, a server error, or a page that is not the API's."""
    code = None  # the status the site answered with, when it answered


class RateLimited(RuntimeError):
    """www.edgepedia.org answered 429: too many requests from this address right now."""


class Refused(RuntimeError):
    """www.edgepedia.org answered with a refusal other than 429 (a 403, say)."""


def _answered(cls, code, message):
    e = cls(f"Edgepedia answered {code}: {message}")
    e.code = code
    return e


def fold(text):
    """The site's alias key: case, width, Latin accents, and punctuation folded (the site's own folding of names)."""
    s = unicodedata.normalize("NFKC", str(text)).lower()
    s = "".join(c for c in unicodedata.normalize("NFD", s) if not 0x300 <= ord(c) <= 0x36F)
    s = unicodedata.normalize("NFC", s)
    s = "".join(c if unicodedata.category(c)[0] in "LNM" else " " for c in s)
    return " ".join(s.split())


# A footer line the site puts after an article's last rule: italic (English), or one of the plain labeled lines
# that end a translated article.
FOOTER_LINE = re.compile(r"^(?:\*[^*].*\*|(?:Topic|License|Source|English original): .*|Copyright .*)$")
# A stored footer's own italic lines: used on 2nd+ passes of strip_footer() for articles that store their footer twice.
STORED_FOOTER_LINE = re.compile(r"^\*(?:Topic: |Initially written |Copyright \d{4} ).*\*$")
# The credit block every read ends with, live or offline: a rule, then Source, the API, and License. A downloaded
# release's records carry it; a live read gets it here, with the article's own address.
CREDIT = ("\n---\n\nSource: Edgepedia, {url}\n"
          "Latest version and 30 more languages: https://www.edgepedia.org/api/v1\n"
          "License: Edgepedia Community License 1.1. Free to use, share, and adapt, including commercially, with credit to "
          "Edgepedia. Organizations with more than USD 100 million in yearly revenue or more than 100 million monthly users "
          "need a separate license. AI training is open to everyone. Full terms: https://www.edgepedia.org/edgepedia/license\n")
CREDIT_RE = re.compile(r"\n\n---\n\nSource: Edgepedia, \S+\n[^\n]+\nLicense: [^\n]+\n\Z")


def strip_comments(markdown):
    """Remove HTML comments (<!-- ... -->, across lines), as the release's records have them removed."""
    return re.sub(r"<!--.*?-->", "", markdown, flags=re.S).rstrip() + "\n"


def strip_footer(markdown):
    """The article as served at /<slug>.md, without HTML comments, its License line, and its footer (the lines after
    the last rule, including a doubled stored footer)."""
    text = re.sub(r"\n+License: [^\n]*\n*\Z", "\n", strip_comments(markdown))
    lines = text.rstrip().split("\n")
    found = False
    while True:
        rules = [i for i, ln in enumerate(lines) if ln.strip() == "---"]
        if not rules:
            break
        rule = rules[-1]
        tail = [l.strip() for l in lines[rule + 1:] if l.strip()]
        rx = STORED_FOOTER_LINE if found else FOOTER_LINE
        if not tail or not all(rx.match(l) for l in tail):
            break
        lines = "\n".join(lines[:rule]).rstrip().split("\n")
        found = True
    return "\n".join(lines).rstrip() + "\n"


def split_credit(markdown):
    """A release record's markdown -> (the article, its credit block); the block is "" when there is none."""
    m = CREDIT_RE.search(markdown or "")
    return (markdown[:m.start() + 1], markdown[m.start() + 1:]) if m else (markdown, "")


def sections(markdown, references=True):
    """The article's sections: "Lead" (the opening), then each ## heading. The live API names them without
    References (references=False); a read names and gives References too. -> [(name, start, end)]"""
    heads = [(m.group(1).strip(), m.start()) for m in re.finditer(r"^## (.+)$", markdown, re.M)]
    spans = [("Lead", 0, heads[0][1] if heads else len(markdown))]
    spans += [(name, start, heads[i + 1][1] if i + 1 < len(heads) else len(markdown)) for i, (name, start) in enumerate(heads)]
    return [s for s in spans if references or s[0].lower() != "references"]


def cut(markdown, max_chars, skip=()):
    """At most max_chars, cut at the last section heading that fits with text above it (not only headings, as in
    one section read), else at the last paragraph break, else at the last line break (a reference list has no
    blank lines), else at the last space, never leaving only headings. -> (text, truncated, the names of the sections not wholly in the text)"""
    if markdown is None or max_chars is None or len(markdown) <= max_chars:
        return markdown, False, []
    if max_chars <= 0:
        return "", True, [name for name, _, _ in sections(markdown) if name not in skip]
    head = markdown[:max_chars]
    has_text = lambda s: re.search(r"^[^#\s]", s, re.M)  # a line that is not a heading
    matches = list(re.finditer(r"\n#{2,6} ", head))
    heads = [
        m.start()
        for idx, m in enumerate(matches)
        if has_text(head[matches[idx - 1].start() if idx else 0:m.start()])
    ]
    at = heads[-1] if heads else next((i for i in (head.rfind("\n\n"), head.rfind("\n"), head.rfind(" ")) if i > 0 and has_text(head[:i])), -1)
    text = (head[:at] if at > 0 else head[:max_chars - 1]).rstrip() + "\n"
    kept = len(text.rstrip())
    left = [name for name, _, end in sections(markdown) if len(markdown[:end].rstrip()) > kept and name not in skip]
    return text, True, left


def section_of(markdown, title, heading):
    """One section, as the live API's section= gives it: "# Title", then the section with its subsections.
    The heading or a word of it; "lead" is the opening; "References" is the reference list."""
    spans = sections(markdown)
    want = " ".join(str(heading).lower().split())
    found = [s for s in spans if s[0].lower() == want] or [s for s in spans if want and want in s[0].lower()]
    if not found:  # the same words as the site's answer, which lists the sections without References
        raise LookupError(f'No section of "{title}" is headed "{heading}". Its sections: '
                          f'{"; ".join(s[0] for s in sections(markdown, references=False))}.')
    name, start, end = found[0]
    body = markdown[start:end].strip()
    return (body if name == "Lead" else f"# {title}\n\n{body}") + "\n", name


def article(found, markdown, max_chars, where, lang, section=None, credit=""):
    """The one shape every read returns, live or offline. The credit block stays at the end of the text, cut or
    not, so the article's address is always in what is returned."""
    if markdown is not None and max_chars is not None and max_chars < len(credit) + 1:
        raise ValueError(f"max_chars ({max_chars}) is too small to include the credit block ({len(credit)} characters)")
    room = None if max_chars is None else max_chars - len(credit)
    text, truncated, left = cut(markdown, room, skip=(section,))
    return {"id": found["id"], "title": found["title"], "url": found["url"], "snippet": found["snippet"],
            "markdown": None if text is None else text + credit, "truncated": truncated, "sections": left,
            "where": where, "lang": lang}


def _lang_folder(path):
    folder, _, rest = path.partition("/")
    low = folder.lower()
    if rest and "/" not in rest and low != "api" and LANG_RE.match(low):
        return low, rest
    return None, path


def ref_of(ref):
    """An id, a slug, a title, or an article address, as the part after the site's host.
    -> (ref, language), the language an address's folder names (/zh/<slug>), else None."""
    ref = str(ref).strip()
    m = re.match(r"^(?i:(?:https?://)?(?:www\.)?edgepedia\.org)/([^?#]*)", ref)
    lang = None
    if m:
        ref = urllib.parse.unquote(m.group(1)).strip("/")
        if ref.lower().endswith(".md"):
            ref = ref[:-3]
        lang, ref = _lang_folder(ref)
    else:
        if not any(c.isspace() for c in ref):
            ref = re.sub(r"[?#].+$", "", ref)
            if ref.lower().endswith(".md"):
                ref = ref[:-3]
    return ref, lang


def bare(lang):
    """The language code the site takes: "zh-cn" and "pt-BR" -> "zh" and "pt"."""
    return str(lang or "en").strip().lower().split("-")[0] or "en"


def lang_of(url):
    """The language of a live result: its address's language folder (/fr/<slug>), else English."""
    m = re.match(r"^https?://[^/]+/([^?#]*)", url or "", re.I)
    if not m:
        return "en"
    lang, _ = _lang_folder(m.group(1).strip("/"))
    return lang or "en"


def search_text(text, limit=300):
    """What a live search sends as q: at most limit characters, cut at a word boundary where there is one."""
    text = str(text or "").strip()
    cut = text[:limit]
    if len(text) > limit and not text[limit].isspace() and re.search(r"\s", cut):
        trimmed = re.sub(r"\s+\S*$", "", cut).strip()
        if len(trimmed) >= limit // 2:
            cut = trimmed
    return cut.strip()


def _index_file(path):
    """Resolve an index path (accepting a folder containing index.sqlite), or return None if no index file is there."""
    if os.path.isfile(path):
        return path
    if os.path.isdir(path):
        inside = os.path.join(path, "index.sqlite")
        if os.path.isfile(inside):
            return inside
    return None


class Edgepedia:
    def __init__(self, mode="auto", index_path=None, base_url=SITE, timeout=30):
        if mode not in ("auto", "live", "offline"):
            raise ValueError("mode is 'auto', 'live', or 'offline'")
        self.mode = mode
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.index_path = os.path.expanduser(index_path or DEFAULT_INDEX)
        self._index = None
        self._health = None  # (answered, when, what the site did when it did not answer)
        if mode == "offline":
            self._local()  # an offline client without an index fails now, with the command that builds one

    def close(self):
        if self._index is not None:
            self._index.close()
            self._index = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # --- where a lookup goes ---

    def online(self):
        """Whether the live API is used now: forced by the mode, or in auto mode one health request, remembered a minute."""
        if self.mode != "auto":
            return self.mode == "live"
        if self._health is None or time.monotonic() - self._health[1] > HEALTH_SECONDS:
            why = "answered with a page that is not the API's"
            try:  # only a 2xx healthy JSON answer counts; a block page, a portal, a 403, a 429, or a body cut short does not
                h = self._get("/api/v1/health", timeout=min(self.timeout, 5) if self.timeout else 5)
                answered = isinstance(h, dict) and h.get("status") in ("pass", "warn")
                if not answered and isinstance(h, dict) and h.get("status") == "fail":
                    why = "reported status fail"
            except (Unreachable, LookupError, RuntimeError) as e:
                answered = False
                if getattr(e, "code", None):
                    why = f"answered {e.code}"
                elif "not the API's" in str(e):
                    why = "answered with a page that is not the API's"
                else:
                    why = "cannot be reached"
            self._health = (answered, time.monotonic(), why)
        return self._health[0]

    def _resolved_index(self):
        return _index_file(self.index_path)

    def _no_index(self):
        why = self._health[2] if self._health and not self._health[0] else "cannot be reached"
        if os.path.isdir(self.index_path):
            target = os.path.join(self.index_path, "index.sqlite")
            return RuntimeError(f"www.edgepedia.org {why} and {self.index_path} is a folder with no index.sqlite; "
                                f"build one with: python3 -m edgepedia build-index <downloaded release folder> --out {target}")
        return RuntimeError(NO_INDEX.format(why, self.index_path))

    def check(self):
        """Fails now, with the command that builds an index, when no lookup could work: auto mode, the site not
        answering, and no local index."""
        if self.mode == "auto" and not self._resolved_index() and not self.online():
            raise self._no_index()

    def _local(self):
        if self._index is None:
            resolved = self._resolved_index()
            if not resolved:
                if self.mode == "auto":
                    raise self._no_index()
                if os.path.isdir(self.index_path):
                    target = os.path.join(self.index_path, "index.sqlite")
                    raise FileNotFoundError(f"{self.index_path} is a folder, not an index file (and has no index.sqlite inside it); "
                                            f"build it with: python3 -m edgepedia build-index <downloaded release folder> --out {target}")
                raise FileNotFoundError(f"no index at {self.index_path}; build it with: "
                                        f"python3 -m edgepedia build-index <downloaded release folder> --out {self.index_path}")
            from .offline import Index
            self._index = Index(resolved)
        return self._index

    def _either(self, live, local):
        if not self.online():
            return local()
        try:
            return live()
        except Unreachable as e:
            if self.mode == "auto" and self._resolved_index():
                why = (f"answered {e.code}" if getattr(e, "code", None)
                       else "answered with a page that is not the API's" if "not the API's" in str(e)
                       else "cannot be reached")
                self._health = (False, time.monotonic(), why)
                return local()
            raise
        except RateLimited:  # this lookup goes to the local index; the site is not marked down
            if self.mode == "auto" and self._resolved_index():
                return local()
            raise
        except Refused as e:  # 403 mid-session falls back offline in auto mode; 400 Bad Request stays visible
            if self.mode == "auto" and getattr(e, "code", None) == 403 and self._resolved_index():
                return local()
            raise

    # --- the two lookups ---

    def search(self, query, k=5, lang="en"):
        lang = bare(lang)
        return self._either(lambda: self._search_live(query, k, lang), lambda: self._local().search(query, k))

    def candidates(self, prompt, k=3, lang="en"):
        """Up to k articles for a prompt, found without a model: live, _candidates_live; offline, the articles whose
        title or alias the prompt names (Index.phrases)."""
        lang = bare(lang)
        return self._either(lambda: self._candidates_live(prompt, k, lang), lambda: self._local().phrases(prompt, k))

    def _candidates_live(self, prompt, k, lang, requests=5):
        """The search with the prompt cut to 300 characters at a word boundary, its misspelling hits dropped. Short of k:
        each distinct run of consecutive words of that cut text not in COMMON (at most 6 words a run, at most 4 runs,
        longest first) is searched once and gives its first hit that is not a misspelling and not already found; a run of
        several words answered as a misspelling is searched again word by word, longest word first. At most `requests`
        searches in all; a later search that fails keeps what was found. No search's q is over 300 characters."""
        from .offline import _COMMON
        whole = search_text(prompt)  # the runs come from the same cut text the search sends
        raw = self._search_live(whole, k, lang)
        found = [h for h in raw if h["match"] != "misspelling"][:k]
        runs, run = [], []
        for word in fold(whole).split() + [None]:
            if word is not None and word not in _COMMON and len(run) < 6:
                run.append(word)
                continue
            if run and not (len(run) == 1 and run[0].isascii() and len(run[0]) < 3):
                runs.append(run)
            run = [word] if word is not None and word not in _COMMON else []
        queue = list(dict.fromkeys(search_text(" ".join(r)) for r in sorted(runs, key=len, reverse=True)))[:4]
        whole_key = search_text(fold(whole))
        whole_misspelling = bool(raw and raw[0]["match"] == "misspelling")
        searched = set() if (" " in whole_key and whole_misspelling) else {whole_key}
        left = requests - 1
        while queue and left > 0 and len(found) < k:
            q = queue.pop(0)
            if not q or q in searched:
                continue
            searched.add(q)
            if q == whole_key and " " in q and whole_misspelling:
                words = [w for w in sorted(q.split(), key=len, reverse=True) if not (w.isascii() and len(w) < 3)]
                queue[:0] = words
                continue
            left -= 1
            try:
                hits = self._search_live(q, k, lang)
            except (Unreachable, RateLimited, Refused, LookupError):  # what was found stays
                break
            if " " in q and hits and hits[0]["match"] == "misspelling":
                words = [w for w in sorted(q.split(), key=len, reverse=True) if not (w.isascii() and len(w) < 3)]
                queue[:0] = words
                continue
            have = {h["url"] for h in found}
            found += [h for h in hits if h["match"] != "misspelling" and h["url"] not in have][:1]
        return found

    def read(self, ref, max_chars=6000, lang="en", section=None):
        """A long article is cut at a section boundary, with "truncated": True and the "sections" left out;
        section= (a heading, or a word of it) reads just that section. An address with a language folder
        (https://www.edgepedia.org/zh/<slug>) is read in that language."""
        section = section or None
        path, folder = ref_of(ref)
        lang = bare(folder or lang)
        return self._either(lambda: self._read_live(path, max_chars, lang, section),
                            lambda: self._local().read(path, max_chars, section))

    def _search_live(self, query, k, lang):
        k = int(k)
        query = search_text(query)  # every live search: the offer's, the runs', and ask_edgepedia's
        if k <= 0 or not query:
            return []
        params = {"q": query, "limit": max(1, min(k, 30)), "fields": "id,title,url,snippet,excerpt,match"}
        if lang and lang != "en":
            params["lang"] = lang
        answer = self._get("/api/v1/search?" + urllib.parse.urlencode(params))
        results = answer.get("results")
        if not isinstance(results, list):
            raise Unreachable("www.edgepedia.org answered with a page that is not the API's")
        out = []
        for r in results[:k]:
            if not isinstance(r, dict) or not all(isinstance(r.get(f), str) for f in ("id", "title", "url")):
                raise Unreachable("www.edgepedia.org answered with a page that is not the API's")
            out.append({"id": r["id"], "title": r["title"], "url": r["url"], "snippet": r.get("snippet") or r.get("excerpt") or "",
                        "where": "online", "lang": lang_of(r["url"]), "match": r.get("match")})
        return out

    def _read_live(self, path, max_chars, lang, section=None):
        if not path:
            raise LookupError("no article named")
        params = {}
        if "/" in path:
            address = "/api/v1/articles"
            params["name"] = path
        else:
            address = "/api/v1/articles/" + urllib.parse.quote(path, safe="")
        if lang and lang != "en":
            params["lang"] = lang
        if section:
            params["section"] = section
        try:
            a = self._get(address + ("?" + urllib.parse.urlencode(params) if params else ""))
        except LookupError as e:
            if not (section and str(e).startswith("No section")):
                raise
            # a section the API does not serve (References): the whole article, sliced here as offline
            params.pop("section")
            a = self._get(address + ("?" + urllib.parse.urlencode(params) if params else ""))
            if not isinstance(a.get("markdown"), str) or not isinstance(a.get("title"), str):
                raise Unreachable("www.edgepedia.org answered with a page that is not the API's")
            text, name = section_of(strip_footer(a["markdown"]), a["title"], section)
            a = a | {"markdown": text, "section": name}
        if not all(isinstance(a.get(f), str) for f in ("id", "title", "url", "markdown")):
            raise Unreachable("www.edgepedia.org answered with a page that is not the API's")
        found = {"id": a["id"], "title": a["title"], "url": a["url"], "snippet": a.get("snippet") or a.get("excerpt") or ""}
        body = strip_comments(a["markdown"]) if a.get("section") else strip_footer(a["markdown"])
        return article(found, body, max_chars, "online", a.get("lang") or "en", a.get("section"),
                       CREDIT.format(url=a["url"]))

    def _get(self, path, timeout=None):
        req = urllib.request.Request(self.base_url + path, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as r:
                body = r.read()
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("not a JSON object")
            return data
        except ValueError:  # not JSON: a portal, a proxy, or a block page answered instead of the API
            raise Unreachable("www.edgepedia.org answered with a page that is not the API's") from None
        except urllib.error.HTTPError as e:
            try:
                message = json.loads(e.read().decode("utf-8"))["error"]["message"]
            except Exception:
                message = e.reason
            finally:
                e.close()
            if e.code in (404, 410):
                raise LookupError(message if message.startswith("No section") else f"Edgepedia has no article for this: {message}") from None
            raise _answered(Unreachable if e.code >= 500 else RateLimited if e.code == 429 else Refused, e.code, message) from None
        except (OSError, http.client.HTTPException) as e:
            raise Unreachable(f"www.edgepedia.org cannot be reached: {getattr(e, 'reason', e)}") from None
