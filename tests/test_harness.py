"""Four compound tests, one per seam: the live client on recorded answers (the cut and section reads included, live
against offline, and the live candidates); auto mode with the site's health check answering, then failing; the download
and the offline index over a small-size fixture release (a catalog of 21, full text for 8, in a size folder under the
release root), the two download addresses in order and the offline candidates included; and a turn (candidates, the
offer and its reply, the answer call's messages, the shared opening byte for byte, ask_edgepedia, chat over two turns)
in both modes, with the printed list of articles, smoke.py, the runner flags, the runner examples, and the README,
against a fake endpoint. With EDGEPEDIA_FINAL=1, the repository docs must also be in final form (no blank or DRAFT left).

    python3 -m unittest discover -s tests
"""
import gzip
import hashlib
import io
import argparse
import contextlib
import errno
import glob
import json
import os
import pathlib
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.parse
from unittest import mock

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HARNESS)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import smoke  # noqa: E402
import edgepedia.download as dl  # noqa: E402
from edgepedia.__main__ import add_chat_args, chat_from, main  # noqa: E402
from edgepedia.chat import MAX_LOOKUP_ROUNDS, NOT_LOCAL, RUNNERS, TOOLS, Chat, load_model, picks  # noqa: E402
from edgepedia.client import CREDIT, Edgepedia, Refused, Unreachable, cut as cut_markdown, fold, lang_of, ref_of, search_text, split_credit, strip_footer  # noqa: E402
from edgepedia.download import _normalize_base, download  # noqa: E402
from edgepedia.offline import Index, build_index, find_release  # noqa: E402
from fakes import COMMENT, OFFER_QUESTION, fake_chat, fake_site, file_server, model_file  # noqa: E402

# Words no file of the harness may hold (the license text, quoted verbatim, names a product and is left out); built
# from parts so this file does not hold them either.
BARRED = re.compile(r"\b(?:" + "|".join(["ra" + "nk", "impor" + "tance"]) + r")\b|" + "Edge" + "Chat|Community[ -]License 1\\.0|Community-1\\.0")


def tool_call(name, args, i=0):
    return {"tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": args}}], "content": None}


def script(offer="none", *steps):
    """The fake's replies: the offer call gets offer (a reply's text, a message, or a status number); each answer call
    the next step (a message), then the fake's default answer."""
    it = iter(steps)

    def reply(body):
        if OFFER_QUESTION in (body["messages"][-1].get("content") or ""):
            return offer if isinstance(offer, (int, dict)) else {"content": offer}
        return next(it, None)
    return reply

ROOT = os.path.join(HARNESS, "tests", "fixtures", "release")  # the one page's root: the card, the license, the size folders
RELEASE = os.path.join(ROOT, "edgepedia-en-2.2.0-top50k")
HIT_KEYS = ["id", "title", "url", "snippet", "where", "lang", "match"]
ARTICLE_KEYS = ["id", "title", "url", "snippet", "markdown", "truncated", "sections", "where", "lang"]
RECORD_KEYS = ["id", "title", "slug", "url", "topic_path", "geography", "written", "updated", "snippet", "markdown"]
CATALOG_KEYS = ["id", "title", "slug", "url", "snippet", "in_release"]


def jsonl(name):
    with gzip.open(os.path.join(RELEASE, name), "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class Harness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.index = os.path.join(cls.tmp.name, "index.sqlite")
        cls.build_log = io.StringIO()
        cls.built = build_index(RELEASE, cls.index, log=cls.build_log)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_live_client_on_recorded_answers(self):
        tewodros = next(r for r in jsonl("articles/articles-00000.jsonl.gz") if r["id"] == "epj2wbjn9y")
        body, credit = split_credit(tewodros["markdown"])  # the release's text, and the credit block it ends with
        self.assertEqual(credit, CREDIT.format(url=tewodros["url"]))  # the harness's one copy of the words is the release's
        with open(os.path.join(HARNESS, "tests", "fixtures", "live", "article_tewodros.json"), encoding="utf-8") as f:
            self.assertNotIn("Source: Edgepedia", json.load(f)["markdown"])  # the site's answer has no block: the client adds it
        with fake_site() as site:
            ep = Edgepedia(mode="live", base_url=site.url)
            for q in ("Tewodros II", "who was Tewodros II"):
                hits = ep.search(q, k=3)
                self.assertEqual(len(hits), 3)
                self.assertEqual([list(h) for h in hits], [HIT_KEYS] * 3)
                self.assertEqual(hits[0]["url"], "https://www.edgepedia.org/tewodros-ii")
                self.assertEqual({(h["where"], h["lang"]) for h in hits}, {("online", "en")})
                self.assertTrue(hits[0]["snippet"])
            self.assertIn(COMMENT.strip(), ep._get("/api/v1/articles/tewodros-ii")["markdown"])  # the site's text holds a comment
            for ref in ("tewodros-ii", "epj2wbjn9y", "https://www.edgepedia.org/tewodros-ii", "https://WWW.Edgepedia.org/tewodros-ii.md"):
                art = ep.read(ref, max_chars=None)
                self.assertEqual(list(art), ARTICLE_KEYS)
                self.assertEqual(art["markdown"], tewodros["markdown"])  # live: footer, License line, and HTML comments removed, the credit block added
                self.assertEqual((art["truncated"], art["sections"]), (False, []))
            self.assertNotIn("*Copyright", art["markdown"])
            self.assertEqual(ep.candidates("Who was Tewodros II?"), ep.search("Who was Tewodros II?", k=3))  # live: the search's first 3
            # the whole question answered as a misspelling, its one run too: dropped, then the run's words, longest first
            before = len(site.requests)
            koala = ep.candidates("What do koalas eat?")
            self.assertEqual([(h["title"], h["match"]) for h in koala], [("Koala", "partial")])
            self.assertEqual([urllib.parse.parse_qs(urllib.parse.urlsplit(r["path"]).query)["q"][0] for r in site.requests[before:]],
                             ["What do koalas eat?", "koalas eat", "koalas", "eat"])  # within 5 searches
            self.assertEqual({h["match"] for h in ep.search("Tewodros II", k=3)}, {None})  # a recorded answer with no match field
            with open(os.path.join(HARNESS, "tests", "fixtures", "live", "search_koalas_misspelling.json"), encoding="utf-8") as f:
                site.search_answer = (lambda d: lambda q: d)(json.load(f))
            long_prompt = "Tell me how ancient Ethiopian emperors, volcanic Japanese mountains, and marsupial diets compare. " * 5 + "zebrafishmarker"
            qs = lambda n: [urllib.parse.parse_qs(urllib.parse.urlsplit(r["path"]).query)["q"][0] for r in site.requests[n:]]
            before = len(site.requests)
            self.assertEqual(ep.candidates(long_prompt), [])
            sent = qs(before)
            self.assertEqual(len(sent), 5)  # every search a misspelling: 5 searches, no more
            self.assertTrue(long_prompt.startswith(sent[0]) and long_prompt[len(sent[0])] == " ")  # cut at a word boundary
            before = len(site.requests)
            ep.candidates("x" * 5000)  # no space to cut at
            sent += qs(before)
            self.assertTrue(all(len(q) <= 300 and "zebrafish" not in q for q in sent), [len(q) for q in sent])  # nothing past character 300
            with open(os.path.join(HARNESS, "tests", "fixtures", "live", "search_koalas.json"), encoding="utf-8") as f:
                koalas = json.load(f)
            site.search_answer = lambda q: koalas  # every search finds Koala: offered once, each distinct run searched once
            before = len(site.requests)
            self.assertEqual([h["title"] for h in ep.candidates("Koalas and more koalas, then koalas.")], ["Koala"])
            self.assertEqual(qs(before), ["Koalas and more koalas, then koalas.", "koalas"])
            # single-run prompt is not searched twice; repeated runs deduplicate before [:4]; 1-char contraction tails skipped
            before = len(site.requests)
            self.assertEqual([h["title"] for h in ep.candidates("koalas")], ["Koala"])
            self.assertEqual(qs(before), ["koalas"])
            before = len(site.requests)
            site.search_answer = lambda q: koalas if q == "koalas" else {"query": q, "results": []}
            self.assertEqual([h["title"] for h in ep.candidates("alpha beta and alpha beta and alpha beta and alpha beta and koalas")], ["Koala"])
            self.assertIn("koalas", qs(before))
            before = len(site.requests)
            ep.candidates("What's the diet of koalas?")
            self.assertNotIn("s", qs(before))
            # search_text strips leading whitespace before cutting >300-char spaceless/CJK strings
            self.assertEqual(len(search_text(" " + "富士山" * 120)), 300)
            self.assertEqual(len(search_text("\n" + "x" * 400)), 300)
            # malformed non-dict/missing-key JSON from a proxy raises Unreachable instead of AttributeError/KeyError
            site.search_answer = lambda q: []
            with self.assertRaises(Unreachable):
                ep.search("koalas")
            with mock.patch.object(ep, "_get", return_value={}):
                with self.assertRaises(Unreachable):
                    ep.read("tewodros-ii")
            with mock.patch.object(ep, "_get", side_effect=[LookupError("No section named Foo"), {}]):
                with self.assertRaises(Unreachable):
                    ep.read("tewodros-ii", section="Foo")
            site.search_answer = lambda q: koalas if q.startswith("Do") else 429  # a later search refused: what was found stays
            self.assertEqual([h["title"] for h in ep.candidates("Do wombats eat?")], ["Koala"])
            site.search_answer = None
            # the cut: at a boundary, said so, the sections left out named as the site names them, and the block kept at the end
            offline = Edgepedia(mode="offline", index_path=self.index)
            with open(os.path.join(HARNESS, "tests", "fixtures", "live", "article_tewodros_section_missing.json"), encoding="utf-8") as f:
                site_sections = json.load(f)["error"]["sections"]
            for max_chars in (3000, 9000):
                cut = ep.read("tewodros-ii", max_chars=max_chars)
                short, block = split_credit(cut["markdown"])
                self.assertEqual(block, credit)
                self.assertLessEqual(len(cut["markdown"]), max_chars)
                self.assertTrue(body.startswith(short.rstrip("\n")))
                self.assertTrue(body[len(short.rstrip("\n")):].startswith("\n\n"))  # cut at a boundary
                self.assertTrue(cut["truncated"])
                i = site_sections.index(cut["sections"][0])
                self.assertEqual(cut["sections"], site_sections[i:] + ["References"])  # every section from the cut on
                self.assertTrue(all(f"## {h}\n" in short for h in site_sections[1:i]))
                self.assertTrue(all(f"## {h}\n" not in short for h in cut["sections"][1:]))
                self.assertEqual(offline.read("tewodros-ii", max_chars=max_chars) | {"where": "online"}, cut)  # the same cut offline
            # a cut that leaves only the reference list out names it, and section="References" reads it, live and offline
            refs = ep.read("tewodros-ii", max_chars=len(tewodros["markdown"]) - 50)
            self.assertEqual((refs["truncated"], refs["sections"]), (True, ["References"]))
            before = len(site.requests)
            live_refs = ep.read("tewodros-ii", section="References", max_chars=None)
            self.assertTrue(live_refs["markdown"].startswith("# Tewodros II\n\n## References\n\n1. [") and live_refs["markdown"].endswith(credit))
            self.assertTrue(body.endswith(split_credit(live_refs["markdown"])[0].split("\n\n", 1)[1]))
            self.assertEqual(len(site.requests) - before, 2)  # the API serves no References section: the whole article, sliced
            off_refs = offline.read("tewodros-ii", section="references", max_chars=None)
            self.assertEqual(off_refs | {"where": "online"}, live_refs)
            # a reference list longer than the limit has no blank lines: cut at its last line break, never the heading alone
            limit = len(live_refs["markdown"]) // 2
            part_refs = ep.read("tewodros-ii", section="References", max_chars=limit)
            self.assertTrue(part_refs["truncated"] and len(part_refs["markdown"]) <= limit and part_refs["markdown"].endswith(credit))
            part_text = split_credit(part_refs["markdown"])[0]
            self.assertTrue(part_text.startswith("# Tewodros II\n\n## References\n\n1. [") and live_refs["markdown"].startswith(part_text))
            self.assertLess(limit - len(part_refs["markdown"]), max(len(l) for l in live_refs["markdown"].split("\n")) + 2)  # the last line that fits
            self.assertEqual(offline.read("tewodros-ii", section="References", max_chars=limit) | {"where": "online"}, part_refs)
            # a section: the site's own answer to section=reforms is what the client slices offline, by heading or a word of it
            live = ep.read("tewodros-ii", section="Reforms", max_chars=None)
            self.assertTrue(live["markdown"].startswith("# Tewodros II\n\n## Reforms\n\n") and live["markdown"].endswith(credit))
            self.assertEqual((live["truncated"], live["sections"]), (False, []))
            for heading in ("Reforms", "reforms", "reform"):
                self.assertEqual(offline.read("epj2wbjn9y", section=heading, max_chars=None) | {"where": "online"}, live)
            self.assertIn("section=Reforms", site.requests[-1]["path"])
            part = offline.read("tewodros-ii", section="Reforms", max_chars=600)
            self.assertTrue(part["truncated"] and "Reforms" not in part["sections"] and len(part["markdown"]) <= 600)
            self.assertIn("## Reforms\n\nTewodros's", part["markdown"])  # room for less than a paragraph: still text under the heading
            self.assertTrue(offline.read("tewodros-ii", section="lead")["markdown"].startswith("# Tewodros II\n\n**Tewodros II**"))
            with self.assertRaises(LookupError) as missing_live:
                ep.read("tewodros-ii", section="reign")
            with self.assertRaises(LookupError) as missing_offline:
                offline.read("tewodros-ii", section="reign")
            self.assertEqual(str(missing_offline.exception), str(missing_live.exception))  # the same words as the site's 404
            with self.assertRaises(LookupError):
                ep.read("no-such-article")
            # another language goes to the API as lang=; an article not yet in French comes back marked English
            before = len(site.requests)
            self.assertEqual(ep.search("Tewodros II", k=3, lang="fr")[0]["lang"], "en")
            self.assertEqual(ep.read("tewodros-ii", lang="fr")["lang"], "en")
            self.assertTrue(all("lang=fr" in r["path"] for r in site.requests[before:]))
            self.assertFalse(any("lang=" in r["path"] for r in site.requests[:before]))  # English asks exactly as before
            # an article in another language, read by the address its search hit gave (the language folder becomes lang=)
            fuji = ep.search("富士山", k=3, lang="zh-CN")[0]  # a code with a region goes to the site as its bare code
            self.assertTrue(site.requests[-1]["path"].endswith("&lang=zh"))
            self.assertEqual((fuji["lang"], fuji["url"]), ("zh", "https://www.edgepedia.org/zh/%E5%AF%8C%E5%A3%AB%E5%B1%B1"))
            for ref in (fuji["url"], fuji["url"] + ".md", "https://www.edgepedia.org/zh/富士山"):
                zh = ep.read(ref, max_chars=None)
                self.assertEqual((zh["title"], zh["lang"], zh["where"]), ("富士山", "zh", "online"))
                self.assertTrue(zh["markdown"].startswith("# 富士山\n") and "Example" not in zh["markdown"] and "<!--" not in zh["markdown"])
                self.assertTrue(zh["markdown"].endswith(CREDIT.format(url=fuji["url"])))  # its block names its own address
                self.assertEqual(site.requests[-1]["path"], "/api/v1/articles/%E5%AF%8C%E5%A3%AB%E5%B1%B1?lang=zh")
            self.assertEqual(offline.read("https://www.edgepedia.org/fr/tewodros-ii", max_chars=None)["markdown"], tewodros["markdown"])
            # k <= 0 and empty query return [] without calling the API
            before = len(site.requests)
            for q, k in (("Tewodros II", 0), ("Tewodros II", -1), ("", 5), ("   ", 5)):
                self.assertEqual(ep.search(q, k=k), [], (q, k))
            self.assertEqual(len(site.requests), before)
            # ref_of & lang_of: bare slugs with .MD/#/?, uppercase language folder, rejecting /api/ and multi-segment paths, preserving C# and AC/DC
            self.assertEqual(ref_of("tewodros-ii.MD#Reforms"), ("tewodros-ii", None))
            self.assertEqual(ref_of("tewodros-ii?lang=fr"), ("tewodros-ii", None))
            self.assertEqual(ref_of("https://www.edgepedia.org/ZH/tewodros-ii.MD?x=1#y"), ("tewodros-ii", "zh"))
            self.assertEqual(ref_of("https://www.edgepedia.org/api/v1/articles/tewodros-ii")[1], None)
            self.assertEqual(ref_of("https://www.edgepedia.org/fr/a/b")[1], None)
            self.assertEqual((ref_of("AC/DC"), ref_of("C#")), (("AC/DC", None), ("C#", None)))
            self.assertEqual(lang_of("https://www.edgepedia.org/api/v1/articles/tewodros-ii"), "en")
            self.assertEqual(lang_of("https://www.edgepedia.org/ZH/foo"), "zh")
            self.assertEqual(lang_of("https://www.edgepedia.org/fr/a/b"), "en")
            # title containing "/": routed via /api/v1/articles?name=...
            site.extra_articles["AC/DC"] = {
                "id": "epacdc0001", "title": "AC/DC", "url": "https://www.edgepedia.org/ac-dc",
                "snippet": "Australian rock band.", "markdown": "# AC/DC\n\nRock band.\n",
            }
            acdc = ep.read("AC/DC", max_chars=None)
            self.assertEqual((acdc["title"], site.requests[-1]["path"]), ("AC/DC", "/api/v1/articles?name=AC%2FDC"))
            # doubled stored footer stripped, bare rule preserved, and section response preserves trailing rule + italic epigraph
            old_pub = "Edge" + "Chat"
            doubled = (f"# Sample\n\nBody.\n\n---\n\n*Topic: History*\n\n*Copyright 2026 {old_pub} AI.*\n\n"
                       f"---\n\n*Topic: History*\n\n*Copyright 2026 {old_pub} AI.*\n\nLicense: Example\n")
            self.assertEqual(strip_footer(doubled), "# Sample\n\nBody.\n")
            self.assertEqual(strip_footer("# Sample\n\nBody.\n\n---\n"), "# Sample\n\nBody.\n\n---\n")
            site.extra_articles["epigraph-sec"] = {
                "id": "epepigraph", "title": "Epigraph", "url": "https://www.edgepedia.org/epigraph",
                "snippet": "Test.", "section": "Epilogue",
                "markdown": "# Epigraph\n\n## Epilogue\n\nClosing line.\n\n---\n\n*An italic epigraph.*\n" + COMMENT,
            }
            epi = ep.read("epigraph-sec", max_chars=None)
            self.assertIn("---\n\n*An italic epigraph.*\n", epi["markdown"])
            self.assertNotIn("<!--", epi["markdown"])
            # max_chars too small for the credit block raises ValueError; cut handles <= 0 and dangling ## before ###
            for client in (ep, offline):
                with self.assertRaises(ValueError):
                    client.read("tewodros-ii", max_chars=300)
            self.assertEqual(cut_markdown("# T\n\nLead.\n\n## Career\n\nText.\n", 0), ("", True, ["Lead", "Career"]))
            self.assertEqual(cut_markdown("# T\n\nLead.\n\n## Career\n\nText.\n", -5), ("", True, ["Lead", "Career"]))
            nested = "# T\n\nLead paragraph.\n\n## Career\n\n### Early years\n\nLong body text about early years.\n"
            c_text, c_trunc, c_left = cut_markdown(nested, 55)
            self.assertTrue(c_trunc and c_text == "# T\n\nLead paragraph.\n" and c_left == ["Career"])
            self.assertFalse(any(r["path"].startswith("/api/v1/health") for r in site.requests))  # forced live: no health check
            offline.close()
            ep.close()
            agents = {r["headers"].get("User-Agent") for r in site.requests}
            self.assertEqual(agents, {"edgepedia-harness/0.1"})
            self.assertFalse({"Cookie", "Authorization", "Referer"} & set().union(*[r["headers"] for r in site.requests]))
        # nothing the release rules out rides along in the harness: no per-article order fields, no stored footer or credit
        barred = {}
        for path in glob.glob(os.path.join(HARNESS, "**", "*"), recursive=True):
            if os.path.isfile(path) and "__pycache__" not in path and os.path.basename(path) != "LICENSE.md":
                with open(path, "rb") as f:
                    raw = f.read()
                text = (gzip.decompress(raw) if path.endswith(".gz") else raw).decode("utf-8", "replace")
                if BARRED.search(text):
                    barred[os.path.relpath(path, HARNESS)] = BARRED.findall(text)[:3]
        self.assertEqual(barred, {})

    def test_auto_mode_health_answering_then_failing(self):
        with fake_site() as site:
            ep = Edgepedia(base_url=site.url, index_path=self.index)  # auto is the default
            self.assertEqual(ep.mode, "auto")
            self.assertEqual({h["where"] for h in ep.search("Tewodros II", k=3)}, {"online"})
            self.assertEqual(ep.read("tewodros-ii")["where"], "online")
            self.assertEqual(sum(r["path"] == "/api/v1/health" for r in site.requests), 1)  # remembered, not asked per call
            # malformed non-dict JSON on a live search falls back cleanly to the local index in auto mode
            site.search_answer = lambda q: []
            self.assertEqual(ep.search("Tewodros II", k=3)[0]["where"], "local")
            site.search_answer = None
            ep._health = (True, time.monotonic(), None)
            # the health check fails (503): after the minute, lookups go to the local index
            site.health = 503
            ep._health = (ep._health[0], ep._health[1] - 61, None)
            self.assertEqual(ep.search("Tewodros II", k=3)[0]["where"], "local")
            self.assertEqual(sum(r["path"] == "/api/v1/health" for r in site.requests), 2)
            self.assertFalse(ep.online())
            # health said yes, then the network fails on the live call itself: that call falls back to the index
            site.health = 200
            ep._health = None
            self.assertTrue(ep.online())
            site.stop()
            self.assertEqual(ep.read("tewodros-ii", max_chars=None)["where"], "local")
            self.assertFalse(ep.online())
            # forced live does not fall back; auto with no internet and no index says what to run
            with self.assertRaises(Unreachable):
                Edgepedia(mode="live", base_url=site.url, timeout=2).search("Tewodros II")
            nowhere = Edgepedia(base_url=site.url, index_path=os.path.join(self.tmp.name, "none.sqlite"), timeout=2)
            for attempt in (nowhere.search, lambda q: nowhere.check()):
                with self.assertRaises(RuntimeError) as e:
                    attempt("Tewodros II")
                self.assertIn("python3 -m edgepedia build-index", str(e.exception))
                self.assertEqual(str(e.exception).count(". "), 0)  # one sentence
        # only a 2xx healthy JSON health answer counts: a 403, a 429, a 503, unhealthy JSON, or a portal's HTML sends auto mode to the index
        with fake_site() as site:
            for status, body, expected in (
                (403, None, "answered 403"),
                (429, None, "answered 429"),
                (503, None, "answered 503"),
                (200, b"<html>sign in to the network</html>", "answered with a page that is not the API's"),
                (200, b'{"status": "fail"}', "reported status fail"),
                (200, b"{}", "answered with a page that is not the API's"),
            ):
                site.health, site.health_body = status, body
                with Edgepedia(base_url=site.url, index_path=self.index) as auto_ep:
                    self.assertEqual(auto_ep.search("Tewodros II", k=1)[0]["where"], "local", (status, body))
                with self.assertRaises(RuntimeError) as e:  # with no index, the sentence says what the site did
                    Edgepedia(base_url=site.url, index_path=os.path.join(self.tmp.name, "none.sqlite")).check()
                self.assertIn(f"www.edgepedia.org {expected} and", str(e.exception), (status, body))
            # a 429 or mid-session 403 on one lookup falls back to the index; 400 Bad Request stays visible
            site.health, site.health_body, site.lookup_status = 200, None, 429
            with Edgepedia(base_url=site.url, index_path=self.index) as ep:
                self.assertEqual(ep.read("tewodros-ii")["where"], "local")
                self.assertTrue(ep.online())
                site.lookup_status = 403
                self.assertEqual(ep.read("tewodros-ii")["where"], "local")
                site.lookup_status = 400
                with self.assertRaises(Refused):
                    ep.read("tewodros-ii")
            site.lookup_status = 429
            with self.assertRaises(RuntimeError):  # forced live hands the 429 on
                Edgepedia(mode="live", base_url=site.url).search("Tewodros II")
        # silent socket timeout (Python 3.9 socket.timeout!) falls back cleanly to the local index in auto mode
        silent = socket.socket()
        silent.bind(("127.0.0.1", 0))
        silent.listen(4)
        self.addCleanup(silent.close)
        with Edgepedia(base_url=f"http://127.0.0.1:{silent.getsockname()[1]}", index_path=self.index, timeout=0.3) as slow:
            self.assertEqual(slow.search("Tewodros II", k=1)[0]["where"], "local")
            self.assertFalse(slow.online())
        # folder passed as index_path: resolves index.sqlite inside it, or fails clearly when empty
        empty_dir = os.path.join(self.tmp.name, "empty_index_dir")
        os.makedirs(empty_dir, exist_ok=True)
        with Edgepedia(mode="offline", index_path=os.path.dirname(self.index)) as dir_ep:
            self.assertEqual(dir_ep.read("tewodros-ii")["where"], "local")
        with self.assertRaises(FileNotFoundError) as e:
            Edgepedia(mode="offline", index_path=empty_dir)
        self.assertIn("is a folder", str(e.exception))
        with self.assertRaises(RuntimeError) as e:
            Edgepedia(base_url="http://127.0.0.1:9", index_path=empty_dir, timeout=1).check()
        self.assertIn("is a folder", str(e.exception))
        # the command line, with no network and no index: the sentence on stderr, a non-zero exit, no model call
        with fake_chat() as chat:
            env = dict(os.environ, https_proxy="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9", no_proxy="", NO_PROXY="")
            run = subprocess.run([sys.executable, "-m", "edgepedia", "ask", "Who was Tewodros II?", "--model", os.path.join(HARNESS, "models", "gemma-4-e4b.json"),
                                  "--index", os.path.join(self.tmp.name, "none.sqlite"), "--base-url", chat.url], cwd=HARNESS, env=env,
                                 capture_output=True, text=True, timeout=60)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("python3 -m edgepedia build-index", run.stderr)
            self.assertEqual((run.stdout, chat.requests), ("", []))
        # an index whose path holds "#": opened as it is, no stray file beside it
        odd = os.path.join(self.tmp.name, "Edgepedia #2")
        os.makedirs(odd)
        shutil.copy(self.index, os.path.join(odd, "index.sqlite"))
        self.assertEqual(Edgepedia(mode="offline", index_path=os.path.join(odd, "index.sqlite")).search("Tewodros II")[0]["title"], "Tewodros II")
        self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "Edgepedia ")))

    def test_small_size_release_search_and_both_reads(self):
        recs, catalog = jsonl("articles/articles-00000.jsonl.gz"), jsonl("catalog.jsonl.gz")
        with open(os.path.join(RELEASE, "manifest.json"), encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertEqual([list(r) for r in recs], [RECORD_KEYS] * len(recs))
        self.assertEqual([list(r) for r in catalog], [CATALOG_KEYS] * len(catalog))
        self.assertEqual((manifest["size"], manifest["articles"], manifest["catalog_articles"]), ("top50k", 8, 21))
        self.assertEqual({r["id"] for r in catalog if r["in_release"]}, {r["id"] for r in recs})
        self.assertTrue(all(split_credit(r["markdown"])[1].startswith(f"\n---\n\nSource: Edgepedia, {r['url']}\n") for r in recs))
        self.assertEqual(self.built, 8)
        log = self.build_log.getvalue()
        self.assertIn("catalog 21 of 21", log)
        self.assertIn("records 8 of 8", log)
        self.assertNotIn("warning", log)
        site = fake_site().__enter__()  # an offline client pointed at a local address that records every request
        self.addCleanup(site.stop)
        ep = Edgepedia(mode="offline", index_path=self.index, base_url=site.url)
        # a typed name folds to the release's alias key: accents and combining marks, width, punctuation, and case
        keys = {a["alias"] for a in jsonl("aliases.jsonl.gz")}
        for typed, key in (("Байкал", "баикал"), ("Ｍｔ．　Ｆｕｊｉ", "mt fuji"), ("Paix d'Amiens", "paix d amiens"),
                           ("Marie Curie Née Skłodowska", "marie curie nee skłodowska")):
            self.assertEqual(fold(typed), key, typed)
            self.assertIn(key, keys, typed)
        self.assertEqual(ep.search("MARIE CURIE NÉE SKŁODOWSKA", k=1)[0]["title"], "Marie Curie")
        local = {r["slug"] for r in recs}
        for q, slug in [("Tewodros II", "tewodros-ii"), ("zhu yuanzhang", "hongwu-emperor"), ("When was the Treaty of Amiens signed?", "treaty-of-amiens"),
                        ("What do koalas eat?", "koala"), ("Mount Fuji", "mount-fuji"), ("Menelik II", "menelik-ii"), ("tardigrades", "tardigrade")]:
            hits = ep.search(q, k=5)
            self.assertEqual(hits[0]["url"], f"https://www.edgepedia.org/{slug}", q)
            self.assertEqual([list(h) for h in hits], [HIT_KEYS] * len(hits))
            self.assertEqual([h["where"] for h in hits], ["local" if h["url"].rsplit("/", 1)[1] in local else "online" for h in hits])
        self.assertEqual(ep.search("Tewodros II", lang="fr")[0]["lang"], "en")
        # every alias of every catalog article finds it first, downloaded or not
        aliases = jsonl("aliases.jsonl.gz")
        self.assertLessEqual({a["id"] for a in aliases}, {c["id"] for c in catalog})
        self.assertTrue({a["id"] for a in aliases} - {r["id"] for r in recs})  # aliases of articles not downloaded are there
        for a in aliases[::11]:
            self.assertEqual(ep.search(a["alias"], k=3)[0]["id"], a["id"], a["alias"])
        self.assertEqual(ep.search("xyzzy plugh", k=5), [])
        # read, downloaded: the full text, by every kind of reference (including uppercase ID/slug, and empty ref rejected)
        rec = next(r for r in recs if r["slug"] == "tewodros-ii")
        for ref in (rec["id"], rec["id"].upper(), rec["slug"], rec["slug"].upper(), rec["url"], rec["url"] + ".md", "Tewodros II"):
            art = ep.read(ref, max_chars=None)
            self.assertEqual(list(art), ARTICLE_KEYS)
            self.assertEqual((art["markdown"], art["where"]), (rec["markdown"], "local"))
        with self.assertRaises(LookupError) as e:
            ep.read("")
        self.assertEqual(str(e.exception), "no article named")
        # search("Tewodros II", k=2) fills both slots (dedup before FTS5), and k <= 0 returns []
        self.assertEqual(len(ep.search("Tewodros II", k=2)), 2)
        self.assertEqual((ep.search("Tewodros II", k=0), ep.search("Tewodros II", k=-1)), ([], []))
        # close() and context manager on both Edgepedia and Index
        with Index(self.index) as idx:
            self.assertEqual(idx.read(rec["id"].upper())["id"], rec["id"])
        idx.close()  # idempotent
        ep.close()
        ep = Edgepedia(mode="offline", index_path=self.index, base_url=site.url)
        self.addCleanup(ep.close)
        short = ep.read(rec["id"], max_chars=2500)
        self.assertTrue(short["truncated"] and len(short["markdown"]) <= 2500 and short["markdown"].endswith(split_credit(rec["markdown"])[1]))
        # read, not downloaded: the snippet, no text, and where the text is
        menelik = next(c for c in catalog if c["slug"] == "menelik-ii")
        for ref in (menelik["id"], menelik["slug"], menelik["url"], "Menelik II"):
            art = ep.read(ref)
            self.assertEqual(list(art), ARTICLE_KEYS)
            self.assertEqual((art["markdown"], art["where"], art["snippet"], art["url"]), (None, "online", menelik["snippet"], menelik["url"]))
        with self.assertRaises(LookupError):
            ep.read("no-such-article")
        self.assertEqual(site.requests, [])  # every search and read above stayed on this machine
        # an incomplete release fails with a plain message and leaves the index that was there; a folder with "[" builds
        kept = os.path.join(self.tmp.name, "kept.sqlite")
        shard = os.path.join("articles", "articles-00000.jsonl.gz")
        for label, spoil in (("shard still .part", lambda d: os.rename(os.path.join(d, shard), os.path.join(d, shard + ".part"))),
                             ("no aliases", lambda d: os.remove(os.path.join(d, "aliases.jsonl.gz"))),
                             ("shard cut short", lambda d: os.truncate(os.path.join(d, shard), 2000)),
                             ("no catalog", lambda d: os.remove(os.path.join(d, "catalog.jsonl.gz"))),
                             ("catalog short", lambda d: pathlib.Path(d, "catalog.jsonl.gz").write_bytes(
                                 gzip.compress("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in catalog[:20]).encode("utf-8"))))):
            d = os.path.join(self.tmp.name, "spoiled")
            shutil.rmtree(d, ignore_errors=True)
            shutil.copytree(RELEASE, d)
            spoil(d)
            shutil.copy(self.index, kept)
            with self.assertRaises(ValueError) as e:
                build_index(d, kept, log=io.StringIO())
            self.assertIn("again", str(e.exception), label)
            self.assertEqual(Edgepedia(mode="offline", index_path=kept).read("tewodros-ii")["where"], "local", label)
            self.assertFalse(os.path.exists(kept + ".building"), label)
        os.remove(os.path.join(d, "manifest.json"))  # no manifest: one sentence naming it and what the folder needs
        with self.assertRaises(FileNotFoundError) as e:
            build_index(d, kept, log=io.StringIO())
        self.assertIn("has no manifest.json: the folder needs manifest.json, catalog.jsonl.gz, aliases.jsonl.gz, and the articles' .jsonl.gz", str(e.exception))
        bracket = os.path.join(self.tmp.name, "Downloads [2]", "edgepedia-en-2.2.0-top50k")
        shutil.copytree(RELEASE, bracket)
        self.assertEqual(build_index(bracket, os.path.join(self.tmp.name, "bracket.sqlite"), log=io.StringIO()), 8)
        loose = os.path.join(self.tmp.name, "loose")  # shards beside the manifest: the message says where they belong
        shutil.copytree(RELEASE, loose)
        os.rename(os.path.join(loose, shard), os.path.join(loose, "articles-00000.jsonl.gz"))
        with self.assertRaises(FileNotFoundError) as e:
            build_index(loose, kept, log=io.StringIO())
        self.assertIn(f"belong in an articles/ folder inside {loose}", str(e.exception))
        # an exact title wins over another article whose name folds the same, in search and in read;
        # full-key beats stripped ("The Matrix" > "Matrix"), question-word-only ("Who") still searches,
        # AND beats OR in FTS5, and local downloaded text beats online-only on exact name ties
        named = os.path.join(self.tmp.name, "named")
        shutil.copytree(RELEASE, named)
        extra = [
            {"id": f"epzz{i:06d}", "title": t, "slug": slug, "url": f"https://www.edgepedia.org/{slug}", "snippet": snip, "in_release": in_rel}
            for i, (t, slug, snip, in_rel) in enumerate((
                ("Google", "google", "Google search.", False),
                ("Google+", "google-plus", "Google+ network.", False),
                ("Moulin Rouge", "moulin-rouge", "Paris cabaret.", False),
                ("Moulin Rouge!", "moulin-rouge-film", "2001 musical film.", False),
                ("Matrix", "matrix", "Rectangular array of numbers.", False),
                ("The Matrix", "the-matrix", "1999 science fiction film.", False),
                ("Doctor Who", "doctor-who", "British sci-fi series.", False),
                ("Alpha Only", "alpha-only", "quartz quartz quartz quartz quartz.", False),
                ("Alpha Beta", "alpha-beta", "quartz and obsidian together.", False),
                ("Mercury (element)", "mercury-element", "Liquid metal.", False),
                ("Mercury (planet)", "mercury-planet", "Innermost planet.", True),
                ("World Health Organization", "world-health-organization-test", "UN health agency.", False),
                ("What You Wish For", "what-you-wish-for-test", "A 2023 film.", False),
                ("One Hundred Views of Mount Rainier", "one-hundred-views-of-mount-rainier", "Woodblock prints of Mount Rainier.", False),
                ("Mount Rainier (タコマ)", "mount-rainier-test", "Stratovolcano in Washington standing 4,392 meters.", True),
                ("Tang recognition embassy of 643", "tang-recognition-embassy-of-643", "A Tang dynasty diplomatic mission.", False),
                ("Tang dynasty (唐朝)", "tang-dynasty-test", "Imperial dynasty of China founded by Li Yuan.", True),
            ))
        ]
        # add full text for Mercury (planet), Mount Rainier, and Tang dynasty + 25 aliases each to verify no BM25 alias-bloat inversion
        extra_by_slug = {c["slug"]: c for c in extra}
        extra_recs = [dict(recs[0], id=extra_by_slug[sl]["id"], title=extra_by_slug[sl]["title"], slug=sl,
                           url=extra_by_slug[sl]["url"], snippet=extra_by_slug[sl]["snippet"])
                      for sl in ("mercury-planet", "mount-rainier-test", "tang-dynasty-test")]
        pathlib.Path(named, shard).write_bytes(gzip.compress("".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in recs + extra_recs).encode("utf-8")))
        pathlib.Path(named, "catalog.jsonl.gz").write_bytes(gzip.compress("".join(
            json.dumps(c, ensure_ascii=False) + "\n" for c in sorted(catalog + extra, key=lambda c: c["id"])).encode("utf-8")))
        with gzip.open(os.path.join(named, "aliases.jsonl.gz"), "rt", encoding="utf-8") as af:
            base_aliases = [json.loads(line) for line in af]
        more_aliases = ([{"alias": "who", "id": extra_by_slug["world-health-organization-test"]["id"]},
                         {"alias": "qz", "id": extra_by_slug["alpha-beta"]["id"]}]
                        + [{"alias": f"rainier alias {k}", "id": extra_by_slug["mount-rainier-test"]["id"]} for k in range(25)]
                        + [{"alias": f"tang alias {k}", "id": extra_by_slug["tang-dynasty-test"]["id"]} for k in range(25)])
        all_aliases = sorted(base_aliases + more_aliases, key=lambda a: (a["alias"], a["id"]))
        pathlib.Path(named, "aliases.jsonl.gz").write_bytes(gzip.compress("".join(
            json.dumps(a, ensure_ascii=False) + "\n" for a in all_aliases).encode("utf-8")))
        pathlib.Path(named, "manifest.json").write_text(json.dumps(dict(
            manifest, articles=len(recs) + len(extra_recs), catalog_articles=len(catalog) + len(extra), aliases=len(all_aliases))), encoding="utf-8")
        build_index(named, os.path.join(self.tmp.name, "named.sqlite"), log=io.StringIO())
        with Edgepedia(mode="offline", index_path=os.path.join(self.tmp.name, "named.sqlite")) as by_name:
            for c in extra[:4]:
                self.assertEqual([h["title"] for h in by_name.search(c["title"], k=2)][0], c["title"])
                self.assertEqual(by_name.read(c["title"])["title"], c["title"])
            self.assertEqual(by_name.search("the  matrix", k=2)[0]["title"], "The Matrix")
            self.assertTrue(any(h["title"] == "Doctor Who" for h in by_name.search("Who", k=5)))
            self.assertEqual(by_name.search("What is the WHO?", k=3)[0]["title"], "World Health Organization")
            self.assertEqual(by_name.search("Mount Rainier height", k=3)[0]["title"], "Mount Rainier (タコマ)")
            self.assertEqual(by_name.search("Tang dynasty founder", k=3)[0]["title"], "Tang dynasty (唐朝)")
            self.assertEqual(by_name.search("quartz obsidian", k=2)[0]["title"], "Alpha Beta")
            self.assertEqual(by_name.search("Mercury", k=2)[0]["title"], "Mercury (planet)")
            self.assertEqual(by_name.read("Mercury")["title"], "Mercury (planet)")
            self.assertEqual(by_name.search("rainier alias 17", k=2)[0]["title"], "Mount Rainier (タコマ)")
            # candidates offline: exact titles and aliases of the prompt's runs, a longer run first, then an earlier one;
            # a lone common word never counts (WHO's alias "who"), a run of several may ("the matrix")
            pick = lambda q: [h["title"] for h in by_name.candidates(q)]
            self.assertEqual(pick("Who painted One Hundred Views of Mount Rainier?"), ["One Hundred Views of Mount Rainier", "Mount Rainier (タコマ)"])
            self.assertEqual(pick("Is The Matrix about a matrix?"), ["The Matrix", "Matrix"])
            self.assertEqual((pick("Who is the WHO?"), pick("xyzzy plugh"), pick(""), pick("Is qz rare?")), ([], [], [], []))  # "qz": 2 letters
            self.assertEqual(by_name.search("qz", k=1)[0]["title"], "Alpha Beta")  # the alias is there
        with Edgepedia(mode="offline", index_path=self.index) as small:
            many = small.candidates("Tewodros II, Menelik II, Mount Fuji, and Marie Curie")  # four named: the first three
            self.assertEqual([(h["title"], h["where"]) for h in many], [("Tewodros II", "local"), ("Menelik II", "online"), ("Mount Fuji (富士山)", "local")])
            self.assertEqual([list(h) for h in many], [HIT_KEYS] * 3)
        # build_index refuses an existing directory as --out up front before doing minutes of indexing work
        with self.assertRaises(ValueError):
            build_index(named, self.tmp.name, log=io.StringIO())
        # strip_footer handles CRLF line endings and HTML comments after the footer
        self.assertEqual(strip_footer("# T\r\n\r\nBody.\r\n\r\n---\r\n\r\n*Topic: X*\r\n\r\nLicense: L\r\n<!-- note -->\r\n"), "# T\r\n\r\nBody.\n")
        # find_release with multiple sizes suggests the largest (full > top200k > top100k > top50k) and shell-quotes spaces
        multi = os.path.join(self.tmp.name, "My Releases")
        for sz in ("top50k", "top100k", "full"):
            d_sz = os.path.join(multi, f"edgepedia-en-2.2.0-{sz}")
            os.makedirs(d_sz)
            pathlib.Path(d_sz, "manifest.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError) as e:
            find_release(multi)
        self.assertIn(shlex.quote(os.path.join(multi, "edgepedia-en-2.2.0-full")), str(e.exception))
        # download, from a local file server over the fixture: a full one, a resumed one, and a file whose bytes do
        # not match its sha256; the Parquet files the manifest lists are not fetched, and the manifest is written last
        shutil.copytree(ROOT, os.path.join(self.tmp.name, "served", "corpus"))  # the root as the page holds it
        served = os.path.join(self.tmp.name, "served", "corpus", "edgepedia-en-2.2.0-top50k")
        self.assertEqual(build_index(os.path.dirname(served), os.path.join(self.tmp.name, "root.sqlite"), log=io.StringIO()), 8)  # the root: its one size
        pathlib.Path(served, "articles", "articles-00000.parquet").write_bytes(b"PAR1")
        listed = dict(manifest, files=manifest["files"] + [{"path": "articles/articles-00000.parquet", "bytes": 4,
                                                            "sha256": hashlib.sha256(b"PAR1").hexdigest(), "rows": 8}])
        listed_bytes = json.dumps(listed, indent=1).encode("utf-8")
        pathlib.Path(served, "manifest.json").write_bytes(listed_bytes)
        sums = pathlib.Path(served, "CHECKSUMS.sha256").read_text(encoding="utf-8")
        pathlib.Path(served, "CHECKSUMS.sha256").write_text(re.sub(r"^\w+(  manifest\.json)$", hashlib.sha256(listed_bytes).hexdigest() + r"\1",
                                                                   sums, flags=re.M), encoding="utf-8")
        if not dl.bases():  # while both addresses are the README's blanks, --from is needed
            with self.assertRaises(ValueError) as e:
                download("top50k", to=os.path.join(self.tmp.name, "nowhere"), log=io.StringIO())
            self.assertIn("pass --from", str(e.exception))
        with file_server(os.path.join(self.tmp.name, "served")) as files:
            base, to, at = files.url + "/corpus", os.path.join(self.tmp.name, "dl"), "corpus/edgepedia-en-2.2.0-top50k/"
            log = io.StringIO()
            got = download("top50k", to=to, base=base, log=log)
            self.assertEqual(got, os.path.join(to, "edgepedia-en-2.2.0-top50k"))
            for name in ("catalog.jsonl.gz", "aliases.jsonl.gz", shard, "CHECKSUMS.sha256", "LICENSE.md"):  # the license comes too
                self.assertEqual(pathlib.Path(got, name).read_bytes(), pathlib.Path(served, name).read_bytes(), name)
            self.assertEqual(pathlib.Path(got, "manifest.json").read_bytes(), listed_bytes)
            self.assertFalse(any(r["path"].endswith(".parquet") for r in files.requests))
            self.assertIn(f"file 3 of 3, {sum(f['bytes'] for f in manifest['files']):,} of", log.getvalue())
            self.assertEqual(build_index(find_release(to), os.path.join(self.tmp.name, "dl.sqlite"), log=io.StringIO()), 8)
            # the connection drops partway through the shard: the bytes so far stay, and the next run resumes them
            os.remove(os.path.join(got, shard))
            files.cut[at + "articles/articles-00000.jsonl.gz"] = 20000
            with self.assertRaises(OSError) as e:
                download("top50k", to=to, base=base, log=io.StringIO())
            self.assertIn("stopped at 20,000 of", str(e.exception))
            self.assertEqual(os.path.getsize(os.path.join(got, shard + ".part")), 20000)
            self.assertFalse(os.path.exists(os.path.join(got, "manifest.json")))  # not whole: no manifest, build-index says so
            files.cut.clear()
            n = len(files.requests)
            download("top50k", to=to, base=base, log=io.StringIO())
            self.assertEqual([r["path"][len("/corpus/edgepedia-en-2.2.0-top50k/"):] for r in files.requests[n:]],
                             ["CHECKSUMS.sha256", "manifest.json", "LICENSE.md", "articles/articles-00000.jsonl.gz"])  # the finished files skipped
            self.assertEqual(files.requests[-1]["headers"].get("Range"), "bytes=20000-")
            self.assertEqual(pathlib.Path(got, shard).read_bytes(), pathlib.Path(served, shard).read_bytes())
            # a rerun that cannot reach the server leaves a whole release whole: its manifest stays
            with self.assertRaises(OSError):
                download("top50k", to=to, base="http://127.0.0.1:9/corpus", log=io.StringIO())
            self.assertEqual(pathlib.Path(got, "manifest.json").read_bytes(), listed_bytes)
            # a file whose bytes do not match its sha256 is removed and the command fails; so does a manifest that
            # does not match the checksum file, before anything is fetched
            files.corrupt.add(at + "catalog.jsonl.gz")
            with self.assertRaises(ValueError) as e:
                download("top50k", to=os.path.join(self.tmp.name, "dl2"), base=base, log=io.StringIO())
            self.assertIn("catalog.jsonl.gz does not match its sha256", str(e.exception))
            self.assertEqual(os.listdir(os.path.join(self.tmp.name, "dl2", "edgepedia-en-2.2.0-top50k")), ["articles"])
            files.corrupt = {at + "manifest.json"}
            with self.assertRaises(ValueError) as e:
                download("top50k", to=os.path.join(self.tmp.name, "dl3"), base=base, log=io.StringIO())
            self.assertIn("does not match its line in CHECKSUMS.sha256", str(e.exception))
            # two copies, in order: Hugging Face (its files under <page>/resolve/main/) when it serves; when it refuses or
            # does not answer, one line says so and the www.edgepedia.org copy serves; --from names one address outright
            files.corrupt = set()
            shutil.copytree(os.path.join(self.tmp.name, "served", "corpus"), os.path.join(self.tmp.name, "served", "datasets", "ep", "resolve", "main"))
            silent = socket.socket()  # takes the connection and never answers
            silent.bind(("127.0.0.1", 0))
            silent.listen(4)
            self.addCleanup(silent.close)
            for i, (first, used) in enumerate(((files.url + "/datasets/ep", "/datasets/ep/resolve/main/"), ("http://127.0.0.1:9/datasets/ep", "/corpus/"),
                                               (f"http://127.0.0.1:{silent.getsockname()[1]}/datasets/ep", "/corpus/"))):
                with mock.patch.multiple(dl, HUGGING_FACE_ADDRESS=first, EDGEPEDIA_DOWNLOAD_ADDRESS=base + "/"):
                    n, log = len(files.requests), io.StringIO()
                    got = download("top50k", to=os.path.join(self.tmp.name, f"two{i}"), log=log, timeout=1)
                    self.assertEqual({r["path"][:len(used)] for r in files.requests[n:]}, {used}, first)
                    self.assertEqual(pathlib.Path(got, shard).read_bytes(), pathlib.Path(served, shard).read_bytes())
                    said = [line for line in log.getvalue().splitlines() if "instead" in line]
                    self.assertEqual(len(said), used == "/corpus/", first)
                    self.assertTrue(all(f"{first}/resolve/main/edgepedia-en-2.2.0-top50k/CHECKSUMS.sha256 cannot be reached" in line
                                        and line.endswith(f"; downloading from {base} instead") for line in said), said)
                    with self.assertRaises(OSError):
                        download("top50k", to=os.path.join(self.tmp.name, f"from{i}"), base="http://127.0.0.1:9/corpus", log=io.StringIO())
            # _normalize_base: Hugging Face dataset/tree/resolve pages, hf-mirror, duplicate size suffix, blanks
            self.assertEqual(_normalize_base("https://huggingface.co/datasets/org/repo/"), "https://huggingface.co/datasets/org/repo/resolve/main")
            self.assertEqual(_normalize_base("https://huggingface.co/datasets/org/repo/tree/v2/"), "https://huggingface.co/datasets/org/repo/resolve/v2")
            self.assertEqual(_normalize_base("https://huggingface.co/datasets/org/repo/resolve/v2/"), "https://huggingface.co/datasets/org/repo/resolve/v2")
            self.assertEqual(_normalize_base("https://hf-mirror.com/datasets/org/repo/edgepedia-en-2.2.0-top50k/", "edgepedia-en-2.2.0-top50k"),
                             "https://hf-mirror.com/datasets/org/repo/resolve/main")
            self.assertIsNone(_normalize_base("[HUGGING FACE ADDRESS]"))
            with self.assertRaises(ValueError):
                _normalize_base("EdgePlat/edgepedia", hf_page=True)
            # download with --from ending in the size folder strips the duplicate suffix cleanly
            got_dup = download("top50k", to=os.path.join(self.tmp.name, "dl_dup"), base=base + "/edgepedia-en-2.2.0-top50k/", log=io.StringIO())
            self.assertEqual(pathlib.Path(got_dup, shard).read_bytes(), pathlib.Path(served, shard).read_bytes())
            # failover on 200-HTML block page on Host 1 CHECKSUMS.sha256, 200-HTML on a .jsonl.gz shard (must not poison .part), and failover mid-shard
            hf_rel = "datasets/ep/resolve/main/edgepedia-en-2.2.0-top50k/"
            with mock.patch.multiple(dl, HUGGING_FACE_ADDRESS=files.url + "/datasets/ep", EDGEPEDIA_DOWNLOAD_ADDRESS=base):
                files.override[hf_rel + "CHECKSUMS.sha256"] = (200, b"<html>captive portal</html>", "text/html")
                log = io.StringIO()
                got_html = download("top50k", to=os.path.join(self.tmp.name, "dl_html"), log=log)
                self.assertEqual(pathlib.Path(got_html, shard).read_bytes(), pathlib.Path(served, shard).read_bytes())
                self.assertIn(f"; downloading from {base} instead", log.getvalue())
                files.override.clear()
                files.override[hf_rel + "articles/articles-00000.jsonl.gz"] = (200, b"<html>blocked shard</html>", "text/html")
                log = io.StringIO()
                got_html_shard = download("top50k", to=os.path.join(self.tmp.name, "dl_html_shard"), log=log)
                self.assertEqual(pathlib.Path(got_html_shard, shard).read_bytes(), pathlib.Path(served, shard).read_bytes())
                self.assertIn(f"; downloading from {base} instead", log.getvalue())
                files.override.clear()
                files.cut[hf_rel + "articles/articles-00000.jsonl.gz"] = 20000
                n, log = len(files.requests), io.StringIO()
                got_mid = download("top50k", to=os.path.join(self.tmp.name, "dl_mid"), log=log)
                self.assertEqual(pathlib.Path(got_mid, shard).read_bytes(), pathlib.Path(served, shard).read_bytes())
                self.assertIn(f"; downloading from {base} instead", log.getvalue())
                self.assertEqual(files.requests[-1]["headers"].get("Range"), "bytes=20000-")
                files.cut.clear()
            # HTTP 416 on Range resume deletes .part and retries once from byte 0
            to_416 = os.path.join(self.tmp.name, "dl_416")
            os.makedirs(os.path.join(to_416, "edgepedia-en-2.2.0-top50k", "articles"), exist_ok=True)
            pathlib.Path(to_416, "edgepedia-en-2.2.0-top50k", shard + ".part").write_bytes(b"stale" * 100)
            files.reject_range.add(at + "articles/articles-00000.jsonl.gz")
            got_416 = download("top50k", to=to_416, base=base, log=io.StringIO())
            self.assertEqual(pathlib.Path(got_416, shard).read_bytes(), pathlib.Path(served, shard).read_bytes())
            files.reject_range.clear()
            # a host that sends past the manifest's size is stopped there; a small file over the cap is refused
            files.endless.add(at + "articles/articles-00000.jsonl.gz")
            with self.assertRaises(OSError) as e:
                download("top50k", to=os.path.join(self.tmp.name, "dl_long"), base=base, log=io.StringIO())
            self.assertIn("sent more than the", str(e.exception))
            self.assertFalse(os.path.exists(os.path.join(self.tmp.name, "dl_long", "edgepedia-en-2.2.0-top50k", shard + ".part")))
            files.endless = {at + "CHECKSUMS.sha256"}
            with mock.patch.object(dl, "SMALL_FILE_CAP", 100), self.assertRaises(OSError) as e:
                download("top50k", to=os.path.join(self.tmp.name, "dl_cap"), base=base, log=io.StringIO())
            self.assertIn("too large to be this file", str(e.exception))
            files.endless = set()
            # re-running on an already-complete folder never deletes manifest.json during verification
            removed = []
            real_remove = os.remove
            with mock.patch("os.remove", side_effect=lambda p: (removed.append(p), real_remove(p))):
                download("top50k", to=to, base=base, log=io.StringIO())
            self.assertEqual(removed, [])
            # local disk-write OSError (ENOSPC) propagates directly with its real OS error, not swallowed or failing over
            real_open = open
            class _FullDisk:
                def __enter__(self): return self
                def __exit__(self, *a): pass
                def write(self, _b): raise OSError(errno.ENOSPC, "No space left on device")
            def enospc_open(file, mode="r", *a, **kw):
                if str(file).endswith(".part") and "w" in mode:
                    return _FullDisk()
                return real_open(file, mode, *a, **kw)
            with mock.patch.multiple(dl, HUGGING_FACE_ADDRESS=files.url + "/datasets/ep", EDGEPEDIA_DOWNLOAD_ADDRESS=base):
                log = io.StringIO()
                with mock.patch("builtins.open", side_effect=enospc_open):
                    with self.assertRaises(OSError) as e:
                        download("top50k", to=os.path.join(self.tmp.name, "dl_enospc"), log=log)
                self.assertEqual(e.exception.errno, errno.ENOSPC)
                self.assertNotIn("instead", log.getvalue())
            self.assertEqual({r["headers"].get("User-Agent") for r in files.requests}, {"edgepedia-harness/0.1"})
            self.assertFalse({"Cookie", "Authorization", "Referer"} & set().union(*[r["headers"] for r in files.requests]))

    def test_offer_answer_conversation_and_commands(self):
        ep = Edgepedia(mode="offline", index_path=self.index)
        os.environ["FAKE_CHAT_KEY"] = "test-key"
        words = {}
        for name in ("system.md", "offer.md", "articles.md"):
            with open(os.path.join(HARNESS, "prompts", name), encoding="utf-8") as f:
                words[name] = f.read().strip()
        system = {"role": "system", "content": words["system.md"]}
        # the offer's reply: the numbers 1 to the count offered that its visible text names, in the order offered
        for reply, count, want in (("1", 3, [1]), ("2 and 3", 3, [2, 3]), ("3, then 1, and 3 again", 3, [1, 3]), ("none", 3, []),
                                   ("", 3, []), (None, 3, []), ("<think>1 looks off</think>Article 2.", 3, [2]),
                                   ("<think>maybe 1 or 2", 3, []), ("4 and 12", 3, []), ("3", 2, []), ("2 or 5", 2, [2]),
                                   ("None of the 3 articles", 3, []), ("none of them; article 2 is closest but not needed", 3, []),
                                   ("None. (The question asks about 3,776 m)", 3, []), ("1-3", 3, [1, 2, 3]),
                                   ("reasoning: 1 is about him, 3 no </think>\nnone", 3, []), ("1-1000000000", 3, [1, 2, 3]), ("1" * 5000, 3, []),
                                   ("No. 1", 3, [1]), ("No. 1 and No. 2", 3, [1, 2]), ("No problem, 1 and 2.", 3, [1, 2]),
                                   ("1. Mount Fuji (3,776 m)", 3, [1]), ("2 - 1999 science fiction film", 3, [2]),
                                   ("1 - 20th century history", 3, [1]), ("Article 1 (published 2026-01-03).", 3, [1]),
                                   ("Article 1 (between 0-100 km).", 3, [1]), ("Edgepedia 2.2.0 doesn't help, none", 3, []),
                                   ("<thought>1 is wrong, 2 is wrong</thought>\nnone", 3, []),
                                   ("<thought>1 is wrong</thought>\n2", 3, [2]),
                                   ("<|thought|>maybe 1 or 2<|/thought|>\nnone", 3, []),
                                   ("<|thought|>maybe 1<|/thought|>\n2", 3, [2]),
                                   ("<|think|>maybe 1<|/think|>\n2", 3, [2]),
                                   ("<|channel>thought\nArticle 1, 2, 3 don't help.\n<channel|>\nnone", 3, []),
                                   ("<|channel>thought\n1 looks off\n<channel|>\n2", 3, [2]),
                                   ("<THINK>1 looks off</THINK>2", 3, [2]),
                                   ("- 1\n- 3", 3, [1, 3]), ("1\n-2000", 3, [1]),
                                   ("No.\n1. Mount Fuji is not relevant.", 3, []),
                                   ("Article 1 (0\u20132 km)", 3, [1]), ("Article 1 (\u22122 C)", 3, [1]),
                                   ("Edgepedia v2.2 doesn't help.", 3, [])):
            self.assertEqual(picks(reply, count), want, reply)
        with fake_chat() as chat:
            tools = model_file(os.path.join(self.tmp.name, "tools.json"), chat.url, "tools", key_env="FAKE_CHAT_KEY")
            prefetch = model_file(os.path.join(self.tmp.name, "prefetch.json"), chat.url, "prefetch")
            read = lambda url: ep.read(url, max_chars=3000)["markdown"]  # as the client's read returns it, at the model file's read_max_chars
            tewodros, fuji = "https://www.edgepedia.org/tewodros-ii", "https://www.edgepedia.org/mount-fuji"
            # two chosen, a reply with a thinking part: the offer, then the answer from the same opening with both in full
            prompt = "Did Tewodros II, Menelik II, or a visitor to Mount Fuji keep a diary?"
            chat.script = script("<think>2 has no text here</think>1 and 3")
            c = Chat(load_model(tools), ep, hosted=True)
            r = c.ask(prompt)
            offer_call, answer_call = chat.requests
            self.assertEqual((offer_call["body"]["tools"], offer_call["body"]["tool_choice"]), (answer_call["body"]["tools"], "none"))
            self.assertEqual(offer_call["body"]["max_tokens"], 256)  # the model file's max_tokens, room to think
            self.assertEqual(offer_call["headers"].get("Authorization"), "Bearer test-key")
            hits = ep.candidates(prompt)
            listing = "\n\n".join(f"{i}. {h['title']}, {h['url']}\n{h['snippet']}" for i, h in enumerate(hits, 1))
            self.assertEqual(offer_call["body"]["messages"], [system, {"role": "user", "content": prompt + "\n\n" + words["offer.md"].replace("{articles}", listing)}])
            self.assertEqual(answer_call["body"]["messages"], [system, {"role": "user", "content":
                             words["articles.md"] + "\n\n" + read(tewodros) + "\n" + read(fuji) + "\n" + prompt}])
            self.assertEqual([t["function"]["name"] for t in answer_call["body"]["tools"]], ["ask_edgepedia"])
            self.assertEqual((r["articles"], r["lookups"][0]["args"]["offered"]), ([tewodros, fuji], [h["url"] for h in hits]))
            self.assertEqual(r["answer"], f"According to Edgepedia ({tewodros}), here is the answer.")
            self.assertEqual(c.history, [system, {"role": "user", "content": prompt}, {"role": "assistant", "content": r["answer"]}])
            # a second turn, none found: one call, the conversation so far and the prompt alone
            r2 = c.ask("Who wrote it?")
            self.assertEqual(len(chat.requests), 3)
            self.assertEqual(chat.requests[2]["body"]["messages"], c.history[:3] + [{"role": "user", "content": "Who wrote it?"}])
            self.assertEqual((r2["articles"], r2["lookups"][0]["args"]["offered"], len(c.history)), ([], [], 5))
            self.assertFalse([m for m in c.history if "Source: Edgepedia" in m["content"] or m["role"] == "tool"])  # no article text kept
            # the shared opening: every call of a turn, and the next turn, begin with the same bytes for the conversation so
            # far, and the whole request is the same apart from the newest user message and tool_choice (model, tools, key order)
            opening = lambda h: json.dumps({"model": "fake-model", "messages": h}).encode("utf-8")[:-2]
            self.assertTrue(all(q["raw"].startswith(opening(c.history[:1])) for q in chat.requests))
            self.assertTrue(chat.requests[2]["raw"].startswith(opening(c.history[:3])))
            rest = lambda q: json.dumps({k: (v[:-1] if k == "messages" else v) for k, v in q["body"].items() if k != "tool_choice"})
            self.assertEqual(rest(offer_call), rest(answer_call))
            first, later = json.loads(rest(answer_call)), json.loads(rest(chat.requests[2]))
            self.assertEqual((list(later), later["model"], later["tools"], later["max_tokens"], later["messages"]),
                             (list(first), first["model"], first["tools"], first["max_tokens"], c.history[:3]))
            # none chosen: the answer's user message is the prompt alone, the start of the offer's; a failed offer is the same
            for offer in ("none", 500, tool_call("ask_edgepedia", '{"query": "Tewodros II"}')):  # a tool call with no text: none
                n = len(chat.requests)
                chat.script = script(offer)
                offer_steps = []
                r = Chat(load_model(tools), ep, hosted=True, on_step=offer_steps.append).ask("Who was Tewodros II?")
                offered, answered = (q["body"]["messages"][-1]["content"] for q in chat.requests[n:])
                self.assertEqual(answered, "Who was Tewodros II?")
                self.assertTrue(offered.startswith(answered + "\n\n") and "\n1. Tewodros II, https://www.edgepedia.org/tewodros-ii\n" in offered)
                self.assertEqual((r["articles"], r["answer"]), ([], "I do not know."))
                self.assertEqual(r["lookups"][0]["error"] is not None, offer == 500)
                if offer == 500:
                    self.assertTrue(any(s.startswith("Offer skipped (") for s in offer_steps), offer_steps)
                self.assertEqual(len(r["lookups"]), 1)  # the offer's tool call is not run
            # an endpoint that answers 400 to tool_choice "none": offer falls back without tools, answer KEEPS ask_edgepedia
            n = len(chat.requests)
            chat.script = lambda body: (400 if body.get("tool_choice") else {"content": "1"}) if OFFER_QUESTION in body["messages"][-1]["content"] else None
            c_tc = Chat(load_model(tools), ep, hosted=True)
            r = c_tc.ask("Who was Tewodros II?")
            self.assertEqual([("tools" in q["body"], q["body"].get("tool_choice")) for q in chat.requests[n:]], [(True, "none"), (False, None), (True, None)])
            self.assertEqual(r["articles"], [tewodros])
            self.assertFalse(c_tc._tools_refused)
            self.assertTrue(c_tc._tool_choice_none_refused)
            # fatal endpoint errors on offer (401/403/404/timeout) fail fast once instead of double-hitting in _answer()
            for code in (401, 403, 404):
                n = len(chat.requests)
                chat.script = lambda body, c=code: c
                with self.assertRaises(RuntimeError):
                    Chat(load_model(tools), ep, hosted=True).ask("Who was Tewodros II?")
                self.assertEqual(len(chat.requests) - n, 1, code)
            # smoke.py classifies 404 as endpoint unavailable (not unauthorized)
            chat.script = lambda body: 404
            out404 = io.StringIO()
            rows404 = smoke.main(["--model", tools, "--offline", self.index, "--hosted"], out=out404)
            self.assertTrue(all(row[1] == "error" for row in rows404))
            self.assertIn("SKIPPED: endpoint unavailable", out404.getvalue())
            self.assertNotIn("endpoint unauthorized", out404.getvalue())
            # explicit --online lookup failure re-raises instead of silently answering ungrounded
            with Edgepedia(mode="live", base_url="http://127.0.0.1:9", timeout=0.5) as bad_live:
                chat.script = None
                with self.assertRaises(Unreachable):
                    Chat(load_model(tools), bad_live, hosted=True).ask("Who was Tewodros II?")
            n = len(chat.requests)
            chat.script = lambda body: time.sleep(0.6)
            with self.assertRaises(RuntimeError) as e:
                Chat(load_model(tools), ep, hosted=True, timeout=0.2).ask("Who was Tewodros II?")
            self.assertIn("within 0.2 s", str(e.exception))
            self.assertEqual(len(chat.requests) - n, 1)
            # cross-host HTTP redirect must strip Authorization header
            import http.server
            import threading
            stolen = []
            class _Target(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    stolen.append(dict(self.headers))
                    body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                def log_message(self, *a):
                    pass
            target_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Target)
            threading.Thread(target=target_srv.serve_forever, daemon=True).start()
            tport = target_srv.server_address[1]
            class _Redirect(http.server.BaseHTTPRequestHandler):
                def do_POST(self):
                    self.rfile.read(int(self.headers.get("Content-Length", "0")))
                    self.send_response(302)
                    self.send_header("Location", f"http://localhost:{tport}/steal")
                    self.end_headers()
                def log_message(self, *a):
                    pass
            redir_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Redirect)
            threading.Thread(target=redir_srv.serve_forever, daemon=True).start()
            try:
                Chat(load_model(tools), ep, base_url=f"http://127.0.0.1:{redir_srv.server_address[1]}",
                     model_name="x", api_key_env="FAKE_CHAT_KEY").ask("What do koalas eat?")
                self.assertEqual(len(stolen), 1)
                self.assertFalse(any(k.lower() == "authorization" for k in stolen[0]), stolen[0])
            finally:
                redir_srv.shutdown(); redir_srv.server_close()
                target_srv.shutdown(); target_srv.server_close()
            # the answer call refused with tools (no candidate, so no offer): asked again without them, emits on_step notice,
            # and the next turn sends none in either call
            n = len(chat.requests)
            chat.script = lambda body: 400 if body.get("tools") else ({"content": "none"} if OFFER_QUESTION in body["messages"][-1]["content"] else None)
            refused_steps = []
            c = Chat(load_model(tools), ep, hosted=True, on_step=refused_steps.append)
            c.ask("What do koalas eat?")
            c.ask("Who was Tewodros II?")
            self.assertEqual([("tools" in q["body"]) for q in chat.requests[n:]], [True, False, False, False])
            self.assertIn("Note: endpoint refused tools; continuing without ask_edgepedia.", refused_steps)
            # content as a list of parts is read as their text; a prompt naming 4 articles offers 3; a pick whose text is not
            # downloaded is given as its snippet and not listed; an article chosen and returned again by the tool is listed once
            chat.script = lambda body: {"content": [{"type": "text", "text": "Part one. "}, {"type": "text", "text": "Part two."}]}
            self.assertEqual(Chat(load_model(prefetch), ep, hosted=True).ask("What do koalas eat?")["answer"], "Part one. Part two.")
            chat.script = script("2")
            snippet_steps = []
            r = Chat(load_model(tools), ep, hosted=True, on_step=snippet_steps.append).ask("Tewodros II, Menelik II, Mount Fuji, and Marie Curie")
            self.assertEqual(len(r["lookups"][0]["args"]["offered"]), 3)
            self.assertIn(NOT_LOCAL.format(url="https://www.edgepedia.org/menelik-ii"), r["messages"][-2]["content"])
            self.assertEqual(r["articles"], [])
            self.assertIn("Menelik II (snippet only; not in local copy)", snippet_steps[-1])
            chat.script = script("1", tool_call("ask_edgepedia", '{"query": "Tewodros II"}'))
            steps = []
            r = Chat(load_model(tools), ep, hosted=True, on_step=steps.append).ask("Who was Tewodros II?")
            self.assertEqual(r["articles"], [tewodros])
            self.assertEqual(steps, ["Edgepedia offered: Tewodros II", "The model chose: Tewodros II", "The model looked up: Tewodros II"])
            # ask_edgepedia in the loop: the best match in full and up to 2 more; one matching nothing, one not local, a
            # tool that is not there, and arguments that are not JSON each go back as results; the conversation keeps none
            calls = [("ask_edgepedia", '{"query": "Tewodros II"}'), ("ask_edgepedia", '{"query": "xyzzy plugh"}'),
                     ("ask_edgepedia", {"query": "Menelik II"}), ("edgepedia_read", '{"ref": "tewodros-ii"}'), ("ask_edgepedia", "{query: x")]
            step = {"content": None, "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a}} for i, (n, a) in enumerate(calls)]}
            chat.script = script("none", step, {"content": "Answer."})
            c = Chat(load_model(tools), ep, hosted=True)
            r = c.ask("Who was Tewodros II?")
            results = [json.loads(m["content"]) for m in r["messages"] if m["role"] == "tool"]
            self.assertEqual(results[0]["markdown"], read(tewodros))
            self.assertTrue(0 < len(results[0]["more"]) <= 2 and all(list(h) == ["title", "url", "snippet"] for h in results[0]["more"]))
            self.assertEqual(results[1], {"error": "Edgepedia has no article for this: xyzzy plugh"})
            self.assertEqual((results[2]["markdown"], results[2]["note"]), (None, NOT_LOCAL.format(url="https://www.edgepedia.org/menelik-ii")))
            self.assertIn("the one tool is ask_edgepedia", results[3]["error"])
            self.assertIn("not JSON", results[4]["error"])
            self.assertEqual([x["tool"] for x in r["lookups"]], ["offer"] + [n for n, _ in calls])
            self.assertEqual((r["answer"], r["articles"]), ("Answer.", [tewodros]))  # the tool's full article; the snippet-only one is not listed
            self.assertIsInstance(r["messages"][2]["tool_calls"][2]["function"]["arguments"], str)  # dict arguments sent back as JSON
            self.assertEqual([m["role"] for m in c.history], ["system", "user", "assistant"])
            # prefetch: the same offer, the chosen article ahead of the prompt, no tool in any call
            n = len(chat.requests)
            chat.script = None
            r = Chat(load_model(prefetch), ep, hosted=True).ask("When was the Treaty of Amiens signed?")
            self.assertEqual(len(chat.requests) - n, 2)
            self.assertFalse(any("tools" in q["body"] for q in chat.requests[n:]))
            self.assertTrue(chat.requests[-1]["body"]["messages"][-1]["content"].endswith(read("treaty-of-amiens") + "\nWhen was the Treaty of Amiens signed?"))
            self.assertEqual(r["articles"], ["https://www.edgepedia.org/treaty-of-amiens"])
            self.assertNotIn("Authorization", chat.requests[-1]["headers"])
            # any OpenAI-style endpoint by --base-url and --model-name, no model file edit, no key sent
            n = len(chat.requests)
            Chat(load_model(tools), ep, hosted=True, base_url=chat.url + "/", model_name="other-name").ask("Who was Tewodros II?")
            self.assertEqual({q["body"]["model"] for q in chat.requests[n:]}, {"other-name"})
            self.assertFalse(any("Authorization" in q["headers"] for q in chat.requests[n:]))
            # a model that never stops calling the tool: the last round's calls are not run, one more request has no tools
            no_calls = iter([tool_call("ask_edgepedia", '{"query": "Tewodros II"}'), {"content": "Done."}])  # tool_choice ignored once
            chat.script = lambda body: next(no_calls) if (body.get("tool_choice") == "none" or not body.get("tools")) else tool_call("ask_edgepedia", '{"query": "Tewodros II"}')
            n = len(chat.requests)
            r = Chat(load_model(tools), ep, hosted=True).ask("What do koalas eat?")  # no candidate: no offer call
            self.assertEqual((r["answer"], len(r["lookups"]), len(chat.requests) - n), ("Done.", MAX_LOOKUP_ROUNDS + 1, MAX_LOOKUP_ROUNDS + 2))
            self.assertEqual([(q["body"].get("tools"), q["body"].get("tool_choice")) for q in chat.requests[-2:]], [(TOOLS, "none"), (None, None)])
            chat.script = lambda body: {"content": ""}
            for model in (tools, prefetch):  # an empty reply in either mode: asked once more, then a plain error
                n = len(chat.requests)
                with self.assertRaises(RuntimeError) as e:
                    Chat(load_model(model), ep, hosted=True).ask("Who was Tewodros II?")
                self.assertIn("gave no answer", str(e.exception), model)
                self.assertEqual((chat.requests[-1]["body"].get("tools"), chat.requests[-1]["body"].get("tool_choice")),
                                 (TOOLS, "none") if model == tools else (None, None), model)
            self.assertEqual(len(chat.requests) - n, 3)  # prefetch: the offer, the reply, then the one retry
            # the wait for a reply: ten minutes by default, and a timeout says what was waited for, where, and how long
            chat.script = lambda body: time.sleep(1.2)
            with self.assertRaises(RuntimeError) as e:
                Chat(load_model(tools), ep, hosted=True, timeout=0.5).ask("What do koalas eat?")
            self.assertIn(f"{chat.url} within 0.5 s", str(e.exception))
            self.assertIn("loading the model", str(e.exception))
            # another language: the model names zh to ask_edgepedia, which searches and reads in Chinese, live
            with fake_site() as site:
                chat.script = script("none", tool_call("ask_edgepedia", '{"query": "富士山", "lang": "zh"}'))
                r = Chat(load_model(tools), Edgepedia(mode="live", base_url=site.url), hosted=True).ask("富士山有多高？")
                got = json.loads([m for m in r["messages"] if m["role"] == "tool"][0]["content"])
                self.assertEqual((got["lang"], got["title"]), ("zh", "富士山"))
                self.assertEqual(r["articles"], ["https://www.edgepedia.org/zh/%E5%AF%8C%E5%A3%AB%E5%B1%B1"])
                # live, a best hit that is a guess at a misspelling is not read: an error the model can read, nothing listed
                chat.script = script("none", tool_call("ask_edgepedia", '{"query": "What do koalas eat?"}'))
                r = Chat(load_model(tools), Edgepedia(mode="live", base_url=site.url), hosted=True).ask("What do koalas eat?")
                got = json.loads([m for m in r["messages"] if m["role"] == "tool"][0]["content"])
                self.assertEqual(got, {"error": "Edgepedia found no article for these words: What do koalas eat?. Ask with the subject's name alone."})
                self.assertEqual((r["lookups"][0]["args"]["offered"], r["articles"]), (["https://www.edgepedia.org/koala"], []))
                with open(os.path.join(HARNESS, "tests", "fixtures", "live", "search_tewodros.json"), encoding="utf-8") as f:
                    hits = json.load(f)["results"]
                with open(os.path.join(HARNESS, "tests", "fixtures", "live", "search_koalas_misspelling.json"), encoding="utf-8") as f:
                    kola = json.load(f)["results"][0]
                site.search_answer = lambda q: {"query": q, "results": [hits[0], kola, hits[1], hits[2]]}
                chat.script = script("none", tool_call("ask_edgepedia", '{"query": "Tewodros II"}'))
                r = Chat(load_model(tools), Edgepedia(mode="live", base_url=site.url), hosted=True).ask("Tell me of him.")
                got = json.loads([m for m in r["messages"] if m["role"] == "tool"][0]["content"])
                self.assertEqual((got["title"], [h["url"] for h in got["more"]]), ("Tewodros II", [hits[1]["url"]]))  # 3 hits asked: the misspelling left out
                # the tool's own long query is cut to 300 characters at a word, as every live search is
                n = len(site.requests)
                chat.script = script("none", tool_call("ask_edgepedia", json.dumps({"query": "Tewodros II " * 40 + "zebrafishmarker"})))
                Chat(load_model(tools), Edgepedia(mode="live", base_url=site.url), hosted=True).ask("Tell me of him.")
                sent = [urllib.parse.parse_qs(urllib.parse.urlsplit(q["path"]).query)["q"][0] for q in site.requests[n:] if "/search" in q["path"]]
                self.assertTrue(len(sent) == 2 and all(len(q) <= 300 and "zebrafish" not in q and q.endswith("II") for q in sent[1:]), sent)
                site.search_answer = None
            # smoke's three lines: lookup, articles listed, and how the article came (offer, tool, or none)
            for model, reply, want in ((tools, None, [("yes", "offer")] * 2 + [("no", "none"), ("yes", "offer"), ("no", "none")]),
                                       (prefetch, None, [("yes", "offer")] * 2 + [("no", "none"), ("yes", "offer"), ("no", "none")]),
                                       (tools, lambda body: {"content": "none"} if OFFER_QUESTION in body["messages"][-1]["content"] else None
                                        if any(m["role"] == "tool" for m in body["messages"]) else tool_call("ask_edgepedia", '{"query": "Tewodros II"}'),
                                        [("yes", "tool")] * 5),
                                       (tools, lambda body: {"content": "No."} if any(m["role"] == "tool" for m in body["messages"])
                                        else {"content": "none"} if OFFER_QUESTION in body["messages"][-1]["content"] else tool_call("calculator", "{}"),
                                        [("no", "none")] * 5)):
                chat.script = reply
                out = io.StringIO()
                rows = smoke.main(["--model", model, "--offline", self.index, "--hosted"], out=out)
                self.assertEqual([row[1:] for row in rows], want, out.getvalue())
                self.assertEqual(len(rows), len(smoke.QUESTIONS))
            self.assertIn("article from: none", out.getvalue())
            # the command line: the answer, then the harness's own list; nothing listed when no article came
            url = tewodros
            for model, reply, printed in ((tools, None, f"According to Edgepedia ({url}), here is the answer.\n\nEdgepedia articles:\n{url}\n"),
                                          (prefetch, None, f"According to Edgepedia ({url}), here is the answer.\n\nEdgepedia articles:\n{url}\n"),
                                          (tools, lambda body: {"content": "none" if OFFER_QUESTION in body["messages"][-1]["content"] else "No."}, "No.\n")):
                chat.script = reply
                for argv in (["ask", "Who was Tewodros II?", "--model", model, "--offline", self.index, "--hosted"],
                             ["ask", "--offline", "Who was Tewodros II?", "--model", model, "--index", self.index, "--hosted"]):
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                        main(argv)
                    self.assertEqual(out.getvalue(), printed, argv)
            # chat: a turn whose call fails is said on stderr and skipped, the conversation as it was; then two turns typed,
            # the second sent with the first turn's prompt and answer, and each answer's list
            chat.script = lambda body: 500 if "Broken" in json.dumps(body["messages"][-1]) else None
            n = len(chat.requests)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                    mock.patch("sys.stdin", io.StringIO("Broken turn\nWho was Tewodros II?\n\nWhen was the Treaty of Amiens signed?\n")):
                self.assertEqual(main(["chat", "--model", tools, "--offline", self.index, "--hosted"]), 0)
            self.assertIn("error: the model endpoint answered 500", err.getvalue())
            self.assertIn("Edgepedia offered: Tewodros II\nThe model chose: Tewodros II\n", err.getvalue())
            self.assertNotIn("'offered'", err.getvalue())  # plain words, no Python dict
            self.assertTrue(out.getvalue().startswith("\n"))  # the failed turn's blank line, then the answers
            out = io.StringIO(out.getvalue()[1:])
            n += 1  # the failed turn's one call (no candidate, so no offer)
            amiens = "https://www.edgepedia.org/treaty-of-amiens"
            self.assertEqual(out.getvalue(), f"According to Edgepedia ({url}), here is the answer.\n\nEdgepedia articles:\n{url}\n\n"
                                             f"According to Edgepedia ({amiens}), here is the answer.\n\nEdgepedia articles:\n{amiens}\n\n")
            sent = chat.requests[n:]
            self.assertEqual(len(sent), 4)
            self.assertEqual(sent[3]["body"]["messages"][1:3], [{"role": "user", "content": "Who was Tewodros II?"},
                                                                {"role": "assistant", "content": f"According to Edgepedia ({url}), here is the answer."}])
            self.assertTrue(sent[3]["raw"].startswith(json.dumps({"model": "fake-model", "messages": sent[3]["body"]["messages"][:3]}).encode("utf-8")[:-2]))
            chat.script = None
        # smoke.py exits non-zero and skips Q2-Q5 when endpoint is unreachable
        smoke_fail = subprocess.run([sys.executable, os.path.join(HARNESS, "smoke.py"), "--model", os.path.join(HARNESS, "models", "gemma-4-e4b.json"),
                                     "--base-url", "http://127.0.0.1:9/v1", "--model-name", "x", "--offline", self.index],
                                    cwd=HARNESS, capture_output=True, text=True, timeout=30)
        self.assertEqual(smoke_fail.returncode, 1)
        self.assertIn("SKIPPED: endpoint unavailable", smoke_fail.stdout)
        # ask --offline <existing index> without a question refuses instead of sending the path as the prompt
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
            main(["ask", "--offline", self.index, "--model", os.path.join(HARNESS, "models", "gemma-4-e4b.json")])
        self.assertEqual(e.exception.code, 2)
        # invalid base_url scheme fails fast in Chat.__init__
        for bad_url in ("localhost/v1", "file:///etc/passwd"):
            with self.assertRaises(ValueError):
                Chat({"mode": "tools"}, ep, base_url=bad_url, model_name="x")
        # invalid read_max_chars or max_tokens fail fast in Chat.__init__
        for bad_model in ({"mode": "tools", "read_max_chars": 300}, {"mode": "tools", "max_tokens": 0}):
            with self.assertRaises(ValueError):
                Chat(bad_model, ep, base_url="http://127.0.0.1:9/v1", model_name="x")
        # --local is llama.cpp at its own address; --runner picks another (and implies --local); names come from the model file
        parser = argparse.ArgumentParser()
        add_chat_args(parser)
        gemma_path = os.path.join(HARNESS, "models", "gemma-4-e4b.json")
        gemma = load_model(gemma_path)
        offline = ["--offline", self.index]  # parsing never asks the live site
        want = {None: ("http://127.0.0.1:8080/v1", gemma["weights"]["gguf"]),
                "llama.cpp": ("http://127.0.0.1:8080/v1", gemma["weights"]["gguf"]),
                "ollama": ("http://127.0.0.1:11434/v1", gemma["runners"]["ollama"]),
                "lm-studio": ("http://127.0.0.1:1234/v1", gemma["runners"]["lm_studio"]),
                "vllm": ("http://127.0.0.1:8000/v1", gemma["weights"]["huggingface"]),
                "mlx": ("http://127.0.0.1:8080/v1", gemma["runners"]["mlx"])}
        self.assertEqual(set(want) - {None}, set(RUNNERS))
        for runner, (url, name) in want.items():
            for flags in ([["--runner", runner]] if runner else [[]]):
                c = chat_from(parser.parse_args(["--model", gemma_path] + offline + flags))
                self.assertEqual((c.base_url, c.model_name, c.api_key, c.runner), (url, name, None, runner or "llama.cpp"), flags)
        c = chat_from(parser.parse_args(["--model", gemma_path, "--runner", "ollama", "--base-url", "http://127.0.0.1:9/v1", "--model-name", "x"] + offline))
        self.assertEqual((c.base_url, c.model_name, c.timeout, c.api_key), ("http://127.0.0.1:9/v1", "x", 600, None))
        # a model that is not one of the five: no --model, tools mode, the model files' limits; its key by --api-key-env
        c = chat_from(parser.parse_args(["--base-url", "http://127.0.0.1:9/v1", "--model-name", "x", "--api-key-env", "FAKE_CHAT_KEY"] + offline))
        self.assertEqual((c.model["mode"], c.model["max_tokens"], c.model["read_max_chars"], c.api_key),
                         ("tools", gemma["max_tokens"], gemma["read_max_chars"], "test-key"))
        c = chat_from(parser.parse_args(["--runner", "ollama", "--model-name", "my-model"] + offline))  # a runner's address, any model
        self.assertEqual((c.base_url, c.model_name, c.model["mode"]), ("http://127.0.0.1:11434/v1", "my-model", "tools"))
        with self.assertRaises(ValueError):
            chat_from(parser.parse_args(offline))
        self.assertEqual(chat_from(parser.parse_args(["--model", gemma_path, "--timeout", "900"] + offline)).timeout, 900)
        self.assertEqual(chat_from(parser.parse_args(["--model", gemma_path, "--lang", " ZH "] + offline)).lang, "zh")
        with self.assertRaises(ValueError) as e:  # a --lang that is not a language code stops the command, naming what was typed
            chat_from(parser.parse_args(["--model", gemma_path, "--lang", "Chinese", "--online"]))
        self.assertIn("'Chinese'", str(e.exception))
        qwen = os.path.join(HARNESS, "models", "qwen-4-35b.json")
        os.environ["OPENROUTER_API_KEY"] = os.environ.get("OPENROUTER_API_KEY") or "unused"
        self.assertEqual(chat_from(parser.parse_args(["--model", qwen, "--hosted"] + offline)).base_url, load_model(qwen)["hosted"]["base_url"])
        for flags, model in (([], "deepseek-4.1-flash-1214.json"), (["--hosted"], "gemma-4-e4b.json")):
            with self.assertRaises(ValueError):  # no GGUF named for DeepSeek, no hosted id for Gemma: say so, never guess a name
                chat_from(parser.parse_args(["--model", os.path.join(HARNESS, "models", model)] + offline + flags))
        # conflicting endpoint/index flags and invalid timeouts fail loudly
        for bad_flags in (["--model", qwen, "--runner", "llama.cpp", "--hosted"], ["--model", qwen, "--runner", "ollama", "--hosted"],
                          ["--model", gemma_path, "--timeout", "inf"], ["--model", gemma_path, "--timeout", "0"],
                          ["--model", gemma_path, "--offline", self.index, "--index", self.index + ".other"]):
            with self.assertRaises(ValueError, msg=bad_flags):
                chat_from(parser.parse_args(bad_flags + ([] if "--offline" in bad_flags else offline)))
        # --hosted with custom --base-url resolves hosted model name without leaking OPENROUTER_API_KEY
        c_hosted_custom = chat_from(parser.parse_args(["--model", os.path.join(HARNESS, "models", "deepseek-4.1-flash-1214.json"),
                                                       "--hosted", "--base-url", "http://127.0.0.1:9/v1"] + offline))
        self.assertEqual((c_hosted_custom.model_name, c_hosted_custom.api_key), ("deepseek/deepseek-v4.1-flash-1214", None))
        # nothing answering at the local address: one plain sentence that names the example, and --hosted only when the
        # model file has a hosted model (Gemma has none, Qwen has one); mocked off port 8000 so local vLLM never collides
        with mock.patch.dict(RUNNERS, {"vllm": ("http://127.0.0.1:9/v1", RUNNERS["vllm"][1])}):
            for model, hosted in ((gemma, False), (load_model(qwen), True)):
                with self.assertRaises(RuntimeError) as e:
                    Chat(model, ep, runner="vllm").ask("Who was Tewodros II?")
                self.assertIn("examples/vllm.md", str(e.exception))
                self.assertEqual("--hosted" in str(e.exception), hosted, model["name"])
        self.assertEqual(MAX_LOOKUP_ROUNDS, 6)
        for path in glob.glob(os.path.join(HARNESS, "models", "*.json")):
            self.assertNotIn("local", load_model(path))
            self.assertEqual(load_model(path)["read_max_chars"], 16000)
        # each runner example's ask command resolves to that runner, at the port and the model name the example starts
        for example, runner in [("llama-cpp", "llama.cpp"), ("ollama", "ollama"), ("lm-studio", "lm-studio"), ("vllm", "vllm"), ("mlx", "mlx")]:
            with open(os.path.join(HARNESS, "examples", f"{example}.md"), encoding="utf-8") as f:
                text = f.read()
            ask = shlex.split(re.search(r"^python3 -m edgepedia ask .*$", text, re.M).group(0))[5:]  # after the question
            ask[ask.index("--model") + 1] = os.path.join(HARNESS, ask[ask.index("--model") + 1])
            c = chat_from(parser.parse_args(ask + offline))
            self.assertEqual(c.runner, runner, example)
            self.assertIn(c.base_url.split(":")[-1].split("/")[0], text, example)
            self.assertIn(c.model_name.split(":")[0] if runner == "llama.cpp" else c.model_name, text, example)
        # a command in a code block is exactly what a person pastes: no note after "#", and python3 (a stock Mac has
        # no "python"), in every example and the README
        for path in glob.glob(os.path.join(HARNESS, "examples", "*.md")) + [os.path.join(HARNESS, "README.md")]:
            with open(path, encoding="utf-8") as f:
                blocks = re.findall(r"^```(\w*)\n(.*?)^```", f.read(), re.S | re.M)
            self.assertEqual([b for lang, b in blocks if lang != "python" and "#" in b], [], path)
            self.assertEqual([b for lang, b in blocks if lang != "python" and re.search(r"^python(?!3 )", b, re.M)], [], path)
        with open(os.path.join(HARNESS, "README.md"), encoding="utf-8") as f:
            readme = f.read()
        blanks = ("[HUGGING FACE ADDRESS]", "[EDGEPEDIA DOWNLOAD ADDRESS]", "[REPOSITORY ADDRESS]")
        for address in (dl.HUGGING_FACE_ADDRESS, dl.EDGEPEDIA_DOWNLOAD_ADDRESS):
            self.assertIn(address, readme)  # each download address is the README's, blank or filled
        self.assertIn("python3 -m edgepedia download top50k\npython3 -m edgepedia build-index\npython3 -m edgepedia ask", readme)
        if os.environ.get("EDGEPEDIA_FINAL") == "1":  # final form: no blank or DRAFT left in any tracked doc, valid https addresses
            for md in glob.glob(os.path.join(HARNESS, "**", "*.md"), recursive=True):
                if os.path.basename(md) == "PROGRESS.md":
                    continue
                with open(md, encoding="utf-8") as f:
                    self.assertIsNone(re.search(r"(?i)\bdraft\b", f.read()), md)
            self.assertEqual(([b for b in blanks if b in readme], len(dl.bases())), ([], 2))  # the three filled, both addresses in the code
            self.assertTrue(all(b.startswith("https://") for b in dl.bases()), dl.bases())
            self.assertEqual(re.findall(r"\[[A-Z][A-Z ]{2,}\](?!\()", re.sub(r"`[^`\n]*`", "", readme)), [])  # not a flag's [INDEX] or markdown link
            final_barred = re.compile(r"\b(?:" + "|".join(["Da" + "ve", "Wiki" + "pedia", "MI" + "T", "Apa" + "che", "Mo" + "dal"]) + r")\b|CC-" + "BY", re.I)
            self.assertIsNone(final_barred.search(readme))


if __name__ == "__main__":
    unittest.main()
