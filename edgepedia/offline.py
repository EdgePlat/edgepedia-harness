"""Offline mode: a local SQLite index built from a downloaded corpus release, and lookups over it.

The index covers the release's catalog (every article's title, aliases, snippet, and address, whatever the size)
and holds full text for the articles the release downloaded. Our own small index: an exact title or alias match
comes first, then a full-text match on title, aliases, and snippet.
"""
import glob
import gzip
import json
import os
import pathlib
import re
import shlex
import sqlite3
import sys
import zlib

from .client import ID_RE, article, fold, ref_of, section_of, split_credit

BASE_RE = re.compile(r"^(.+?) \([^()]*\)$")
# Words a question opens with; dropped before the exact-name lookup and from the text match.
QUESTION_WORDS = set("who what when where which why how is was were are did does do the a an of tell me about".split())
# English function and question words: a one-word run of a prompt made of one of these names no article (phrases()).
COMMON = (
    "a", "about", "above", "across", "after", "again", "against", "all", "almost", "along", "also", "although", "always",
    "am", "among", "an", "and", "another", "any", "anyone", "anything", "are", "around", "as", "at", "back", "be",
    "became", "because", "become", "been", "before", "being", "below", "between", "both", "but", "by", "can", "cannot",
    "could", "did", "do", "does", "doing", "done", "down", "during", "each", "either", "else", "enough", "even", "ever",
    "every", "explain", "few", "first", "for", "from", "further", "get", "give", "go", "had", "has", "have", "having",
    "he", "her", "here", "him", "his", "how", "however", "i", "if", "in", "into", "is",
    "it", "its", "just", "know", "last", "least", "less", "like", "made", "make", "many", "may", "me", "might",
    "more", "most", "much", "must", "my", "near", "need", "neither", "never", "new", "next", "no", "nor",
    "not", "now", "of", "off", "often", "old", "on", "once", "one", "only", "or", "other", "our", "out", "over",
    "own", "please", "quite", "rather", "really", "said", "same", "say", "says", "see", "shall", "she", "should", "since",
    "so", "some", "someone", "something", "still", "such", "tell", "than", "that", "the", "their", "them",
    "then", "there", "these", "they", "thing", "things", "this", "those", "though", "through", "thus", "to", "too",
    "under", "until", "up", "upon", "us", "use", "used", "very", "was", "we", "well", "were", "what", "whatever", "when",
    "where", "whether", "which", "while", "who", "whom", "whose", "why", "will", "with", "within", "without", "would",
    "yes", "yet", "you", "your",
)
_COMMON = frozenset(COMMON)
_SIZE_ORDER = {"top50k": 1, "top100k": 2, "top200k": 3, "full": 4}


def _jsonl(path):
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)
    except (EOFError, OSError, zlib.error, ValueError) as e:  # cut short, not gzip, or not JSON lines
        raise ValueError(f"{path} cannot be read ({type(e).__name__}: {e}); download it again") from None


def build_index(release_dir, out_path, log=sys.stderr):
    """The new index replaces an old one only when the release is whole; otherwise it fails and the old one stays."""
    release_dir = os.path.expanduser(release_dir)
    if not os.path.exists(os.path.join(release_dir, "manifest.json")) and glob.glob(
            os.path.join(glob.escape(release_dir), "edgepedia-en-*", "manifest.json")):
        release_dir = find_release(release_dir)  # the release root (card, license, size folders): its one size, or the choice named
    out_path = os.path.expanduser(out_path)
    if os.path.isdir(out_path):
        raise ValueError(f"--out {out_path} is a folder; pass a file path such as {os.path.join(out_path, 'index.sqlite')}")
    tmp = out_path + ".building"
    try:
        return _build(release_dir, out_path, tmp, log)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _build(release_dir, out_path, tmp, log):
    if not os.path.exists(os.path.join(release_dir, "manifest.json")):
        raise FileNotFoundError(f"{release_dir} has no manifest.json: the folder needs manifest.json, catalog.jsonl.gz, aliases.jsonl.gz, "
                                "and the articles' .jsonl.gz files (the Parquet files are for other tools).")
    with open(os.path.join(release_dir, "manifest.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    if glob.glob(os.path.join(glob.escape(release_dir), "articles-*.jsonl.gz")):
        raise FileNotFoundError(f"the articles-*.jsonl.gz files belong in an articles/ folder inside {release_dir}; "
                                "move them there and run build-index again (the index was not replaced)")
    shards = sorted(glob.glob(os.path.join(glob.escape(release_dir), "articles", "articles-*.jsonl.gz")))
    catalog_path = os.path.join(release_dir, "catalog.jsonl.gz")
    if not shards and not os.path.exists(catalog_path):
        raise FileNotFoundError(f"no catalog.jsonl.gz and no articles/articles-*.jsonl.gz under {release_dir}")
    missing = []
    if manifest.get("catalog_articles") is not None and not os.path.exists(catalog_path):
        missing.append("catalog.jsonl.gz")
    if manifest.get("aliases") and not os.path.exists(os.path.join(release_dir, "aliases.jsonl.gz")):
        missing.append("aliases.jsonl.gz")
    for entry in manifest.get("files") or ():
        rel = entry.get("path") if isinstance(entry, dict) else None
        if isinstance(rel, str) and rel.endswith(".jsonl.gz"):
            if not os.path.exists(os.path.join(release_dir, *rel.split("/"))):
                if rel not in missing:
                    missing.append(rel)
    if missing:
        raise ValueError(f"{release_dir} is not a whole release: missing {', '.join(missing)}. "
                         "Download the missing files again; the index was not replaced.")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if os.path.exists(tmp):
        os.remove(tmp)
    db = sqlite3.connect(tmp)
    try:
        db.executescript("""
            PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE articles (n INTEGER PRIMARY KEY, id TEXT UNIQUE, slug TEXT UNIQUE, title TEXT, url TEXT, snippet TEXT, md BLOB);
            CREATE TABLE names (key TEXT, n INTEGER, kind INTEGER);
            CREATE VIRTUAL TABLE text USING fts5(title, snippet, content='', tokenize='porter unicode61 remove_diacritics 2');
            CREATE VIRTUAL TABLE alias_fts USING fts5(aliases, content='', tokenize='porter unicode61 remove_diacritics 2');
        """)
        row_of = {}

        def add(rows):  # catalog rows (or, with no catalog, the shards' records), md filled in later
            batch = []
            marked = 0
            for r in rows:
                row_of[r["id"]] = len(row_of) + 1
                if r.get("in_release"):
                    marked += 1
                batch.append((row_of[r["id"]], r["id"], r["slug"], r["title"], r["url"], r["snippet"]))
                if len(batch) == 10000:
                    db.executemany("INSERT INTO articles VALUES (?,?,?,?,?,?,NULL)", batch)
                    batch = []
                    print(f"catalog {len(row_of)} of {total_catalog}", file=log, flush=True)
            db.executemany("INSERT INTO articles VALUES (?,?,?,?,?,?,NULL)", batch)
            return marked

        if os.path.exists(catalog_path):
            total_catalog = manifest.get("catalog_articles", "?")
            in_release = add(_jsonl(catalog_path))
            if manifest.get("catalog_articles") is not None and len(row_of) != manifest["catalog_articles"]:
                raise ValueError(f"{release_dir} is not a whole release: the manifest lists a catalog of {manifest['catalog_articles']} "
                                 f"articles and catalog.jsonl.gz holds {len(row_of)}. Download it again; the index was not replaced.")
        else:  # a release without a catalog: the downloaded articles are the whole catalog
            print("no catalog.jsonl.gz: indexing the downloaded articles only", file=log, flush=True)
            total_catalog = manifest.get("articles", "?")
            add(r for shard in shards for r in _jsonl(shard))
            in_release = None
        print(f"catalog {len(row_of)} of {total_catalog}", file=log, flush=True)

        total = manifest.get("articles")
        done = 0
        for shard in shards:
            batch = []
            for r in _jsonl(shard):
                if r["id"] not in row_of:
                    raise ValueError(f"{os.path.basename(shard)}: article {r['id']} is not in the catalog")
                batch.append((zlib.compress(r["markdown"].encode("utf-8"), 6), row_of[r["id"]]))
                done += 1
                if done % 10000 == 0:
                    print(f"records {done} of {total}", file=log, flush=True)
            db.executemany("UPDATE articles SET md = ? WHERE n = ?", batch)
        print(f"records {done} of {total}", file=log, flush=True)

        alias_text = {}
        aliases = read_aliases = 0
        alias_path = os.path.join(release_dir, "aliases.jsonl.gz")
        if os.path.exists(alias_path):
            rows = []
            for a in _jsonl(alias_path):
                read_aliases += 1
                n = row_of.get(a["id"])
                if n:
                    rows.append((a["alias"], n))
                    alias_text.setdefault(n, []).append(a["alias"])
                if len(rows) == 50000:
                    db.executemany("INSERT INTO names VALUES (?,?,1)", rows)
                    aliases += len(rows)
                    rows = []
            db.executemany("INSERT INTO names VALUES (?,?,1)", rows)
            aliases += len(rows)
        print(f"aliases {aliases}", file=log, flush=True)
        short = []
        if total is not None and done != total:
            short.append(f"the manifest lists {total} articles with full text and the shards hold {done}")
        if in_release is not None and in_release != done:
            short.append(f"the catalog marks {in_release} articles as downloaded and the shards hold {done}")
        if manifest.get("aliases") is not None and read_aliases != manifest["aliases"]:
            short.append(f"the manifest lists {manifest['aliases']} aliases and aliases.jsonl.gz holds {read_aliases}")
        if short:
            raise ValueError(f"{release_dir} is not a whole release: {'; '.join(short)}. Download the missing files again; "
                             "the index was not replaced.")

        cur = db.execute("SELECT n, title, snippet FROM articles")
        while True:
            part = cur.fetchmany(10000)
            if not part:
                break
            db.executemany("INSERT INTO names VALUES (?,?,0)", [(fold(t), n) for n, t, _ in part])
            # a title's name without its closing parenthesis ("Mount Fuji (富士山)"), after titles and aliases
            db.executemany("INSERT INTO names VALUES (?,?,2)", [(fold(m.group(1)), n) for n, t, _ in part for m in [BASE_RE.match(t)] if m])
            db.executemany("INSERT INTO text (rowid, title, snippet) VALUES (?,?,?)",
                           [(n, t, s) for n, t, s in part])
            db.executemany("INSERT INTO alias_fts (rowid, aliases) VALUES (?,?)",
                           [(n, " ".join(alias_text[n])) for n, _, _ in part if n in alias_text])
            print(f"search index {part[-1][0]} of {len(row_of)}", file=log, flush=True)
        db.execute("CREATE INDEX names_key ON names (key, kind)")
        db.execute("CREATE INDEX articles_title ON articles (title COLLATE NOCASE)")
        db.executemany("INSERT INTO meta VALUES (?,?)", [("release", str(manifest.get("release"))), ("size", str(manifest.get("size"))),
                                                         ("catalog", str(len(row_of))), ("articles", str(done)), ("aliases", str(aliases))])
        db.commit()
    finally:
        db.close()
    os.replace(tmp, out_path)
    return done


def _size_key(path):
    base = os.path.basename(path)
    return (_SIZE_ORDER.get(base.rsplit("-", 1)[-1], 0), base)


def find_release(folder):
    """The one release folder download wrote under folder (build-index's default input)."""
    folder = os.path.expanduser(folder)
    found = sorted(os.path.dirname(m) for m in glob.glob(os.path.join(glob.escape(folder), "edgepedia-en-*", "manifest.json")))
    if not found:
        raise FileNotFoundError(f"{folder} holds no downloaded release; download one with: python3 -m edgepedia download top50k")
    if len(found) > 1:
        pick = max(found, key=_size_key)
        raise ValueError(f"{folder} holds {len(found)} releases ({', '.join(os.path.basename(f) for f in found)}); "
                         f"name the one to index: python3 -m edgepedia build-index {shlex.quote(pick)}")
    return found[0]


class Index:
    def __init__(self, path):
        path = os.path.expanduser(path)
        if os.path.isdir(path):
            inside = os.path.join(path, "index.sqlite")
            if os.path.isfile(inside):
                path = inside
            else:
                raise FileNotFoundError(f"{path} is a folder, not an index file (and has no index.sqlite inside it); "
                                        f"build one with: python3 -m edgepedia build-index <release> --out {shlex.quote(inside)}")
        elif not os.path.exists(path):
            raise FileNotFoundError(f"no index at {path}; build it with: python3 -m edgepedia build-index <release> --out {shlex.quote(path)}")
        self.db = sqlite3.connect(pathlib.Path(path).resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
        cols = [r[1] for r in self.db.execute("PRAGMA table_info(text)")]
        self._text_weights = "5.0, 3.0, 1.0" if len(cols) == 3 else "5.0, 1.0"
        self._has_alias_fts = bool(self.db.execute("SELECT 1 FROM sqlite_master WHERE name = 'alias_fts'").fetchone())

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def _rows(self, where, args):
        return self.db.execute(f"SELECT n, id, title, url, snippet, md FROM articles WHERE {where}", args).fetchall()

    def _titled(self, ref):
        """Articles titled exactly ref, its own letter case first: "Google+" is not "Google", which folds the same."""
        ref = str(ref).strip()
        return [n for (n,) in self.db.execute(
            "SELECT n FROM articles WHERE title = ? COLLATE NOCASE ORDER BY title = ? DESC, (md IS NULL), n", (ref, ref))]

    def search(self, query, k=5):
        k = int(k)
        if k <= 0:
            return []
        exact = self._titled(query)
        key = fold(query)
        raw_words = key.split()
        words = raw_words
        while len(words) > 1 and words[0] in QUESTION_WORDS:
            words = words[1:]
        keys = list(dict.fromkeys(filter(None, [key, " ".join(words)])))
        found = exact + ([n for (n,) in self.db.execute(
            f"SELECT names.n FROM names JOIN articles USING (n) "
            f"WHERE names.key IN ({','.join('?' * len(keys))}) "
            f"GROUP BY names.n "
            f"ORDER BY MIN(CASE WHEN names.key = ? THEN 0 ELSE 1 END), MIN(names.kind), MIN(articles.md IS NULL), names.n "
            f"LIMIT ?", keys + [key, k + len(exact)])] if keys else [])
        found = list(dict.fromkeys(found))
        if len(found) < k and len(words) >= 2:
            span = words[:12]
            for length in range(min(len(span) - 1, 6), 1, -1):
                phrases = list(dict.fromkeys(
                    " ".join(span[i:i + length]) for i in range(len(span) - length + 1)
                    if span[i] not in QUESTION_WORDS and span[i + length - 1] not in QUESTION_WORDS
                ))
                if not phrases:
                    continue
                found += [n for (n,) in self.db.execute(
                    f"SELECT names.n FROM names JOIN articles USING (n) "
                    f"WHERE names.key IN ({','.join('?' * len(phrases))}) "
                    f"GROUP BY names.n "
                    f"ORDER BY MIN(names.kind), MIN(articles.md IS NULL), names.n "
                    f"LIMIT ?", phrases + [k + len(found)])]
                found = list(dict.fromkeys(found))
                if len(found) >= k:
                    break
        terms = [w for w in words if w not in QUESTION_WORDS] or words
        if terms and len(found) < k:
            quoted = ['"' + t.replace('"', '""') + '"' for t in terms]
            queries = [(" AND ".join(quoted),), (" OR ".join(quoted),)] if len(quoted) > 1 else [(quoted[0],)]
            for (expr,) in queries:
                if len(found) >= k:
                    break
                found += [n for (n,) in self.db.execute(
                    f"SELECT rowid FROM text WHERE text MATCH ? ORDER BY bm25(text, {self._text_weights}) LIMIT ?",
                    (expr, k + len(found)))]
                found = list(dict.fromkeys(found))
            if self._has_alias_fts and len(found) < k:
                for (expr,) in queries:
                    if len(found) >= k:
                        break
                    found += [n for (n,) in self.db.execute(
                        "SELECT rowid FROM alias_fts WHERE alias_fts MATCH ? ORDER BY bm25(alias_fts) LIMIT ?",
                        (expr, k + len(found)))]
                    found = list(dict.fromkeys(found))
        return [self._hit(n) for n in found[:k]]

    def _hit(self, n):
        _, id_, title, url, snippet, md = self._rows("n = ?", (n,))[0]
        return {"id": id_, "title": title, "url": url, "snippet": snippet, "where": "local" if md else "online", "lang": "en",
                "match": None}

    def phrases(self, text, k=3):
        """Up to k articles text names: every run of 1 to 6 consecutive words of it, folded, looked up exactly among
        titles and aliases. A longer run comes first, then one that starts earlier; a one-word run counts only when the
        word is not in COMMON and has at least 3 letters. Each article once; fewer than k are not padded."""
        words = fold(text).split()
        runs = {}  # folded run -> (minus its length, where it starts), the best place each run is found
        for length in range(6, 0, -1):
            for i in range(len(words) - length + 1):
                if length == 1 and (words[i] in _COMMON or len(words[i]) < 3):
                    continue
                runs.setdefault(" ".join(words[i:i + length]), (-length, i))
        best = {}
        keys = list(runs)
        for at in range(0, len(keys), 500):  # under SQLite's oldest limit on parameters
            part = keys[at:at + 500]
            for key, n, kind, missing in self.db.execute(
                    f"SELECT names.key, names.n, names.kind, articles.md IS NULL FROM names JOIN articles USING (n) "
                    f"WHERE names.key IN ({','.join('?' * len(part))})", part):
                order = runs[key] + (kind, missing, n)
                if n not in best or order < best[n]:
                    best[n] = order
        return [self._hit(n) for n in sorted(best, key=best.get)[:max(int(k), 0)]]

    def read(self, ref, max_chars=6000, section=None):
        ref = ref_of(ref)[0]
        if not ref:
            raise LookupError("no article named")
        low = ref.lower()
        rows = self._rows("id = ?", (low,)) if ID_RE.match(low) else []
        rows = rows or self._rows("slug = ?", (low,))
        if not rows:
            titled = self._titled(ref)
            rows = self._rows("n = ?", titled[:1]) if titled else []
        if not rows:
            key = fold(ref)
            if key:
                named = self.db.execute(
                    "SELECT names.n FROM names JOIN articles USING (n) "
                    "WHERE names.key = ? ORDER BY names.kind, (articles.md IS NULL), names.n LIMIT 1",
                    (key,),
                ).fetchone()
                rows = self._rows("n = ?", named) if named else []
        if not rows:
            raise LookupError(f"Edgepedia has no article for this: {ref}")
        _, id_, title, url, snippet, md = rows[0]
        found = {"id": id_, "title": title, "url": url, "snippet": snippet}
        if not md:
            return article(found, None, max_chars, "online", "en")
        markdown, credit = split_credit(zlib.decompress(md).decode("utf-8"))
        if section:
            markdown, section = section_of(markdown, title, section)
        return article(found, markdown, max_chars, "local", "en", section, credit)
