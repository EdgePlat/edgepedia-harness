"""python3 -m edgepedia download <size> [--to FOLDER] [--from ADDRESS]

Tries the Hugging Face copy first and, when it cannot be reached, says so and uses the copy at www.edgepedia.org;
--from names one address outright. Fetches one corpus size into <FOLDER>/edgepedia-en-2.2.0-<size>/: manifest.json,
CHECKSUMS.sha256, and LICENSE.md, then the catalog, the aliases, and the articles' .jsonl.gz shards the manifest lists
(not the Parquet files). Each file is checked against its sha256 in the manifest, and the manifest against the checksum
file; a partial file is resumed, a finished one skipped. The manifest is written last, so a folder that has one is whole.
"""
import hashlib
import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.request

from .client import USER_AGENT

# The two copies, in the order tried: the Hugging Face dataset page (its files are under <page>/resolve/main/), then the
# www.edgepedia.org folder the release folders sit in.
HUGGING_FACE_ADDRESS = "https://huggingface.co/datasets/EdgePlat/edgepedia"
EDGEPEDIA_DOWNLOAD_ADDRESS = "https://www.edgepedia.org/downloads"
RELEASE = "edgepedia-en-2.2.0"
SIZES = ("top50k", "top100k", "top200k", "full")
DEFAULT_FOLDER = "~/edgepedia"
FILE_RE = re.compile(r"^(?:catalog|aliases)\.jsonl\.gz$|^articles/articles-\d{5}\.jsonl\.gz$")
HF_DATASET_RE = re.compile(r"^(https?://(?:[^/]*\.)?(?:huggingface\.co|hf-mirror\.com)(?::\d+)?/datasets/[^/]+/[^/]+)(?:/tree/([^/]+))?$", re.I)
CHUNK = 1 << 20
SMALL_FILE_CAP = 16 << 20  # CHECKSUMS.sha256, manifest.json, and LICENSE.md are read whole, up to this


class _NetworkError(OSError):
    """A network or remote-server failure (as opposed to a local disk error such as ENOSPC or PermissionError)."""


def _normalize_base(url, size_name=None, hf_page=False):
    """Normalize a download base address: trim whitespace and trailing '/', skip empty or '[...]' blanks, strip a
    trailing '/<size_name>' duplicate suffix, and turn a Hugging Face dataset/tree page into its '/resolve/<rev>' root."""
    u = (url or "").strip().rstrip("/")
    if not u or u.startswith("["):
        return None
    if not re.match(r"^https?://", u, re.I):
        raise ValueError(f"download address must start with https:// or http://, not {url!r}")
    if size_name and u.endswith("/" + size_name):
        u = u[:-(len(size_name) + 1)].rstrip("/")
    if not u:
        return None
    m = HF_DATASET_RE.match(u)
    if m:
        u = f"{m.group(1)}/resolve/{m.group(2) or 'main'}"
    elif hf_page:
        m_tree = re.match(r"^(https?://.+)/tree/([^/]+)$", u, re.I)
        if m_tree:
            u = f"{m_tree.group(1)}/resolve/{m_tree.group(2)}"
        elif "/resolve/" not in u:
            u = u + "/resolve/main"
    return u


def bases():
    """The addresses under which edgepedia-en-2.2.0-<size>/ sits, in the order tried; the blanks left out."""
    return [b for b in (_normalize_base(HUGGING_FACE_ADDRESS, hf_page=True),
                        _normalize_base(EDGEPEDIA_DOWNLOAD_ADDRESS)) if b]


def _open(url, start=0, timeout=60):
    headers = {"User-Agent": USER_AGENT}
    if start:
        headers["Range"] = f"bytes={start}-"
    try:
        return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)
    except urllib.error.HTTPError as e:
        code = e.code
        e.close()
        err = _NetworkError(f"{url} answered {code}")
        err.code = code
        raise err from None
    except (OSError, http.client.HTTPException) as e:
        raise _NetworkError(f"{url} cannot be reached: {getattr(e, 'reason', e)}") from None


def _read_bytes(url, timeout):
    try:
        with _open(url, timeout=timeout) as r:
            body = r.read(SMALL_FILE_CAP + 1)
        if len(body) > SMALL_FILE_CAP:
            raise _NetworkError(f"{url} is over {SMALL_FILE_CAP:,} bytes, too large to be this file")
        return body
    except _NetworkError:
        raise
    except (OSError, http.client.HTTPException) as e:
        raise _NetworkError(f"{url} cannot be reached: {getattr(e, 'reason', e)}") from None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _fetch(url, dest, want_bytes, want_sha, log, timeout):
    """One file into dest, resuming dest.part; a file whose bytes do not match its sha256 is removed and fails."""
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > want_bytes:
        os.remove(part)
        have = 0
    if have < want_bytes:
        try:
            resp = _open(url, have, timeout)
        except _NetworkError as e:
            if have > 0 and getattr(e, "code", None) == 416:
                if os.path.exists(part):
                    os.remove(part)
                have = 0
                resp = _open(url, 0, timeout)
            else:
                raise
        with resp as r:
            ctype = (r.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype == "text/html":
                raise _NetworkError(f"{url} returned HTML instead of a data file")
            cl_raw = r.headers.get("Content-Length")
            cl = int(cl_raw) if (cl_raw and cl_raw.strip().isdigit()) else None
            cr = r.headers.get("Content-Range") or ""
            resumed = False
            if have and r.status == 206:
                m_cr = re.match(r"^bytes (\d+)-(\d+)/(\d+)$", cr.strip())
                if m_cr and int(m_cr.group(1)) == have and int(m_cr.group(3)) == want_bytes:
                    if cl is not None and have + cl != want_bytes:
                        raise _NetworkError(f"{url} answered with {cl:,} bytes (expected {want_bytes - have:,} remaining)")
                    resumed = True
                else:
                    raise _NetworkError(f"{url} answered 206 with unexpected Content-Range {cr!r}")
            else:
                if cl is not None and cl != want_bytes:
                    raise _NetworkError(f"{url} answered with {cl:,} bytes (expected {want_bytes:,})")
            bad_magic = False
            with open(part, "ab" if resumed else "wb") as f:
                got, shown, why = (have if resumed else 0), (have if resumed else 0), "the connection closed"
                while True:
                    try:
                        block = r.read(CHUNK)
                    except (http.client.HTTPException, OSError) as e:  # a dropped connection or a timeout
                        why = type(e).__name__
                        break
                    if not block:
                        break
                    if got + len(block) > want_bytes:  # more than manifest.json lists: stopped now, not written
                        f.close()
                        os.remove(part)
                        raise _NetworkError(f"{url} sent more than the {want_bytes:,} bytes manifest.json lists")
                    if got == 0 and dest.endswith(".gz") and len(block) >= 2 and block[:2] != b"\x1f\x8b":
                        bad_magic = True
                        break
                    f.write(block)
                    got += len(block)
                    if got - shown >= 16 * CHUNK:
                        shown = got
                        print(f"  {got:,} of {want_bytes:,} bytes", file=log, flush=True)
            if bad_magic:
                if os.path.exists(part):
                    os.remove(part)
                raise _NetworkError(f"{url} did not return a gzip file")
        if got < want_bytes:  # the bytes so far stay in dest.part for the next run
            raise _NetworkError(f"{url} stopped at {got:,} of {want_bytes:,} bytes ({why}); run the same command again to resume")
    if os.path.getsize(part) != want_bytes or _sha256(part) != want_sha:
        os.remove(part)
        raise ValueError(f"{os.path.basename(dest)} does not match its sha256 in manifest.json; it was removed, "
                         "so run the same command again")
    os.replace(part, dest)


def download(size, to=DEFAULT_FOLDER, base=None, log=sys.stderr, timeout=60):
    """-> the release folder. base is an address under which edgepedia-en-2.2.0-<size>/ sits; without it, the
    Hugging Face copy, then the www.edgepedia.org one when the first cannot be reached."""
    if size not in SIZES:
        raise ValueError(f"the size is one of {', '.join(SIZES)}, not {size!r}")
    name = f"{RELEASE}-{size}"
    if base is not None:
        norm = _normalize_base(base, size_name=name)
        tried = [norm] if norm else []
    else:
        tried = [b for b in (_normalize_base(b, size_name=name) for b in bases()) if b]
    if not tried:
        raise ValueError("the corpus has no download address in this harness yet, so pass --from with the address "
                         f"under which {RELEASE}-<size>/ sits")
    folder = os.path.join(os.path.expanduser(to), name)
    manifest_path = os.path.join(folder, "manifest.json")
    for i, b in enumerate(tried):
        root = f"{b.rstrip('/')}/{name}/"
        probe_timeout = min(timeout, 15) if i < len(tried) - 1 else timeout
        try:
            checksums = _read_bytes(root + "CHECKSUMS.sha256", probe_timeout)
            sums = {}
            for line in checksums.decode("utf-8").splitlines():
                if "  " in line:
                    digest, rel = line.split("  ", 1)
                    sums[rel] = digest
            if "manifest.json" not in sums:
                raise ValueError(f"{root}CHECKSUMS.sha256 does not list manifest.json; nothing was downloaded")
            manifest_bytes = _read_bytes(root + "manifest.json", timeout)
            if sums.get("manifest.json") != hashlib.sha256(manifest_bytes).hexdigest():
                raise ValueError(f"{root}manifest.json does not match its line in CHECKSUMS.sha256; nothing was downloaded")
            manifest = json.loads(manifest_bytes.decode("utf-8"))
            if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), list):
                raise ValueError(f"{root}manifest.json is not a valid release manifest; nothing was downloaded")
            files = [f for f in manifest["files"] if isinstance(f, dict) and isinstance(f.get("path"), str) and f["path"].endswith(".jsonl.gz")]
            if not files:
                raise ValueError(f"{root}manifest.json lists no .jsonl.gz files; nothing was downloaded")
            strange = [f["path"] for f in files if not FILE_RE.match(f["path"])]
            if strange:
                raise ValueError(f"manifest.json lists files outside the release layout: {', '.join(strange)}")
            for f in files:
                if not isinstance(f.get("bytes"), int) or isinstance(f.get("bytes"), bool) or f["bytes"] < 0 or not isinstance(f.get("sha256"), str):
                    raise ValueError(f"manifest.json has an invalid entry for {f['path']}")
                if f["sha256"] != sums.get(f["path"]):
                    raise ValueError(f"{root}{f['path']} does not match its line in CHECKSUMS.sha256; nothing was downloaded")
            files.sort(key=lambda f: (f["path"].startswith("articles/"), f["path"] != "catalog.jsonl.gz", f["path"]))
            license_bytes = _read_bytes(root + "LICENSE.md", timeout)
            if sums.get("LICENSE.md") != hashlib.sha256(license_bytes).hexdigest():
                raise ValueError(f"{root}LICENSE.md does not match its line in CHECKSUMS.sha256; nothing was downloaded")
            os.makedirs(os.path.join(folder, "articles"), exist_ok=True)
            if os.path.exists(manifest_path):
                with open(manifest_path, "rb") as mf:
                    if mf.read() != manifest_bytes:
                        os.remove(manifest_path)
            total, done = sum(f["bytes"] for f in files), 0
            for idx, f in enumerate(files, 1):
                dest = os.path.join(folder, *f["path"].split("/"))
                if os.path.exists(dest) and os.path.getsize(dest) == f["bytes"] and _sha256(dest) == f["sha256"]:
                    state = "already here"
                else:
                    if os.path.exists(manifest_path):
                        os.remove(manifest_path)
                    if os.path.exists(dest):
                        os.remove(dest)
                    _fetch(root + f["path"], dest, f["bytes"], f["sha256"], log, timeout)
                    state = "downloaded"
                done += f["bytes"]
                print(f"file {idx} of {len(files)}, {done:,} of {total:,} bytes: {f['path']} {state}", file=log, flush=True)
            for fname, body in (("LICENSE.md", license_bytes), ("CHECKSUMS.sha256", checksums), ("manifest.json", manifest_bytes)):
                with open(os.path.join(folder, fname + ".part"), "wb") as out:
                    out.write(body)
                os.replace(os.path.join(folder, fname + ".part"), os.path.join(folder, fname))
            print(f"{name}: {len(files)} files, {total:,} bytes, in {folder}", file=log, flush=True)
            return folder
        except (_NetworkError, ValueError) as e:
            if i == len(tried) - 1:
                raise
            print(f"{e}; downloading from {tried[i + 1]} instead", file=log, flush=True)
