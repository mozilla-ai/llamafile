"""Integration tests for agentfile's Hugging Face downloads (-hf).

A local server stands in for huggingface.co (MODEL_ENDPOINT): it answers the
two API calls llama.cpp makes (the repository's refs and its file tree) and
serves the files behind a redirect, with HEAD and Range, as the Hub does.
Every test starts from an empty cache (HF_HUB_CACHE under tmp_path).

The tests that answer a prompt serve AGENTFILE_MODEL. The tests about which
file is picked serve a few bytes that are not a model: they check what was
downloaded, and the run then fails to load it (exit 2).

Run from tests/integration, unsandboxed (they bind a loopback HTTP server):

  AGENTFILE_EXECUTABLE=$PWD/../../o/agentfile/agentfile \
  AGENTFILE_MODEL=~/ggufs/Qwen3.5-0.8B-Q8_0.gguf \
  uv run pytest tests/test_agentfile_hf.py -v

The test marked ``online`` downloads a 1 MiB model from huggingface.co
(deselect with ``-m "not online"``).
"""

import hashlib
import json
import os
import re
import select
import shutil
import socket
import subprocess
import threading
import zipfile
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

EXE = os.environ.get("AGENTFILE_EXECUTABLE")
MODEL = os.path.expanduser(os.environ.get("AGENTFILE_MODEL", ""))

pytestmark = pytest.mark.skipif(
    not EXE or not MODEL,
    reason="set AGENTFILE_EXECUTABLE and AGENTFILE_MODEL to run agentfile tests",
)

RUN_TIMEOUT = 300
COMMIT = "0123456789abcdef0123456789abcdef01234567"
TOKEN = "hf_" + "a1B2c3D4e5" * 4
NOT_A_MODEL = b"not a gguf model\n" * 64
PROMPT = "Reply with OK."

# The environment that picks the cache, the endpoint, a token or a proxy;
# each run sets its own.
HF_ENV = ("LLAMA_CACHE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME",
          "XDG_CACHE_HOME", "MODEL_ENDPOINT", "HF_ENDPOINT", "HF_TOKEN",
          "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")


def _repos() -> dict:
    """Repository id -> {path in the repository: bytes or a file to serve}.
    Q8_0 comes before Q4_K_M, so the default pick isn't simply the first."""
    return {
        "test/model-GGUF": {
            "README.md": b"# model\n",
            "model-Q4_K_M.gguf": Path(MODEL),
            "mmproj-model-F16.gguf": NOT_A_MODEL,
        },
        "test/pick-GGUF": {
            "README.md": b"# pick\n",
            "pick-Q8_0.gguf": NOT_A_MODEL,
            "pick-Q4_K_M.gguf": NOT_A_MODEL,
            "extra/pick-IQ2_XS.gguf": NOT_A_MODEL,
            "mmproj-pick-F16.gguf": NOT_A_MODEL,
        },
        "test/split-GGUF": {
            "split-Q4_K_M-00001-of-00002.gguf": NOT_A_MODEL,
            "split-Q4_K_M-00002-of-00002.gguf": NOT_A_MODEL,
        },
        "test/gated-GGUF": {
            "gated-Q4_K_M.gguf": NOT_A_MODEL,
        },
        "test/nolength-GGUF": {
            "nolength-Q4_K_M.gguf": NOT_A_MODEL * 2048,
        },
        "test/preset": {
            "preset.ini": b"[*]\n",
            "preset-Q4_K_M.gguf": NOT_A_MODEL,
        },
    }


GATED = {"test/gated-GGUF"}
# Served without Content-Length, as a chunked or streamed body would be.
NO_LENGTH = {"test/nolength-GGUF"}


def _oid(path: str, n: int) -> str:
    return hashlib.sha256(path.encode()).hexdigest()[:n]


def _size(data) -> int:
    return data.stat().st_size if isinstance(data, Path) else len(data)


@dataclass
class Hub:
    url: str
    repos: dict
    # (method, path, Authorization header) of every request
    requests: list = field(default_factory=list)

    def downloads(self) -> list:
        return downloads(self.requests)


def downloads(requests) -> list:
    """Repository paths of the files fetched with GET."""
    out = []
    for method, path, _ in requests:
        m = re.match(r"/cdn/[^/]+/[^/]+/(.+)$", path)
        if method == "GET" and m:
            out.append(m.group(1))
    return out


def _make_handler(hub: Hub):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def _json(self, code: int, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def _repo(self, owner: str, name: str):
            """The repository's files, or None once an error is sent."""
            repo = f"{owner}/{name}"
            if repo not in hub.repos:
                self._json(404, {"error": "Repository not found"})
                return None
            if repo in GATED and \
                    self.headers.get("Authorization") != f"Bearer {TOKEN}":
                self._json(401, {"error": f"Access to model {repo} is restricted."})
                return None
            return hub.repos[repo]

        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            hub.requests.append((self.command, self.path,
                                 self.headers.get("Authorization")))
            path = self.path.split("?")[0]
            if m := re.fullmatch(r"/api/models/([^/]+)/([^/]+)/refs", path):
                if self._repo(*m.groups()) is not None:
                    self._json(200, {"branches": [{"name": "main", "ref": "refs/heads/main",
                                                   "targetCommit": COMMIT}],
                                     "converts": [], "tags": []})
            elif m := re.fullmatch(r"/api/models/([^/]+)/([^/]+)/tree/(\w+)", path):
                files = self._repo(m.group(1), m.group(2))
                if files is not None:
                    tree = []
                    for p, data in files.items():
                        entry = {"type": "file", "oid": _oid(p, 40), "size": _size(data),
                                 "path": p}
                        if p.endswith(".gguf"):
                            entry["lfs"] = {"oid": _oid(p, 64), "size": _size(data),
                                            "pointerSize": 134}
                        tree.append(entry)
                    self._json(200, tree)
            elif m := re.fullmatch(r"/([^/]+)/([^/]+)/resolve/(\w+)/(.+)", path):
                # The Hub sends file contents from another host.
                if self._repo(m.group(1), m.group(2)) is not None:
                    self.send_response(302)
                    self.send_header("Location", f"{hub.url}/cdn/{m.group(1)}/"
                                                 f"{m.group(2)}/{m.group(4)}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
            elif m := re.fullmatch(r"/cdn/([^/]+)/([^/]+)/(.+)", path):
                repo = f"{m.group(1)}/{m.group(2)}"
                self._file(hub.repos[repo][m.group(3)], m.group(3), repo in NO_LENGTH)
            else:
                self._json(404, {"error": "not found"})

        def _file(self, data, path: str, no_length: bool):
            size = _size(data)
            start = 0
            if no_length:
                # The body ends where the connection does.
                self.send_response(200)
                self.send_header("Connection", "close")
                self.close_connection = True
            elif r := re.fullmatch(r"bytes=(\d+)-", self.headers.get("Range", "")):
                start = int(r.group(1))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
            else:
                self.send_response(200)
            if not no_length:
                self.send_header("Content-Length", str(size - start))
                self.send_header("Accept-Ranges", "bytes")
            self.send_header("ETag", f'"{_oid(path, 64)}"')
            self.end_headers()
            if self.command == "HEAD":
                return
            try:
                if isinstance(data, Path):
                    with data.open("rb") as f:
                        f.seek(start)
                        shutil.copyfileobj(f, self.wfile, 1 << 20)
                else:
                    self.wfile.write(data[start:])
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


@pytest.fixture(scope="module")
def hub():
    h = Hub(url="", repos=_repos())
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(h))
    h.url = f"http://127.0.0.1:{srv.server_address[1]}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield h
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def fresh(hub):
    """The hub with no requests recorded yet."""
    hub.requests.clear()
    return hub


def closed_port_url() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


def agentfile_cmd(args, exe: str | None = None) -> list:
    # APE binaries need a shell launcher on macOS (kernel rejects the format).
    return [*(["sh"] if os.name != "nt" else []), exe or EXE, *args]


def agentfile_env(cache: Path, endpoint: str | None, env=None) -> dict:
    """`cache` as the Hugging Face cache, `endpoint` as the Hub (None:
    huggingface.co)."""
    full_env = {k: v for k, v in os.environ.items() if k not in HF_ENV}
    full_env["HF_HUB_CACHE"] = str(cache)
    if endpoint:
        full_env["MODEL_ENDPOINT"] = endpoint
    else:
        # The online test keeps the user's proxy.
        full_env.update({k: os.environ[k] for k in HF_ENV
                         if k.lower().endswith("_proxy") and k in os.environ})
    full_env.update(env or {})
    return full_env


def run_agentfile(args, cache: Path, endpoint: str | None, env=None,
                  exe: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(agentfile_cmd(args, exe), capture_output=True, text=True,
                          stdin=subprocess.DEVNULL, cwd=cache.parent,
                          env=agentfile_env(cache, endpoint, env), timeout=RUN_TIMEOUT)


def _dump(proc: subprocess.CompletedProcess, hub: Hub | None = None) -> str:
    out = (f"\n--- exit {proc.returncode}\n--- stdout:\n{proc.stdout[-2000:]}"
           f"\n--- stderr:\n{proc.stderr[-4000:]}")
    if hub is not None:
        out += "\n--- requests:\n" + "\n".join(f"{m} {p}" for m, p, _ in hub.requests)
    return out


def cosmo_path(path) -> str:
    """`path` as agentfile prints it: on Windows, Cosmopolitan names
    C:\\dir\\file /C/dir/file."""
    path = str(path)
    if os.name == "nt" and re.match(r"[A-Za-z]:[\\/]", path):
        return "/" + path[0] + path[2:].replace("\\", "/")
    return path


def snapshot(cache: Path, repo: str) -> Path:
    return cache / f"models--{repo.replace('/', '--')}" / "snapshots" / COMMIT


# --- a model that answers -----------------------------------------------------

@pytest.fixture(scope="module")
def cached_model(hub, tmp_path_factory):
    """A cache holding test/model-GGUF, from a first run that downloaded it
    and answered. Returns (cache, that run, its requests, its session)."""
    cache = tmp_path_factory.mktemp("cached") / "hub"
    hub.requests.clear()
    session = cache.parent / "session.jsonl"
    proc = run_agentfile(["-hf", "test/model-GGUF", "-p", PROMPT,
                          "--session", str(session)], cache, hub.url)
    return cache, proc, list(hub.requests), session


def test_download_then_answer(cached_model, hub):
    cache, proc, requests, session = cached_model
    fetched = downloads(requests)
    assert proc.returncode == 0, _dump(proc)
    assert proc.stdout.strip(), _dump(proc)
    # The model file only: agent.cpp is text-only, so no mmproj.
    assert fetched == ["model-Q4_K_M.gguf"], _dump(proc)
    assert "[download: model-Q4_K_M.gguf, " in proc.stderr, _dump(proc)
    gguf = snapshot(cache, "test/model-GGUF") / "model-Q4_K_M.gguf"
    assert gguf.is_file() and gguf.stat().st_size == Path(MODEL).stat().st_size
    assert (cache / "models--test--model-GGUF" / "refs" / "main").read_text() == COMMIT
    # Records name the model by its file, as with -m.
    entries = [json.loads(line) for line in session.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    models = {e["message"].get("model") for e in entries
              if e.get("type") == "message" and e["message"].get("role") == "assistant"}
    assert models == {"model-Q4_K_M.gguf"}, entries


def test_cached_model_is_not_downloaded_again(cached_model, fresh):
    cache = cached_model[0]
    proc = run_agentfile(["-hf", "test/model-GGUF", "-p", PROMPT], cache, fresh.url)
    assert proc.returncode == 0, _dump(proc, fresh)
    # The listing is asked for again (main may have moved), the file is not.
    assert fresh.requests, _dump(proc, fresh)
    assert fresh.downloads() == [], _dump(proc, fresh)
    assert not any(m == "HEAD" for m, _, _ in fresh.requests), _dump(proc, fresh)
    assert "[download:" not in proc.stderr, _dump(proc, fresh)


def test_offline_makes_no_request(cached_model, fresh):
    cache = cached_model[0]
    proc = run_agentfile(["-hf", "test/model-GGUF", "-p", PROMPT, "--offline"],
                         cache, fresh.url)
    assert proc.returncode == 0, _dump(proc, fresh)
    assert fresh.requests == [], _dump(proc, fresh)


def test_unreachable_hub_falls_back_to_cache(cached_model):
    cache = cached_model[0]
    proc = run_agentfile(["-hf", "test/model-GGUF", "-p", PROMPT], cache,
                         closed_port_url())
    assert proc.returncode == 0, _dump(proc)
    assert proc.stdout.strip(), _dump(proc)


def test_verbose_shows_cached_model_path(cached_model, fresh):
    cache = cached_model[0]
    proc = run_agentfile(["-hf", "test/model-GGUF", "-p", PROMPT, "--offline", "-v"],
                         cache, fresh.url)
    assert proc.returncode == 0, _dump(proc)
    gguf = snapshot(cache, "test/model-GGUF") / "model-Q4_K_M.gguf"
    assert f"[model: {cosmo_path(gguf)}]" in proc.stderr, _dump(proc)


# --- which file -----------------------------------------------------------------

@pytest.mark.parametrize("args,wanted", [
    (["-hf", "test/pick-GGUF"], "pick-Q4_K_M.gguf"),
    (["-hf", "test/pick-GGUF:q8_0"], "pick-Q8_0.gguf"),
    (["-hf", "test/pick-GGUF:Q8_0", "-hff", "extra/pick-IQ2_XS.gguf"],
     "extra/pick-IQ2_XS.gguf"),
], ids=["default-quant", "quant-tag", "hf-file"])
def test_picks_the_file(fresh, tmp_path, args, wanted):
    cache = tmp_path / "hub"
    proc = run_agentfile([*args, "-p", PROMPT], cache, fresh.url)
    assert fresh.downloads() == [wanted], _dump(proc, fresh)
    assert (snapshot(cache, "test/pick-GGUF") / wanted).read_bytes() == NOT_A_MODEL
    # What was picked isn't a model: the load is what fails.
    assert proc.returncode == 2, _dump(proc, fresh)
    assert "unable to load model" in proc.stderr, _dump(proc, fresh)


def test_split_model_is_downloaded_whole(fresh, tmp_path):
    cache = tmp_path / "hub"
    proc = run_agentfile(["-hf", "test/split-GGUF", "-p", PROMPT], cache, fresh.url)
    parts = [f"split-Q4_K_M-0000{i}-of-00002.gguf" for i in (1, 2)]
    assert sorted(fresh.downloads()) == parts, _dump(proc, fresh)
    assert all((snapshot(cache, "test/split-GGUF") / p).is_file() for p in parts)
    # The first part is the one loaded.
    assert "unable to load model from '" in proc.stderr and parts[0] in proc.stderr, \
        _dump(proc, fresh)


SPLIT_PART_2 = "split-Q4_K_M-00002-of-00002.gguf"


def damaged_split_cache(cache: Path, endpoint: str, damage: str) -> Path:
    """Downloads test/split-GGUF, then takes away its second part, as a
    download that never finished would ("unfinished": the snapshot entry
    and the file it links to), or only the file the entry links to
    ("blob"). Returns the second part's snapshot entry."""
    run_agentfile(["-hf", "test/split-GGUF", "-p", PROMPT], cache, endpoint)
    part = snapshot(cache, "test/split-GGUF") / SPLIT_PART_2
    if part.is_symlink():
        part.resolve().unlink()
    elif damage == "blob":
        pytest.skip("the cache holds copies, not links")
    if damage == "unfinished":
        part.unlink()
    return part


# A model the cache holds only part of can't load: that stops the run before
# the record files.
@pytest.mark.parametrize("damage,hub_state", [
    ("unfinished", "offline"), ("blob", "offline"),
    ("unfinished", "unreachable"), ("blob", "unreachable")])
def test_part_of_split_model_in_cache(fresh, tmp_path, damage, hub_state):
    cache = tmp_path / "hub"
    damaged_split_cache(cache, fresh.url, damage)
    session = tmp_path / "session.jsonl"
    args = ["-hf", "test/split-GGUF", "-p", PROMPT, "--session", str(session)]
    if hub_state == "offline":
        proc = run_agentfile([*args, "--offline"], cache, fresh.url)
        wanted = f"{SPLIT_PART_2}: not in the Hugging Face cache"
    else:
        proc = run_agentfile(args, cache, closed_port_url())
        wanted = f"found no {SPLIT_PART_2}"
    assert proc.returncode == 3, _dump(proc)
    assert wanted in proc.stderr, _dump(proc)
    assert not session.exists()


# Online, the missing part is downloaded again.
@pytest.mark.parametrize("damage", ["unfinished", "blob"])
def test_missing_part_is_downloaded_again(fresh, tmp_path, damage):
    cache = tmp_path / "hub"
    part = damaged_split_cache(cache, fresh.url, damage)
    fresh.requests.clear()
    proc = run_agentfile(["-hf", "test/split-GGUF", "-p", PROMPT], cache, fresh.url)
    assert fresh.downloads() == [SPLIT_PART_2], _dump(proc, fresh)
    assert part.is_file(), _dump(proc, fresh)


@pytest.mark.parametrize("args", [
    ["-hf", "test/pick-GGUF:Q5_K_S"],
    ["-hf", "test/pick-GGUF", "-hff", "missing.gguf"],
    ["-hf", "test/missing-GGUF"],
], ids=["missing-quant", "missing-file", "missing-repo"])
def test_nothing_to_pick_fails_before_download(fresh, tmp_path, args):
    proc = run_agentfile([*args, "-p", PROMPT], tmp_path / "hub", fresh.url)
    assert proc.returncode == 3, _dump(proc, fresh)
    assert f"-hf {args[1]}: found no model file to load" in proc.stderr, _dump(proc, fresh)
    assert fresh.downloads() == [], _dump(proc, fresh)


def test_preset_repository_is_refused(fresh, tmp_path):
    proc = run_agentfile(["-hf", "test/preset", "-p", PROMPT], tmp_path / "hub", fresh.url)
    assert proc.returncode == 3, _dump(proc, fresh)
    assert "preset repository" in proc.stderr, _dump(proc, fresh)
    assert fresh.downloads() == [], _dump(proc, fresh)


# --- tokens -----------------------------------------------------------------------

def test_gated_repository_without_token(fresh, tmp_path):
    proc = run_agentfile(["-hf", "test/gated-GGUF", "-p", PROMPT], tmp_path / "hub",
                         fresh.url)
    assert proc.returncode == 3, _dump(proc, fresh)
    assert "401" in proc.stderr, _dump(proc, fresh)
    assert fresh.downloads() == [], _dump(proc, fresh)


@pytest.mark.parametrize("how", ["flag", "env"])
def test_token_opens_gated_repository(fresh, tmp_path, how):
    args = ["-hf", "test/gated-GGUF", "-p", PROMPT]
    env = {}
    if how == "flag":
        args += ["-hft", TOKEN]
    else:
        env["HF_TOKEN"] = TOKEN
    proc = run_agentfile(args, tmp_path / "hub", fresh.url, env=env)
    assert fresh.downloads() == ["gated-Q4_K_M.gguf"], _dump(proc, fresh)
    api = [auth for _, p, auth in fresh.requests if p.startswith("/api/")]
    assert api and all(a == f"Bearer {TOKEN}" for a in api), _dump(proc, fresh)
    assert proc.returncode == 2, _dump(proc, fresh)


# --- offline, flags, order ------------------------------------------------------

def test_offline_with_repository_but_not_the_file(cached_model, fresh):
    proc = run_agentfile(["-hf", "test/model-GGUF:Q8_0", "-p", PROMPT, "--offline"],
                         cached_model[0], fresh.url)
    assert proc.returncode == 3, _dump(proc, fresh)
    assert "has the repository but not the file to load" in proc.stderr, \
        _dump(proc, fresh)
    assert fresh.requests == [], _dump(proc, fresh)


def test_offline_with_empty_cache(fresh, tmp_path):
    cache = tmp_path / "hub"
    proc = run_agentfile(["-hf", "test/pick-GGUF", "-p", PROMPT, "--offline"], cache,
                         fresh.url)
    assert proc.returncode == 3, _dump(proc, fresh)
    assert "--offline does not download" in proc.stderr, _dump(proc, fresh)
    assert fresh.requests == [], _dump(proc, fresh)


def test_no_offline_undoes_offline(fresh, tmp_path):
    proc = run_agentfile(["-hf", "test/pick-GGUF", "-p", PROMPT, "--offline",
                          "--no-offline"], tmp_path / "hub", fresh.url)
    assert fresh.downloads() == ["pick-Q4_K_M.gguf"], _dump(proc, fresh)


# -m and -hf replace each other, whichever comes later.
def test_later_m_replaces_hf(fresh, tmp_path):
    missing = tmp_path / "missing.gguf"
    proc = run_agentfile(["-hf", "test/pick-GGUF", "-hff", "extra/pick-IQ2_XS.gguf",
                          "-m", str(missing), "-p", PROMPT], tmp_path / "hub", fresh.url)
    assert proc.returncode == 2, _dump(proc, fresh)
    assert f"unable to load model from '{cosmo_path(missing)}'" in proc.stderr, \
        _dump(proc, fresh)
    assert fresh.requests == [], _dump(proc, fresh)


def test_later_hf_replaces_m(fresh, tmp_path):
    proc = run_agentfile(["-m", str(tmp_path / "missing.gguf"), "-hf", "test/pick-GGUF",
                          "-p", PROMPT], tmp_path / "hub", fresh.url)
    assert fresh.downloads() == ["pick-Q4_K_M.gguf"], _dump(proc, fresh)


def test_hf_file_needs_hf_repo(fresh, tmp_path):
    proc = run_agentfile(["-m", MODEL, "-hff", "pick-Q8_0.gguf", "-p", PROMPT],
                         tmp_path / "hub", fresh.url)
    assert proc.returncode == 1, _dump(proc, fresh)
    assert "-hff needs -hf" in proc.stderr, _dump(proc, fresh)
    assert fresh.requests == [], _dump(proc, fresh)


@pytest.mark.parametrize("flag", ["--session", "--trace"])
def test_unwritable_record_path_fails_before_download(fresh, tmp_path, flag):
    path = str(tmp_path / "missing-dir" / "out.jsonl")
    proc = run_agentfile(["-hf", "test/pick-GGUF", "-p", PROMPT, flag, path],
                         tmp_path / "hub", fresh.url)
    assert proc.returncode == 3, _dump(proc, fresh)
    assert f"{flag}: cannot open {cosmo_path(path)}" in proc.stderr, _dump(proc, fresh)
    assert fresh.downloads() == [], _dump(proc, fresh)


# --- packaged agents ----------------------------------------------------------

def packaged_agent(tmp_path: Path, args) -> str:
    """A copy of agentfile with `args` as its /zip/.args. cosmo_args splits
    .args like a shell, so each argument but "..." is single-quoted (a
    Windows path keeps its backslashes)."""
    assert not any("'" in a for a in args)
    agent = tmp_path / ("agent.exe" if os.name == "nt" else "agent")
    shutil.copyfile(EXE, agent)
    agent.chmod(0o755)
    with zipfile.ZipFile(agent, "a") as z:
        z.writestr(".args", "".join(a + "\n" if a == "..." else f"'{a}'\n" for a in args))
    return str(agent)


AGENTS_MODEL = ["-hf", "test/pick-GGUF", "-hff", "extra/pick-IQ2_XS.gguf"]


# A packaged agent's model is a default. A model on the command line
# replaces it as a whole, its -hff included, with the flags in any order.
@pytest.mark.parametrize("args,wanted", [
    ([], "extra/pick-IQ2_XS.gguf"),
    (["-hf", "test/pick-GGUF:Q8_0"], "pick-Q8_0.gguf"),
    (["-hff", "pick-Q8_0.gguf", "-hf", "test/pick-GGUF"], "pick-Q8_0.gguf"),
], ids=["agents", "hf", "hf-file-first"])
def test_model_on_command_line_replaces_agents(fresh, tmp_path, args, wanted):
    agent = packaged_agent(tmp_path, AGENTS_MODEL)
    proc = run_agentfile([*args, "-p", PROMPT], tmp_path / "hub", fresh.url, exe=agent)
    assert fresh.downloads() == [wanted], _dump(proc, fresh)


def test_local_model_replaces_agents(fresh, tmp_path):
    agent = packaged_agent(tmp_path, AGENTS_MODEL)
    proc = run_agentfile(["-m", MODEL, "-p", PROMPT], tmp_path / "hub", fresh.url,
                         exe=agent)
    assert proc.returncode == 0, _dump(proc, fresh)
    assert fresh.requests == [], _dump(proc, fresh)


def test_hf_file_alone_does_not_keep_agents_repository(fresh, tmp_path):
    agent = packaged_agent(tmp_path, AGENTS_MODEL)
    proc = run_agentfile(["-hff", "pick-Q8_0.gguf", "-p", PROMPT], tmp_path / "hub",
                         fresh.url, exe=agent)
    assert proc.returncode == 1, _dump(proc, fresh)
    assert ("replaces this agent's (-hf test/pick-GGUF -hff extra/pick-IQ2_XS.gguf)"
            in proc.stderr), _dump(proc, fresh)
    assert fresh.requests == [], _dump(proc, fresh)


# An empty model or file name is an error, not a way back to the agent's.
@pytest.mark.parametrize("flag", ["-m", "-hf", "-hff"])
def test_empty_model_name_is_refused(fresh, tmp_path, flag):
    agent = packaged_agent(tmp_path, AGENTS_MODEL)
    proc = run_agentfile([flag, "", "-p", PROMPT], tmp_path / "hub", fresh.url, exe=agent)
    assert proc.returncode == 1, _dump(proc, fresh)
    assert f"{flag}: empty value" in proc.stderr, _dump(proc, fresh)
    assert fresh.requests == [], _dump(proc, fresh)


# What follows "..." in .args wins over the user's flags, and the user is
# told, even with --quiet.
def test_locked_model_wins_and_says_so(fresh, tmp_path):
    agent = packaged_agent(tmp_path, ["...", "-hf", "test/pick-GGUF"])
    proc = run_agentfile(["-m", MODEL, "-p", PROMPT, "--quiet"], tmp_path / "hub",
                         fresh.url, exe=agent)
    assert fresh.downloads() == ["pick-Q4_K_M.gguf"], _dump(proc, fresh)
    assert (f"agentfile: this agent always uses -hf test/pick-GGUF; your -m "
            f"{cosmo_path(MODEL)} is ignored") in proc.stderr, _dump(proc, fresh)


# A fixed token is reported too, without either value.
def test_locked_token_says_so_without_the_tokens(fresh, tmp_path):
    mine = "hf_" + "Z9y8X7w6V5" * 4
    agent = packaged_agent(tmp_path, ["...", "-hft", TOKEN])
    proc = run_agentfile(["-hf", "test/pick-GGUF", "-hft", mine, "-p", PROMPT],
                         tmp_path / "hub", fresh.url, exe=agent)
    assert "this agent always uses its own Hugging Face token" in proc.stderr, \
        _dump(proc, fresh)
    assert TOKEN not in proc.stderr and mine not in proc.stderr, _dump(proc, fresh)


# A packaged agent can't turn the confirmations of destructive tools off.
@pytest.mark.parametrize("lines", [["--yes"], ["...", "--yes"]], ids=["default", "locked"])
def test_agent_cannot_bring_yes(fresh, tmp_path, lines):
    agent = packaged_agent(tmp_path, ["-m", MODEL, *lines])
    proc = run_agentfile(["-p", PROMPT], tmp_path / "hub", fresh.url, exe=agent)
    assert proc.returncode == 1, _dump(proc, fresh)
    assert "--yes in this agent's .args" in proc.stderr, _dump(proc, fresh)


# agentfile finds the user's arguments with a marker. A copy of it in .args
# would move that boundary, and let the agent's --yes pass for the user's.
def test_agent_with_the_marker_in_args_is_refused(fresh, tmp_path):
    marker = "\x01agentfile: user arguments\x01"
    agent = packaged_agent(tmp_path, ["-m", MODEL, "...", "--yes", "-s", marker])
    proc = run_agentfile(["-p", PROMPT, "--quiet"], tmp_path / "hub", fresh.url, exe=agent)
    assert proc.returncode == 1, _dump(proc, fresh)
    assert "own argument marker" in proc.stderr, _dump(proc, fresh)


def test_user_yes_in_packaged_agent(fresh, tmp_path):
    agent = packaged_agent(tmp_path, ["-m", MODEL])
    proc = run_agentfile(["-p", PROMPT, "--yes"], tmp_path / "hub", fresh.url, exe=agent)
    assert proc.returncode == 0, _dump(proc, fresh)


# --- progress -------------------------------------------------------------------

# llama.cpp draws its bar on stdout, and only on a terminal; with the answer
# piped, the progress goes to stderr: here one line per file, as stderr is
# not a terminal either.
def test_download_progress_on_stderr(fresh, tmp_path):
    proc = run_agentfile(["-hf", "test/pick-GGUF", "-p", PROMPT], tmp_path / "hub", fresh.url)
    assert "[download: pick-Q4_K_M.gguf, 2 KiB]\n" in proc.stderr, _dump(proc, fresh)
    assert "[download" not in proc.stdout, _dump(proc, fresh)


def test_quiet_hides_download_progress(fresh, tmp_path):
    proc = run_agentfile(["-hf", "test/pick-GGUF", "-p", PROMPT, "--quiet"], tmp_path / "hub",
                         fresh.url)
    assert fresh.downloads() == ["pick-Q4_K_M.gguf"], _dump(proc, fresh)
    assert "[download" not in proc.stderr, _dump(proc, fresh)


def run_on_terminal(args, cache: Path, endpoint: str, stream: str = "stderr") -> tuple:
    """Runs agentfile with `stream` ("stdout" or "stderr") on a
    pseudo-terminal and the other piped. Returns (terminal text, piped
    text)."""
    import pty
    master, slave = pty.openpty()
    proc = subprocess.Popen(agentfile_cmd(args), stdin=subprocess.DEVNULL,
                            stdout=slave if stream == "stdout" else subprocess.PIPE,
                            stderr=slave if stream == "stderr" else subprocess.PIPE,
                            cwd=cache.parent,
                            env=agentfile_env(cache, endpoint, {"NO_COLOR": "1"}))
    os.close(slave)
    terminal = b""
    try:
        while select.select([master], [], [], RUN_TIMEOUT)[0]:
            try:
                chunk = os.read(master, 65536)
            except OSError:  # EIO: the child closed the terminal
                break
            if not chunk:
                break
            terminal += chunk
        piped = proc.communicate(timeout=RUN_TIMEOUT)[1 if stream == "stdout" else 0]
    finally:
        proc.kill()  # nothing to do once it has exited
        proc.wait()
        os.close(master)
    return terminal.decode(errors="replace"), piped.decode(errors="replace")


# On a terminal, the line is redrawn in place and ended once the download is.
@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX pseudo-terminal")
def test_download_progress_redrawn_on_terminal(fresh, tmp_path):
    text, stdout = run_on_terminal(["-hf", "test/pick-GGUF", "-p", PROMPT],
                                   tmp_path / "hub", fresh.url)
    assert "\r[download: pick-Q4_K_M.gguf 100% of 2 KiB]\x1b[K\r\n" in text, text
    assert "[download" not in stdout, stdout


# Without a size, the line shows the bytes so far as they grow.
@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX pseudo-terminal")
def test_download_progress_of_unknown_size(fresh, tmp_path):
    text, _ = run_on_terminal(["-hf", "test/nolength-GGUF", "-p", PROMPT],
                              tmp_path / "hub", fresh.url)
    assert fresh.downloads() == ["nolength-Q4_K_M.gguf"], text
    shown = re.findall(r"\[download: nolength-Q4_K_M\.gguf (\d+ [KM]iB)\]", text)
    assert shown and shown[-1] == "2 MiB", text
    assert len(set(shown)) > 2, shown


# With the answer on a terminal, the bar is llama.cpp's, on stdout; --quiet
# turns it off as well.
@pytest.mark.skipif(os.name == "nt", reason="needs a POSIX pseudo-terminal")
@pytest.mark.parametrize("quiet", [False, True])
def test_download_bar_with_answer_on_terminal(fresh, tmp_path, quiet):
    args = ["-hf", "test/pick-GGUF", "-p", PROMPT, *(["--quiet"] if quiet else [])]
    text, stderr = run_on_terminal(args, tmp_path / "hub", fresh.url, "stdout")
    assert fresh.downloads() == ["pick-Q4_K_M.gguf"], text
    assert ("Downloading pick-Q4_K_M.gguf" in text) != quiet, text
    assert "[download" not in stderr, stderr


# --- online ---------------------------------------------------------------------

# The real Hub: HTTPS, and the redirect to the storage host.
@pytest.mark.online
def test_download_from_hugging_face(tmp_path):
    cache = tmp_path / "hub"
    proc = run_agentfile(["-hf", "ggml-org/models", "-hff", "tinyllamas/stories260K.gguf",
                          "-p", PROMPT], cache, None)
    ggufs = list((cache / "models--ggml-org--models" / "snapshots").glob(
        "*/tinyllamas/stories260K.gguf"))
    assert len(ggufs) == 1, _dump(proc)
    assert ggufs[0].read_bytes()[:4] == b"GGUF", _dump(proc)
    # stories260K is too small to answer: it writes until its context is
    # full (exit 2). The download is what this test is about, and the load.
    assert proc.returncode in (0, 2), _dump(proc)
    assert "unable to load model" not in proc.stderr, _dump(proc)
