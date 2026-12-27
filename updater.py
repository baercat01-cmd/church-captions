"""Looks for new versions on GitHub. Nothing is installed until someone says so."""
import hashlib
import json
import re
import shutil
import ssl
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = "https://raw.githubusercontent.com/baercat01-cmd/church-captions/main/"
ALLOWED = re.compile(r"[a-z_]+\.py|icon\.ico")


def installed():
    try:
        return json.loads((HERE / "version.json").read_text())["version"]
    except (OSError, ValueError, KeyError):
        return 0


def trust():
    """Windows can lack a certificate until a browser fetches it, so add pip's own list."""
    c = ssl.create_default_context()
    try:
        from pip._vendor import certifi
        c.load_verify_locations(certifi.where())
    except Exception:
        pass
    return c


def get(name):
    req = urllib.request.Request(SOURCE + name, headers={"User-Agent": "ChurchCaptions"})
    with urllib.request.urlopen(req, timeout=20, context=trust()) as r:
        return r.read()


def newest():
    """The number of the version online."""
    return int(json.loads(get("version.json"))["version"])


def available():
    """The newer version's number, or None. Quiet when there is no internet."""
    try:
        n = newest()
        return n if n > installed() else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def update():
    """Install the newest version. Returns (changed, message)."""
    try:
        raw = get("version.json")
        info = json.loads(raw)
        if info["version"] <= installed():
            return False, f"You have the newest version ({installed()})."
        new = {}
        for name, digest in info["files"].items():
            if not ALLOWED.fullmatch(name):
                raise ValueError(f"unexpected file {name}")
            data = get(name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"{name} didn't download correctly. Try again in a few minutes")
            if name.endswith(".py"):
                compile(data, name, "exec")
            new[name] = data
    except urllib.error.HTTPError as e:
        return False, ("No updates have been published yet." if e.code == 404
                       else f"The update site answered with an error ({e.code}).")
    except (OSError, ValueError, KeyError, SyntaxError) as e:
        return False, f"Nothing was changed. Couldn't update: {e}"
    # Everything is downloaded and checked, so now swap it in, keeping the old files.
    old = HERE / "previous version"
    old.mkdir(exist_ok=True)
    for name in [*new, "version.json"]:
        if (HERE / name).exists():
            shutil.copy2(HERE / name, old / name)
    for name, data in [*new.items(), ("version.json", raw)]:
        part = HERE / (name + ".new")
        part.write_bytes(data)
        part.replace(HERE / name)
    return True, f"Updated to version {info['version']}. {info.get('notes', '')}".strip()
