"""For whoever maintains this: python release.py 5 "What changed"  then commit and push."""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["captions.py", "voices.py", "figures.py", "document.py", "singing.py",
         "look.py",
         "compare.py", "updater.py", "icon.ico", "install_whisper.py"]
(HERE / "version.json").write_text(json.dumps({
    "version": int(sys.argv[1]), "notes": sys.argv[2],
    "files": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in FILES},
}, indent=2) + "\n")
