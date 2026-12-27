"""Church Captions installer. Double-click this once, with the internet on."""
import hashlib
import os
import shutil
import ssl
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "ChurchCaptions"
BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
NAME = "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"
PARAKEET = ("asr-models/" + NAME + ".tar.bz2", 482423982,
            "32138e576b4f074155bb3c51f3a7c242c741948b5fce2c6e670cfbf43ccd4775")
VAD = ("asr-models/silero_vad.onnx", 643854,
       "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6")
PACKAGES = ["sherpa-onnx==2.0.4", "sounddevice==0.5.6", "soundfile==0.14.0", "numpy>=2,<3"]
WANTED = ["encoder.int8.onnx", "encoder.int8.weights", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"]
# Hears when the speaker changes. The same file is named in voices.py.
VOICES = ("speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx", 26530589,
          "ce2c5db3fb2c438f1d58de35577c951bc27ea0d41ef74968de4a480a1a59e39b")
WINDOWS = sys.platform == "win32"
PY_LINK = "https://www.python.org/ftp/python/3.13.17/python-3.13.17-amd64.exe"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def trust():
    """Windows can lack a certificate until a browser fetches it, so add pip's own list."""
    c = ssl.create_default_context()
    try:
        from pip._vendor import certifi
        c.load_verify_locations(certifi.where())
    except Exception:
        pass
    return c


def download(item, folder):
    """Download with resume, so a dropped connection doesn't start over."""
    name, size, digest = item
    dest = folder / name.rsplit("/", 1)[-1]
    part = dest.with_name(dest.name + ".part")
    if dest.exists() and sha(dest) == digest:
        return dest
    for attempt in range(1, 31):
        have = part.stat().st_size if part.exists() else 0
        if have < size:
            try:
                req = urllib.request.Request(BASE + name, headers={
                    "User-Agent": "ChurchCaptions", "Range": f"bytes={have}-"})
                with urllib.request.urlopen(req, timeout=30, context=trust()) as r:
                    resume = have and r.status == 206
                    have = have if resume else 0
                    with open(part, "ab" if resume else "wb") as f:
                        while b := r.read(1 << 18):
                            f.write(b)
                            have += len(b)
                            print(f"\r   {have / 1e6:6.0f} of {size / 1e6:.0f} MB", end="")
                print()
            except urllib.error.HTTPError as e:
                if e.code in (404, 410, 416):
                    raise RuntimeError(f"{dest.name} was changed or removed online, so this "
                                       "installer is out of date. Get the newest one.") from e
                print(f"\n   Connection problem ({e}). Trying again...")
                time.sleep(min(attempt * 2, 20))
                continue
            except OSError as e:
                print(f"\n   Connection problem ({e}). Trying again...")
                time.sleep(min(attempt * 2, 20))
                continue
        if part.stat().st_size < size:
            continue
        if sha(part) == digest:
            part.replace(dest)
            return dest
        print("   The download was damaged. Starting it over...")
        part.unlink()
    raise RuntimeError("The download kept failing. Check the internet and run this again.")


def main():
    print("Church Captions installer\n")
    env = APP / "env"
    py = env / ("Scripts/python.exe" if WINDOWS else "bin/python")
    # Updating an existing install works no matter which Python opened this file.
    update = (APP / "model" / "done.txt").exists() and py.exists() and subprocess.run(
        [str(py), "-c", "import sherpa_onnx"], capture_output=True).returncode == 0
    if not update and not ((3, 12) <= sys.version_info[:2] <= (3, 13)) or sys.maxsize < 2**32:
        raise RuntimeError(
            f"This needs 64-bit Python 3.13. This PC is using {sys.version.split()[0]}.\n"
            f"Install it from:\n{PY_LINK}\n"
            "Then click the address bar of this folder, type  py -3.13 install.py  and press Enter.")
    if not (HERE / "captions.py").exists():
        raise RuntimeError("captions.py is missing. Right-click the zip, choose "
                           "Extract All, and run install.py from the extracted folder.")
    model = APP / "model"
    model.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(APP).free < 2.5e9:
        raise RuntimeError("This needs about 2.5 GB of free disk space.")

    print("1 of 5  Setting up Python...")
    if not update:
        subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)

    print("2 of 5  Installing the speech and audio parts...")
    subprocess.run([str(py), "-m", "pip", "install", "--disable-pip-version-check",
                    "--retries", "10", "--only-binary", ":all:", "-q", *PACKAGES], check=True)

    print("3 of 5  Downloading Parakeet...")
    download(VAD, model)
    if not (model / "voices.onnx").exists():
        download(VOICES, model).replace(model / "voices.onnx")
    if not (model / "done.txt").exists():
        archive = download(PARAKEET, APP)
        print("   Unpacking (this takes a few minutes)...")
        with tarfile.open(archive) as t:
            for m in t:
                base = m.name.rsplit("/", 1)[-1]
                if m.isfile() and (base in WANTED or base == "0.wav"):
                    with t.extractfile(m) as src, open(model / base, "wb") as out:
                        shutil.copyfileobj(src, out, 1 << 20)
        missing = [w for w in WANTED if not (model / w).exists()]
        if missing:
            raise RuntimeError(f"Parakeet is missing files: {missing}")
        (model / "done.txt").write_text("ok")
        archive.unlink()

    print("4 of 5  Installing the caption program...")
    for name in ("captions.py", "voices.py", "figures.py", "document.py", "singing.py", "look.py", "compare.py", "updater.py", "icon.ico", "version.json"):
        shutil.copy2(HERE / name, APP / name)
    for f in (HERE / "models").glob("singing.*"):
        shutil.copy2(f, model / f.name)
    if not (APP / "word fixes.txt").exists():
        shutil.copy2(HERE / "word fixes.txt", APP / "word fixes.txt")
    if WINDOWS:
        ps = ("$s=New-Object -ComObject WScript.Shell;"
              "$d=[Environment]::GetFolderPath('Desktop');"
              "$l=$s.CreateShortcut((Join-Path $d 'Church Captions.lnk'));"
              "$l.TargetPath=$env:CC_PY;$l.Arguments='\"'+$env:CC_APP+'\"';"
              "$l.WorkingDirectory=$env:CC_DIR;$l.IconLocation=$env:CC_DIR+'\\icon.ico';$l.Save()")
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True,
                       env={**os.environ, "CC_PY": str(env / "Scripts" / "pythonw.exe"),
                            "CC_APP": str(APP / "captions.py"), "CC_DIR": str(APP)})

    print("5 of 5  Testing Parakeet on this PC...")
    code = ("import time,soundfile as sf,captions as c\n"
            "e=c.Engine(lambda *a:None)\n"
            "x,r=sf.read(c.MODEL/'0.wav',dtype='float32')\n"
            "e.decode(x);t=e.decode(x).text\n"
            "assert t.strip()\n"
            "print('   It heard:',t)\n"
            "s=len(x)/r/e.cost\n"
            "print(f'   Speed: {s:.0f}x faster than talking.',"
            "'Good.' if s>=6 else 'This PC may be too slow for live captions.')\n"
            "import sounddevice\n")
    subprocess.run([str(py), "-c", code], check=True, cwd=APP)
    print("\nDONE. Open 'Church Captions' from the desktop. It no longer needs the internet.")


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        print("\nINSTALL DID NOT FINISH\n")
        if isinstance(e, RuntimeError):
            print(e)
        else:
            traceback.print_exc()
        print("\nTake a photo of this window. It is safe to run install.py again;")
        print("it picks up where the download left off.")
    if sys.stdin and sys.stdin.isatty():
        input("\nPress Enter to close.")
