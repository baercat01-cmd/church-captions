"""Adds Whisper next to Parakeet. Run install.py first. Needs the internet once."""
import ctypes
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "ChurchCaptions"
WINDOWS = sys.platform == "win32"
PACKAGES = ["faster-whisper==1.2.1", "ctranslate2==4.9.4", "huggingface_hub==2.8.0"]
# cuDNN has to be the same version as the piece built into ctranslate2.
GPU = ["nvidia-cublas-cu12==12.9.2.10", "nvidia-cudnn-cu12==9.10.2.21"]
REPO = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
VC = "https://aka.ms/vs/17/release/vc_redist.x64.exe"

GET = f"""
import sys, time
from huggingface_hub import snapshot_download
for n in range(1, 21):
    try:
        snapshot_download({REPO!r}, local_dir=sys.argv[1], allow_patterns=[
            "config.json", "preprocessor_config.json", "model.bin",
            "tokenizer.json", "vocabulary.*"])
        break
    except Exception as e:
        print("   Connection problem, trying again:", e)
        time.sleep(min(n * 3, 30))
else:
    sys.exit("The Whisper download kept failing.")
"""

CHECK = """
import soundfile as sf, compare
x, r = sf.read(compare.c.MODEL / '0.wav', dtype='float32')
w = compare.WhisperEngine(lambda *a: None)
w.decode(x); text = w.decode(x).text
print('   It heard:', text.strip())
print(f'   Running on the {w.where}, {len(x) / r / w.cost:.0f}x faster than talking.')
if w.why_cpu: print('   NOTE: the graphics card could not be used:', w.why_cpu)
"""


def main():
    print("Church Captions - Whisper add-on\n")
    py = APP / ("env/Scripts/python.exe" if WINDOWS else "env/bin/python")
    if not py.exists() or not (APP / "model" / "done.txt").exists():
        raise RuntimeError("Run install.py first and wait for DONE, then run this again.")
    if not (HERE / "compare.py").exists():
        raise RuntimeError("compare.py is missing. Right-click the zip, choose "
                           "Extract All, and run this from the extracted folder.")
    if WINDOWS:
        try:
            ctypes.WinDLL("msvcp140.dll")
            ctypes.WinDLL("vcruntime140_1.dll")
        except OSError:
            raise RuntimeError("Whisper needs one Microsoft component. Install it from:\n"
                               f"{VC}\nThen run this again.") from None
    if shutil.disk_usage(APP).free < 8e9:
        raise RuntimeError("This needs about 8 GB of free disk space.")

    print("1 of 4  Installing Whisper and the NVIDIA files (about 1.3 GB).")
    print("        This can take a while on slow internet. Leave it open.")
    subprocess.run([str(py), "-m", "pip", "install", "--disable-pip-version-check",
                    "--retries", "10", "--timeout", "60", "--only-binary", ":all:",
                    *PACKAGES, *(GPU if WINDOWS else [])], check=True)

    print("\n2 of 4  Downloading the Whisper model (about 1.6 GB)...")
    subprocess.run([str(py), "-c", GET, str(APP / "whisper")], check=True)

    print("\n3 of 4  Installing the side-by-side window...")
    for name in ("captions.py", "compare.py", "updater.py", "icon.ico", "version.json"):
        if (HERE / name).exists() and HERE != APP:
            shutil.copy2(HERE / name, APP / name)
    if not (APP / "church words.txt").exists():
        (APP / "church words.txt").write_text(
            "# Names and church terms for Whisper to listen for, one per line.\n"
            "# Lines starting with # are ignored.\n", encoding="utf-8")
    if WINDOWS:
        ps = ("$s=New-Object -ComObject WScript.Shell;"
              "$d=[Environment]::GetFolderPath('Desktop');"
              "$l=$s.CreateShortcut((Join-Path $d 'Captions Side by Side.lnk'));"
              "$l.TargetPath=$env:CC_PY;$l.Arguments='\"'+$env:CC_APP+'\"';"
              "$l.WorkingDirectory=$env:CC_DIR;$l.IconLocation=$env:CC_DIR+'\\icon.ico';$l.Save()")
        subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True,
                       env={**os.environ, "CC_PY": str(APP / "env/Scripts/pythonw.exe"),
                            "CC_APP": str(APP / "compare.py"), "CC_DIR": str(APP)})

    print("4 of 4  Testing Whisper on this PC...")
    subprocess.run([str(py), "-c", CHECK], check=True, cwd=APP)
    print("\nDONE. Open Church Captions again and pick Whisper in the sidebar.")


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        print("\nINSTALL DID NOT FINISH\n")
        if isinstance(e, RuntimeError):
            print(e)
        else:
            traceback.print_exc()
        print("\nTake a photo of this window. It is safe to run this again.")
    if sys.stdin and sys.stdin.isatty():
        input("\nPress Enter to close.")
