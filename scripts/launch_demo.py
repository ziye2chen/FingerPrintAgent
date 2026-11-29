"""Open the existing workbench, or start it and wait for the health endpoint."""
import json
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8765"


def is_ready(release):
    try:
        with urlopen(URL + "/api/health", timeout=1) as response:
            status = json.load(response)
        return status.get("service") == "FingerprintAgent" and status.get("release") == release
    except (URLError, ValueError, AttributeError, OSError):
        return False


def main():
    release = json.loads((ROOT / "artifacts/current.json").read_text(encoding="utf-8"))["release"]
    if is_ready(release):
        webbrowser.open(URL)
        return 0
    process = subprocess.Popen([sys.executable, "-m", "fingerprint_agent", "serve"], cwd=ROOT)
    try:
        for _ in range(120):
            if process.poll() is not None:
                return process.returncode
            if is_ready(release):
                webbrowser.open(URL)
                return process.wait()
            time.sleep(0.25)
        print("The workbench did not become ready within 30 seconds.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait()


if __name__ == "__main__":
    sys.exit(main())
