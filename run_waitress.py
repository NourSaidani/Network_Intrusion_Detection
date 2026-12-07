from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from api import app
from waitress import serve

if __name__ == "__main__":
    print("Starting Network Intrusion Detection API on http://127.0.0.1:5000 ...", flush=True)
    serve(app, host="127.0.0.1", port=5000)
