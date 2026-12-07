import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from api import app

print("HTTPS API starting on port 5443...", flush=True)

app.run(
    host="127.0.0.1",
    port=5443,
    ssl_context=(
        str(ROOT / "server.crt"),
        str(ROOT / "server.key")
    ),
    use_reloader=False
)
