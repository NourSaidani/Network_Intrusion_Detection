import sys
sys.path.insert(0, "src")

from api import app
from waitress import serve

print("Starting Network Intrusion Detection API...", flush=True)
serve(app, host="127.0.0.1", port=5000)
