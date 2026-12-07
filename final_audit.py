import json
import csv
import sys
import importlib.util
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

report = {
    "previously_verified": {
        "health_endpoint": "PASS",
        "normal_prediction": "PASS",
        "intrusion_prediction": "PASS",
        "invalid_protocol": "PASS",
        "empty_json": "PASS",
        "waitress_port_5000": "PASS"
    },
    "new_checks": {},
    "files": {},
    "api_edge_tests": {},
}

def check(name, condition, detail=""):
    report["new_checks"][name] = {
        "status": "PASS" if condition else "FAIL",
        "detail": str(detail)
    }

# 1. Essential project files
for name, path in {
    "API": ROOT / "src" / "api.py",
    "Client test": ROOT / "src" / "client_test.py",
    "Training script": ROOT / "src" / "entrainer.py",
    "Traffic generator": ROOT / "src" / "generer_flux.py",
    "Random Forest model": ROOT / "models" / "random_forest_model.joblib",
    "Metrics": RESULTS / "metrics.json",
    "Confusion matrix": RESULTS / "confusion_matrix.png",
    "Requirements": ROOT / "requirements.txt",
}.items():
    exists = path.is_file()
    report["files"][name] = {
        "exists": exists,
        "size_bytes": path.stat().st_size if exists else 0
    }

# 2. Client test file inspection
client = ROOT / "src" / "client_test.py"
check("Client test file exists", client.is_file())
check("Client test file is non-empty",
      client.is_file() and client.stat().st_size > 0,
      client.stat().st_size if client.exists() else 0)

# 3. Model loading
try:
    import joblib
    model = joblib.load(ROOT / "models" / "random_forest_model.joblib")
    check("Saved model loads", True, type(model).__name__)
except Exception as e:
    check("Saved model loads", False, e)

# 4. Saved metrics
try:
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    required = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    valid = all(k in metrics.get("test_metrics", {}) for k in required)
    check("Evaluation metrics readable", valid)
except Exception as e:
    check("Evaluation metrics readable", False, e)

# 5. Dataset inventory
csv_files = list((ROOT / "data").rglob("*.csv"))
dataset_info = []
for path in csv_files:
    try:
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = sum(1 for _ in csv.reader(f))
        dataset_info.append({
            "file": str(path.relative_to(ROOT)),
            "rows_including_header": rows
        })
    except Exception as e:
        dataset_info.append({"file": str(path), "error": str(e)})

report["files"]["CSV datasets"] = dataset_info
check("At least one CSV dataset exists", len(csv_files) > 0,
      len(csv_files))

# 6. Python source syntax
import py_compile
for path in (ROOT / "src").glob("*.py"):
    try:
        py_compile.compile(str(path), doraise=True)
        check(f"Syntax: {path.name}", True)
    except Exception as e:
        check(f"Syntax: {path.name}", False, e)

# 7. HTTPS certificate inventory
certs = [
    str(p.relative_to(ROOT))
    for p in ROOT.rglob("*")
    if p.is_file()
    and p.suffix.lower() in {".pem", ".crt", ".key"}
    and ".venv" not in p.parts
]
report["files"]["HTTPS certificates"] = certs
check("HTTPS certificate files exist", len(certs) > 0, certs)

# 8. New API edge-case tests
payload = {
    "duration": 120,
    "src_bytes": 5000,
    "dst_bytes": 12000,
    "packet_count": 20,
    "failed_connections": 0,
    "unique_ports": 1,
    "protocol": "TCP",
    "connection_rate": 2
}

def api_status(data):
    req = Request(
        "http://127.0.0.1:5000/predict",
        data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urlopen(req, timeout=4) as response:
            return response.status
    except HTTPError as e:
        return e.code

cases = {
    "Negative numeric value": {**payload, "duration": -1},
    "Non-numeric value": {**payload, "duration": "invalid"},
    "Boolean numeric value": {**payload, "duration": True},
    "Unexpected feature": {**payload, "unknown": 10},
    "Missing feature": {k: v for k, v in payload.items()
                        if k != "duration"},
}

try:
    for name, data in cases.items():
        status = api_status(data)
        passed = status == 400
        report["api_edge_tests"][name] = {
            "status": "PASS" if passed else "FAIL",
            "http_status": status
        }
except (URLError, TimeoutError, OSError) as e:
    report["api_edge_tests"]["Connection"] = {
        "status": "NOT RUN",
        "detail": str(e)
    }

# 9. Summary
all_checks = list(report["new_checks"].values())
api_checks = list(report["api_edge_tests"].values())
statuses = [x["status"] for x in all_checks + api_checks]

report["summary"] = {
    "passed": statuses.count("PASS"),
    "failed": statuses.count("FAIL"),
    "not_run": statuses.count("NOT RUN")
}

output = RESULTS / "final_audit.json"
output.write_text(json.dumps(report, indent=4), encoding="utf-8")

print("\n=== PROJECT AUDIT ===")
print(json.dumps(report["summary"], indent=2))
print("\n=== CHECK RESULTS ===")
for section in ("new_checks", "api_edge_tests"):
    for name, result in report[section].items():
        print(f'{result["status"]:8} {name}')
print(f"\nFull report saved: {output}")
