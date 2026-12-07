import json
import unittest
from urllib.request import Request, urlopen
from urllib.error import HTTPError

BASE_URL = "http://127.0.0.1:5000"

NORMAL_FLOW = {
    "duration": 120,
    "src_bytes": 5000,
    "dst_bytes": 12000,
    "packet_count": 20,
    "failed_connections": 0,
    "unique_ports": 1,
    "protocol": "TCP",
    "connection_rate": 2
}

def request_api(path, method="GET", data=None):
    body = json.dumps(data).encode() if data is not None else None
    req = Request(
        BASE_URL + path,
        data=body,
        method=method,
        headers={"Content-Type": "application/json"}
    )
    try:
        with urlopen(req, timeout=5) as response:
            return response.status, json.loads(response.read())
    except HTTPError as error:
        return error.code, json.loads(error.read())

class NetworkAPIClientTests(unittest.TestCase):

    def test_health(self):
        status, result = request_api("/health")
        self.assertEqual(status, 200)
        self.assertEqual(result["status"], "online")

    def test_normal_prediction(self):
        status, result = request_api(
            "/predict", "POST", NORMAL_FLOW
        )
        self.assertEqual(status, 200)
        self.assertIn(result["prediction"], ["Normal", "Intrusion"])
        self.assertIn("confidence", result)

    def test_invalid_protocol(self):
        data = {**NORMAL_FLOW, "protocol": "INVALID"}
        status, _ = request_api("/predict", "POST", data)
        self.assertEqual(status, 400)

    def test_missing_features(self):
        data = {k: v for k, v in NORMAL_FLOW.items()
                if k != "duration"}
        status, _ = request_api("/predict", "POST", data)
        self.assertEqual(status, 400)

    def test_negative_value(self):
        data = {**NORMAL_FLOW, "duration": -1}
        status, _ = request_api("/predict", "POST", data)
        self.assertEqual(status, 400)

if __name__ == "__main__":
    unittest.main(verbosity=2)
