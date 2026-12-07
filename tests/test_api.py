import unittest

from src.api import app


class NetworkAPIValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config.update(TESTING=True)
        cls.client = app.test_client()

    def setUp(self):
        self.valid_flow = {
            "duration": 120,
            "src_bytes": 5000,
            "dst_bytes": 12000,
            "packet_count": 20,
            "failed_connections": 0,
            "unique_ports": 1,
            "protocol": "TCP",
            "connection_rate": 2,
        }

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "online")

    def test_valid_prediction_shape(self):
        response = self.client.post("/predict", json=self.valid_flow)
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertIn(result["prediction"], {"Normal", "Intrusion"})
        self.assertIsInstance(result["is_intrusion"], bool)
        self.assertIn("confidence", result)
        self.assertIn("normal", result["probabilities"])
        self.assertIn("intrusion", result["probabilities"])

    def test_missing_feature_is_rejected(self):
        payload = dict(self.valid_flow)
        payload.pop("duration")
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 400)

    def test_extra_feature_is_rejected(self):
        payload = {**self.valid_flow, "unexpected": 1}
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 400)

    def test_invalid_protocol_is_rejected(self):
        payload = {**self.valid_flow, "protocol": "HTTP"}
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 400)

    def test_negative_numeric_value_is_rejected(self):
        payload = {**self.valid_flow, "duration": -1}
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 400)

    def test_non_numeric_value_is_rejected(self):
        payload = {**self.valid_flow, "duration": "not-a-number"}
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 400)

    def test_boolean_numeric_value_is_rejected(self):
        payload = {**self.valid_flow, "duration": True}
        response = self.client.post("/predict", json=payload)
        self.assertEqual(response.status_code, 400)

    def test_non_json_body_is_rejected(self):
        response = self.client.post(
            "/predict", data="not-json", content_type="text/plain"
        )
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
