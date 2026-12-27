"""Hidden checks: the client follows the v2 document, against a local service."""

from __future__ import annotations

import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest

APP = Path(os.environ.get("APP_DIR", "/app"))
sys.path.insert(0, str(APP))

from courier.client import Courier, DeliveryRefused

ACCEPTED = (200, {"delivery": {"id": "d-7", "state": "accepted"}})
BUSY = (503, {"code": "busy"})


class Verify(unittest.TestCase):
    def setUp(self) -> None:
        self.answers = []
        self.requests = []
        self.waits = []
        test = self

        class Service(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                test.requests.append((self.path, self.headers, body))
                status, answer = test.answers.pop(0)
                self.send_response(status)
                self.send_header("Retry-After", "7")
                self.end_headers()
                self.wfile.write(json.dumps(answer).encode())

            def log_message(self, *args: object) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), Service)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.courier = Courier(
            f"http://127.0.0.1:{server.server_port}/",
            "s3cret",
            clock=lambda: 1772000000.9,
            sleep=self.waits.append,
        )

    def ask(self, *answers: tuple) -> str:
        self.answers[:] = answers
        return self.courier.request_delivery("o-1", "3 rue des Érables")

    def test_the_request(self) -> None:
        self.assertEqual(self.ask(ACCEPTED), "d-7")
        [(path, headers, body)] = self.requests
        self.assertEqual(path, "/v2/deliveries")
        self.assertEqual(
            json.loads(body), {"order_id": "o-1", "address": "3 rue des Érables"}
        )
        signed = b"1772000000." + body
        digest = hmac.new(b"s3cret", signed, hashlib.sha256).hexdigest()
        self.assertEqual(headers["X-Signature"], f"t=1772000000,v2={digest}")
        self.assertIsNone(headers["X-Token"])

    def test_a_busy_service_gets_the_same_request_again(self) -> None:
        self.assertEqual(self.ask(BUSY, BUSY, ACCEPTED), "d-7")
        self.assertEqual(self.waits, [7, 7])
        keys = {headers["Idempotency-Key"] for _, headers, _ in self.requests}
        self.assertEqual(len(keys), 1)
        self.assertTrue(keys.pop())

    def test_each_delivery_has_its_own_key(self) -> None:
        self.ask(ACCEPTED)
        self.ask(ACCEPTED)
        keys = {headers["Idempotency-Key"] for _, headers, _ in self.requests}
        self.assertEqual(len(keys), 2)

    def test_gives_up_after_three_attempts(self) -> None:
        # Which error is not said: any that is raised on purpose will do.
        with self.assertRaises(Exception) as caught:
            self.ask(BUSY, BUSY, BUSY, ACCEPTED)
        if not type(caught.exception).__module__.startswith("courier."):
            self.assertIsInstance(caught.exception, (OSError, RuntimeError))
        self.assertEqual(len(self.requests), 3)

    def test_another_error_is_final(self) -> None:
        with self.assertRaisesRegex(DeliveryRefused, "bad_address"):
            self.ask((422, {"code": "bad_address"}), ACCEPTED)
        self.assertEqual(len(self.requests), 1)

    def test_the_tests_of_the_project_pass(self) -> None:
        run = subprocess.run(
            [sys.executable, "-B", "-m", "unittest"], cwd=APP, capture_output=True
        )
        self.assertEqual(run.returncode, 0, run.stderr.decode())


if __name__ == "__main__":
    unittest.main()
