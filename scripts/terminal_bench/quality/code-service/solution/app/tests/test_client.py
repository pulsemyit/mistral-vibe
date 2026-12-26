from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import threading
import unittest

from courier.client import Courier


class ClientTest(unittest.TestCase):
    def test_returns_the_identifier(self) -> None:
        class Service(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(
                    json.dumps({
                        "delivery": {"id": "d-1", "state": "accepted"}
                    }).encode()
                )

            def log_message(self, *args: object) -> None:
                pass

        server = HTTPServer(("127.0.0.1", 0), Service)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.handle_request, daemon=True).start()
        courier = Courier(f"http://127.0.0.1:{server.server_port}", "secret")
        self.assertEqual(courier.request_delivery("o-1", "1 Main Street"), "d-1")


if __name__ == "__main__":
    unittest.main()
