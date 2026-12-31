"""Which origins keep a __Host- Secure cookie, per Playwright browser."""

import datetime, ipaddress, ssl, sys, tempfile, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID
from playwright.sync_api import sync_playwright


def cert():
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.UTC)
    c = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(1)
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]
            ),
            False,
        )
        .sign(key, hashes.SHA256())
    )
    d = Path(tempfile.mkdtemp())
    (d / "c").write_bytes(c.public_bytes(serialization.Encoding.PEM))
    (d / "k").write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return d


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        if self.path == "/set":
            self.send_header("Set-Cookie", "__Host-probe=1; Path=/; Secure; HttpOnly; SameSite=Lax")
        self.send_header("Content-Type", "text/plain")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(self.headers.get("Cookie", "none").encode())

    def do_POST(self):
        self.do_GET()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()

    def log_message(self, *a):
        pass


def serve(tls):
    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    if tls:
        d = cert()
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(d / "c", d / "k")
        s.socket = ctx.wrap_socket(s.socket, server_side=True)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s.server_port


ports = {"http": serve(False), "https": serve(True)}
with sync_playwright() as p:
    for name in sys.argv[1:]:
        b = getattr(p, name).launch()
        for scheme, port in ports.items():
            for host in ("127.0.0.1", "localhost"):
                ctx = b.new_context(
                    ignore_https_errors=True,
                    **{
                        k: v
                        for k, v in p.devices["iPhone 15"].items()
                        if k != "default_browser_type"
                    },
                )
                page = ctx.new_page()
                page.goto(f"{scheme}://{host}:{port}/set")
                page.goto(f"{scheme}://{host}:{port}/check")
                print(
                    f"{name} {scheme}://{host}: {'ACCEPTED' if '__Host-probe' in page.inner_text('body') else 'REFUSED'}",
                    flush=True,
                )
                if scheme == "https":
                    js = """u => fetch(u, {method: 'POST', body: '{}',
                        headers: {'Content-Type': 'application/json'}})
                        .then(r => r.text(), e => 'BLOCKED ' + e.message)"""
                    for target in ("127.0.0.1", "localhost"):
                        url = f"http://{target}:{ports['http']}/check"
                        print(f"{name} {host} page -> {target}: {page.evaluate(js, url)}", flush=True)
                        cors = {"Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*"}
                        ctx.route(url, lambda route: route.fulfill(body="ROUTED", headers=cors))
                        print(f"{name} {host} page -> {target} routed: {page.evaluate(js, url)}", flush=True)
                ctx.close()
        b.close()
