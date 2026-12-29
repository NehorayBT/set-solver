"""Serve the SET finder over HTTPS on your local network, so a phone can open it.

    python web/serve.py            (from the set_solver folder; port 8443)

Phone browsers only allow the camera on https:// pages, so this makes a self-signed
certificate the first time (needs: pip install cryptography). The phone will warn that the
certificate is not trusted — that's expected for a home-made one: choose "Advanced" ->
"Proceed" (Chrome) or "Show Details" -> "visit this website" (Safari).
The phone must be on the same Wi-Fi as this PC.
"""
from __future__ import annotations

import argparse
import datetime
import functools
import http.server
import ipaddress
import socket
import ssl
from pathlib import Path

HERE = Path(__file__).resolve().parent


def local_ips() -> list[str]:
    ips = set()
    try:  # the address used for outgoing traffic (no packet is actually sent)
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def make_cert(cert: Path, key: Path, ips: list[str]) -> None:
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except ImportError:
        raise SystemExit("Missing package: run  pip install cryptography  and start again.")
    k = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "SET finder (local)")])
    alt = [x509.DNSName("localhost")] + [x509.IPAddress(ipaddress.ip_address(i)) for i in ips + ["127.0.0.1"]]
    now = datetime.datetime.now(datetime.timezone.utc)
    c = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(k.public_key())
         .serial_number(x509.random_serial_number())
         .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=825))
         .add_extension(x509.SubjectAlternativeName(alt), critical=False)
         .sign(k, hashes.SHA256()))
    key.write_bytes(k.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                    serialization.NoEncryption()))
    cert.write_bytes(c.public_bytes(serialization.Encoding.PEM))


class Handler(http.server.SimpleHTTPRequestHandler):
    # explicit types: Windows sometimes maps .js/.mjs to text/plain, which browsers refuse for modules
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm",
                      ".onnx": "application/octet-stream", ".html": "text/html", ".json": "application/json"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        if "404" in (fmt % args) or "/models/" in (fmt % args):
            super().log_message(fmt, *args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8443)
    ap.add_argument("--dir", default=str(HERE))
    args = ap.parse_args()
    ips = local_ips()
    certdir = HERE / ".cert"
    certdir.mkdir(exist_ok=True)
    cert, key = certdir / "cert.pem", certdir / "key.pem"
    if not cert.exists() or not (certdir / "ips.txt").exists() or (certdir / "ips.txt").read_text() != ",".join(ips):
        make_cert(cert, key, ips)
        (certdir / "ips.txt").write_text(",".join(ips))
    if not (Path(args.dir) / "models" / "det.onnx").exists():
        print("! web/models/det.onnx is missing - run  python train/export_web.py  first")
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    httpd = http.server.ThreadingHTTPServer(("0.0.0.0", args.port), functools.partial(Handler, directory=args.dir))
    httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
    print("\nSET finder is running. On your phone (same Wi-Fi), open:")
    for ip in ips:
        print(f"    https://{ip}:{args.port}")
    print(f"On this PC:  https://localhost:{args.port}")
    print("Accept the certificate warning once. Stop with Ctrl+C.\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
