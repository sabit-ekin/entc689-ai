"""Preview the site locally without browser caching.
    python3 tools/serve.py          # then open http://localhost:8770/
"""
import http.server, os, sys
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8770
os.chdir(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "site"))
class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()
    def log_message(self, *a):
        pass
print(f"Serving site/ at http://localhost:{PORT}/  (Ctrl+C to stop)")
http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
