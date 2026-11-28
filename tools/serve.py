"""Preview the site locally without browser caching.
    python3 tools/serve.py          # then open http://localhost:8770/
The audit script is also served, at /__tools/audit.js (see tools/audit.js)."""
import http.server, os, sys
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8770
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.join(ROOT, "site"))
class Handler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        clean = path.split("?")[0].split("#")[0]
        if clean.startswith("/__tools/"):
            return os.path.join(ROOT, "tools", os.path.basename(clean))
        return super().translate_path(path)
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()
    def log_message(self, *a):
        pass
print(f"Serving site/ at http://localhost:{PORT}/  (Ctrl+C to stop)")
http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
