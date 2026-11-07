"""
Dashboard Server Script.
Launches a lightweight local HTTP server and provides access to the interactive
Keeling Curve Forecast Dashboard.

Usage:
------
    python scripts/run_dashboard.py [--port 8000]
"""

import argparse
import http.server
import socketserver
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description="Run the Keeling Curve Dashboard Server")
    parser.add_argument("--port", type=int, default=8000, help="Port to serve on (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not open browser automatically")
    args = parser.parse_args()

    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(PROJECT_ROOT), **kwargs)

    port = args.port
    max_tries = 10
    httpd = None

    for attempt in range(max_tries):
        try:
            httpd = socketserver.TCPServer(("", port), Handler)
            break
        except OSError:
            port += 1

    if httpd is None:
        print("Error: Could not bind to an available port.")
        return

    url = f"http://localhost:{port}/dashboard/index.html"
    print("=" * 65)
    print(" KEELING CURVE INTERACTIVE DASHBOARD RUNNING")
    print(f" Access URL: {url}")
    print(" Press Ctrl+C to stop the server.")
    print("=" * 65)

    if not args.no_browser:
        webbrowser.open(url)

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard server.")
        httpd.server_close()


if __name__ == "__main__":
    main()
