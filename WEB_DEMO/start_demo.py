#!/usr/bin/env python3
"""
Launcher for Adaptive MOA* Interactive Web Demo Portal.
Location: WORLD_MODEL_INTEGRATION/WEB_DEMO/start_demo.py
Launches the local web server and automatically opens Google Chrome / Default Browser.
"""

import os
import sys
import time
import webbrowser

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(CURRENT_DIR, "server.py")

if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    url = f"http://localhost:{port}"

    # Try opening browser after a tiny pause to let server bind
    import threading
    def open_browser():
        time.sleep(0.7)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=open_browser, daemon=True).start()

    from server import run_server
    run_server(port)
