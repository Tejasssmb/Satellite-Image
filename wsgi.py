"""
Production WSGI Entrypoint for Satellite Image Change Detection System.
Supports Waitress (cross-platform / Windows production) and Gunicorn (Linux / Container).
"""

import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app import app, init_db

# Ensure database tables exist
init_db()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    host = os.environ.get("HOST", "0.0.0.0")

    try:
        from waitress import serve
        print(f"[*] Serving Satellite Monitoring System on http://{host}:{port} via Waitress WSGI")
        serve(app, host=host, port=port, threads=6)
    except ImportError:
        print(f"[*] Serving Satellite Monitoring System on http://{host}:{port} via Flask WSGI")
        app.run(host=host, port=port, debug=False)
