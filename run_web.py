#!/usr/bin/env python3
"""Launch the Senga collaborative canvas web app.

    python run_web.py            # http://127.0.0.1:8000
    python run_web.py --port 9000

Requires diffvg + the line-art weights for real runs (see README); the
'fallback' backend works with no weights.
"""

from __future__ import annotations

import argparse

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true")
    args = ap.parse_args()
    uvicorn.run("senga.web.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
