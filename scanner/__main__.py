"""python -m scanner serve [--port 8000] [--warm] [--open]: the app at http://127.0.0.1:8000"""
from __future__ import annotations

import argparse
import threading
import webbrowser


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m scanner", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the app")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--warm", action="store_true", help="load the solvers before accepting requests")
    serve.add_argument("--open", action="store_true", help="open the app in the browser")
    args = ap.parse_args()

    import uvicorn

    from scanner.common import WEB_DIST
    from scanner.server import create_app

    url = f"http://{args.host}:{args.port}/"
    if not (WEB_DIST / "index.html").exists():
        print("note: the web app is not built (cd web && npm install && npm run build); only the API is served.", flush=True)
    app = create_app()
    if args.warm:
        for p in app.state.puzzles.values():
            print(f"{p.title} solver: {p.solver.load().detail}", flush=True)
    if args.open:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"Puzzle Lens: open {url} (Ctrl+C stops the server)", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
