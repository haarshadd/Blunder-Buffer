"""Local tournament dashboard with optional monitoring. Run with python -m dashboard."""
import argparse
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

from live.monitor import Monitor
from live.schedule import upcoming
from live.tournament import forecast, tournaments
from live.features_live import DB_PATH

ROOT = Path(__file__).resolve().parent
compute = threading.Lock()


class Dashboard(BaseHTTPRequestHandler):
    def send_body(self, data, kind="application/json", status=200):
        if kind=="application/json":
            data=json.dumps(data,allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type",kind+"; charset=utf-8")
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url=urlsplit(self.path)
        db=self.server.db
        try:
            if url.path=="/":
                return self.send_body((ROOT/"live/dashboard.html").read_bytes(),"text/html")
            if url.path=="/upcoming":
                return self.send_body({"items":[],"stale":True} if self.server.offline else upcoming())
            if url.path=="/status":
                return self.send_body({m.tournament+":"+m.section:m.state for m in self.server.monitors})
            if url.path=="/events":
                return self.send_body(tournaments(db))
            if url.path=="/forecast":
                q=parse_qs(url.query)
                opts=json.loads(q["options"][0])
                with compute:
                    result=forecast(db,opts["id"],opts["section"],int(opts["runs"]),
                                    opts.get("locks",{}),opts.get("rounds"))
                return self.send_body(result)
            self.send_error(404)
        except (ValueError,KeyError,TypeError) as error:
            self.send_body({"error":str(error)},status=400)
        except Exception:
            logging.exception("Dashboard failed")
            self.send_body({"error":"Check the database, model artifacts and server log."},status=500)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--db-path",default=DB_PATH)
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--watch",action="append",metavar="LICHESS_ID",
                        help="Follow this broadcast instead of all stored ones")
    parser.add_argument("--offline",action="store_true",help="Use local records only")
    parser.add_argument("--interval",type=int,default=60)
    args=parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1",args.port),Dashboard) as server:
        server.offline=args.offline
        server.db=Path(args.db_path).resolve(strict=True)
        targets = ([(t,"open") for t in args.watch] if args.watch else
                   [(e["id"],e["section"]) for e in tournaments(server.db)])
        server.monitors = [] if args.offline else [
            Monitor(server.db,t,s,args.interval) for t,s in dict.fromkeys(targets)]
        for monitor in server.monitors:
            monitor.start()
        print(f"Dashboard at http://127.0.0.1:{args.port}",flush=True)
        try:
            server.serve_forever()
        finally:
            for monitor in server.monitors:
                monitor.shutdown.set()
