#!/usr/bin/env python3
"""
Run code on a remote Jupyter server through its REST + websocket API.

Credentials are read from .jupyter_remote (in the repo, no token) and, if present,
.jupyter_remote.local (git-ignored), whose values override it. Put your token there:
    JUPYTER_URL=https://server/.../      JUPYTER_TOKEN=...
The token is only ever sent in the Authorization header and is never printed.
One kernel is started on first use and reused (its id is kept in
.jupyter_remote_state, also git-ignored), so variables persist between calls.

Usage:
    python src/remote_jupyter.py ping                 # check the connection, list kernels
    python src/remote_jupyter.py py "print(1+1)"      # run Python in the remote kernel
    python src/remote_jupyter.py pyfile script.py --args "--x 1" --cwd hackathon
                                                       # run a local Python file remotely (args, remote cwd)
    python src/remote_jupyter.py pyfile script.py --args "..." --cwd hackathon --detach run.log
                                                       # same, as a background process on the server (survives disconnects)
    python src/remote_jupyter.py sh "nvidia-smi"      # run a shell command remotely
    python src/remote_jupyter.py put local.py --cwd hackathon   # upload a text file (same name) to the server
    python src/remote_jupyter.py get hackathon/x.csv --out results/   # download a file
    python src/remote_jupyter.py restart | stop       # restart / shut down our kernel
Options: --timeout SECONDS (default 600)
"""
import argparse
import json
import shlex
import sys
import time
import uuid
from pathlib import Path

import requests
import websocket

REPO = Path(__file__).resolve().parent.parent
CRED, LOCAL, STATE = REPO / ".jupyter_remote", REPO / ".jupyter_remote.local", REPO / ".jupyter_remote_state"


def load_cfg():
    cfg = {}
    for path in (CRED, LOCAL):          # .local overrides the shared file
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                v = v.strip().strip('"').strip("'")
                if v:
                    cfg[k.strip()] = v
    url, tok = cfg.get("JUPYTER_URL", ""), cfg.get("JUPYTER_TOKEN", "")
    if not url or not tok:
        sys.exit("JUPYTER_URL and JUPYTER_TOKEN must be set (token in .jupyter_remote.local)")
    if "?" in url:          # strip any query (e.g. ?token=...) pasted with the URL
        url = url.split("?", 1)[0]
    if url.rstrip("/").endswith(("/lab", "/tree")):
        url = url.rstrip("/").rsplit("/", 1)[0]
    return url.rstrip("/") + "/", tok


class Remote:
    def __init__(self):
        self.base, tok = load_cfg()
        self.headers = {"Authorization": f"token {tok}"}

    def api(self, method, path, **kw):
        r = requests.request(method, self.base + path, headers=self.headers, timeout=30, **kw)
        if r.status_code >= 400:
            sys.exit(f"{method} {path} -> HTTP {r.status_code}: {r.text[:200]}")
        return r.json() if r.text else None

    def kernel_id(self, create=True):
        kid = STATE.read_text().strip() if STATE.exists() else ""
        live = {k["id"] for k in self.api("GET", "api/kernels")}
        if kid in live:
            return kid
        if not create:
            return None
        kid = self.api("POST", "api/kernels", json={"name": "python3"})["id"]
        STATE.write_text(kid)
        return kid

    def execute(self, code, timeout=600):
        kid = self.kernel_id()
        ws_url = self.base.replace("https://", "wss://").replace("http://", "ws://") + f"api/kernels/{kid}/channels"
        ws = websocket.create_connection(ws_url, header=[f"{k}: {v}" for k, v in self.headers.items()], timeout=timeout)
        msg_id = uuid.uuid4().hex
        ws.send(json.dumps({
            "header": {"msg_id": msg_id, "username": "client", "session": uuid.uuid4().hex,
                       "msg_type": "execute_request", "version": "5.3"},
            "parent_header": {}, "metadata": {}, "channel": "shell",
            "content": {"code": code, "silent": False, "store_history": False,
                        "user_expressions": {}, "allow_stdin": False, "stop_on_error": True},
        }))
        ok, t0 = True, time.time()
        try:
            while True:
                msg = json.loads(ws.recv())
                if msg.get("parent_header", {}).get("msg_id") != msg_id:
                    continue
                t, c = msg["msg_type"], msg["content"]
                if t == "stream":
                    (sys.stderr if c["name"] == "stderr" else sys.stdout).write(c["text"])
                    sys.stdout.flush()
                elif t in ("execute_result", "display_data"):
                    txt = c.get("data", {}).get("text/plain")
                    if txt:
                        print(txt)
                elif t == "error":
                    ok = False
                    print(f"{c['ename']}: {c['evalue']}", file=sys.stderr)
                    for line in c.get("traceback", [])[-6:]:
                        print(line, file=sys.stderr)
                elif t == "status" and c["execution_state"] == "idle":
                    break
                if time.time() - t0 > timeout:
                    print(f"[client] timeout after {timeout}s (code keeps running in the kernel)", file=sys.stderr)
                    ok = False
                    break
        finally:
            ws.close()
        return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["ping", "py", "pyfile", "put", "get", "sh", "restart", "stop"])
    p.add_argument("arg", nargs="?", default="")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--args", default="", help="command-line arguments for pyfile")
    p.add_argument("--cwd", default="", help="remote working directory (relative to home), created if missing")
    p.add_argument("--out", default="", help="get: local destination (file or directory)")
    p.add_argument("--detach", default="", help="pyfile: run as a background process, log to this file (in --cwd)")
    a = p.parse_args()
    r = Remote()
    if a.cmd == "ping":
        st = r.api("GET", "api/status")
        ks = r.api("GET", "api/kernels")
        print(f"connected | server started {st.get('started', '?')} | {len(ks)} kernel(s) running")
        for k in ks:
            print(f"  kernel {k['id'][:8]} {k['name']} {k['execution_state']}"
                  + ("  <- ours" if STATE.exists() and STATE.read_text().strip() == k["id"] else ""))
        return
    if a.cmd == "restart":
        r.api("POST", f"api/kernels/{r.kernel_id()}/restart")
        print("kernel restarted")
        return
    if a.cmd == "stop":
        kid = r.kernel_id(create=False)
        if kid:
            r.api("DELETE", f"api/kernels/{kid}")
        STATE.unlink(missing_ok=True)
        print("kernel stopped" if kid else "no kernel of ours running")
        return
    if a.cmd == "get":  # download a file (path relative to the Jupyter root, e.g. hackathon/x.csv)
        import base64
        r2 = requests.get(r.base + "api/contents/" + a.arg.lstrip("/"), headers=r.headers,
                          params={"content": 1, "format": "base64", "type": "file"}, timeout=a.timeout)
        if r2.status_code >= 400:
            sys.exit(f"get {a.arg} -> HTTP {r2.status_code}: {r2.text[:200]}")
        dst = Path(a.out or Path(a.arg).name)
        if dst.is_dir():
            dst = dst / Path(a.arg).name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(base64.b64decode(r2.json()["content"]))
        print(f"downloaded {a.arg} -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
        return
    if a.cmd == "put":
        src = Path(a.arg).read_text(encoding="utf-8")
        cd = (f"import os; os.makedirs(os.path.expanduser({('~/' + a.cwd)!r}), exist_ok=True); "
              f"os.chdir(os.path.expanduser({('~/' + a.cwd)!r}))\n") if a.cwd else ""
        code = cd + f"open({Path(a.arg).name!r}, 'w').write({src!r}); import os; print('uploaded', os.path.abspath({Path(a.arg).name!r}))"
    elif a.cmd == "py":
        code = a.arg
    elif a.cmd == "pyfile":
        src = Path(a.arg).read_text(encoding="utf-8")
        argv = [Path(a.arg).name] + shlex.split(a.args)
        cd = (f"import os; os.makedirs(os.path.expanduser({('~/' + a.cwd)!r}), exist_ok=True); "
              f"os.chdir(os.path.expanduser({('~/' + a.cwd)!r}))\n") if a.cwd else ""
        if a.detach:   # write the script to a temp file on the server and start it with nohup
            code = (cd + "import subprocess, sys, os\n"
                    f"_p = '.remote_' + {Path(a.arg).name!r}\n"
                    f"open(_p, 'w').write({src!r})\n"
                    f"_log = open({a.detach!r}, 'w')\n"
                    f"_proc = subprocess.Popen([sys.executable, '-u', _p] + {argv[1:]!r}, stdout=_log, "
                    "stderr=subprocess.STDOUT, start_new_session=True)\n"
                    f"print('started pid', _proc.pid, 'log', os.path.abspath({a.detach!r}))")
        else:
            code = cd + f"import sys; sys.argv = {argv!r}\n__name__ = '__main__'\n" + src
    else:  # sh
        code = ("import subprocess, sys\n"
                f"_r = subprocess.run({a.arg!r}, shell=True, capture_output=True, text=True)\n"
                "sys.stdout.write(_r.stdout); sys.stderr.write(_r.stderr)\n"
                "print(f'[exit {_r.returncode}]')")
    sys.exit(0 if r.execute(code, a.timeout) else 1)


if __name__ == "__main__":
    main()
