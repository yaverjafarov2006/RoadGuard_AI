"""RoadGuard 37. Start the verified RTX phone service and local review dashboard."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import webbrowser
import zipfile

import roadguard_rtx as rg

ARCHIVE = Path(sys.argv[0]).resolve()


def verify(root):
    receipt = rg.STATE / "verified.json"
    rg.require(rg.GPU_PY.is_file() and receipt.is_file(), "Verified Windows RTX installation not found.")
    prior = rg.read(receipt)
    rg.require(prior.get("release") == rg.RELEASE and prior.get("manifest"),
               "The RTX receipt does not match this Windows release.")
    rg.package(root, prior["manifest"])
    try:
        with socket.socket() as sock:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind(("127.0.0.1", rg.PORT))
    except OSError as exc:
        raise RuntimeError("Port 8723 in use. Stop the previous RoadGuard RTX host with Ctrl+C first. "
                           "No process was stopped by this launcher.") from exc


def host(root, open_browser):
    import uvicorn
    from panel import install
    os.chdir(rg.STATE)
    server = rg.load_server(root)
    folder = rg.STATE.parent / "panel37"
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rg37-",dir=rg.STATE) as tmp:
        work = Path(tmp)
        with zipfile.ZipFile(ARCHIVE, "r") as z:
            for asset in ("board.html","board.js","board.css","sync.js"):
                (work/asset).write_bytes(z.read(asset))
        evidence = rg.cuda_backend(server, work)
        server.load()
        rg.require(evidence.get("quito_cuda_convolutions") and set(server.models) == set(rg.WEIGHTS),
                   "RTX checks incomplete, host not started.")
        secret = install(server, work, folder/"observations.sqlite3")
        address = f"http://127.0.0.1:{rg.PORT}/dashboard"

        class DashboardHost(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets=sockets)
                if not self.started:
                    return
                print("PANEL READY |", address)
                print("PHONE CODE (private)     ", server.PIN)
                print("DASHBOARD CODE (private) ", secret)
                print("Phone: open the private HTTPS address from tailscale serve 8723")
                print("Evidence stays in",folder)
                print("Keep this terminal private and open. Stop with Ctrl+C.",flush=True)
                if open_browser:
                    try:
                        webbrowser.open(address+"#"+secret)
                    except OSError:
                        print("Open the dashboard address manually.")

        DashboardHost(uvicorn.Config(server.web,host="127.0.0.1",port=rg.PORT,
                                    access_log=False,proxy_headers=False,ws="none",
                                    timeout_keep_alive=15,timeout_graceful_shutdown=10,
                                    log_level="warning")).run()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true",help="Verify the local installation only")
    mode.add_argument("--start",action="store_true",help="Launch the local host (default)")
    mode.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--root",type=Path,default=rg.ROOT)
    p.add_argument("--no-browser",action="store_true")
    args=p.parse_args()
    rg.require(sys.platform=="win32" and sys.version_info[:2]==(3,12) and sys.maxsize>2**32,
               "Use py -3.12 on the verified Windows x64 laptop.")
    root=args.root.resolve()
    verify(root)
    if args.worker:
        rg.require(Path(sys.executable).samefile(rg.GPU_PY),"Start using --start")
        host(root,not args.no_browser)
        return
    print("CHECK OK | Windows 23, RTX receipt and model files verified. No packages changed.",flush=True)
    if args.check:
        return
    cmd=[str(rg.GPU_PY),"-I","-B",str(ARCHIVE),"--worker","--root",str(root)]
    if args.no_browser:
        cmd.append("--no-browser")
    raise SystemExit(subprocess.run(cmd).returncode)


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Dashboard closed.")
    except Exception as e:
        sys.exit(f"PANEL STOPPED | {type(e).__name__}: {e}")
