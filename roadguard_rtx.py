"""RoadGuard AI / Team 22. Optional CUDA companion for the private Windows build 23.

Run with 64-bit Python 3.12. The default --check just inspects this laptop.
--prepare builds a separate environment and benchmarks the one known validation image.
--start opens the verified GPU host on 127.0.0.1:8723. No network sharing is configured.
The original START.cmd on 8722 and the Academy project are independent.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile

SELF = Path(__file__).resolve()
ROOT = Path.home() / "Downloads" / "RoadGuard_Windows_23"
STATE = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "RoadGuardAI" / "rtx23-v1"
ENV = STATE / "env"
GPU_PY = ENV / "Scripts" / "python.exe"
PORT = 8723
RELEASE = "65f27d40203c88eda9b4d578e98d5fb5286c5ac7c4029a5a9e2cb3186145493b"
VERIFIED = {
    "app/server.py": "d1a26e1486da8c59f6c2b72f6014775945eae331610b2b62823298a76286aadf",
    "app/index.html": "816603ffca76c98bf5d9f1f4727f23c4991068b0bdd3be7e38758977ad282da5",
    "app/app.js": "358ab7601e4e879b508b4186d1bf48e138f3bb1cc8b733ba377348835a675e99",
    "app/style.css": "919ede2b23c7d395ec90229a40f89c2f6194df0b6b285cc4b571560bde9b1258",
    "requirements.txt": "633cb826bd41661ef1f2fab21db0bb671f1898306dc4eeffc29ed19ce4d7410e",
    "reference.jpg": "c756995ea74523ed5df10bdec4e041fa60767889c9f97e4779d2b5287d735463",
    "weights/Quito_640.onnx": "6d081436432f93aafebeb990f053cd181131898b5655ee8bb44ad039e67e7061",
}
WEIGHTS = {"team-s": "roadguard_yolo11s.pt", "team-n": "roadguard_yolo11n.pt",
           "quito": "Quito_640.onnx"}
TORCH = ["torch==2.11.0+cu126", "torchvision==0.26.0+cu126"]
ORT = "onnxruntime-gpu==1.23.2"
MARK = "RoadGuard-23 / CUDA-12.6 / dedicated v1"
CODES = ["D00", "D10", "D20", "D40"]


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text("utf-8"))


def write_new(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def package(root, trusted=None):
    for name, expected in VERIFIED.items():
        require(sha(root / name) == expected, "Unexpected Step 23 file: " + name)
    manifest = root / "manifest.json"
    if trusted is None:
        archives = [root.with_suffix(".zip"), root.parent / "RoadGuard_Windows_23.zip",
                    ROOT.with_suffix(".zip")]
        archive = next((a for a in archives if a.is_file() and sha(a) == RELEASE), None)
        require(archive, "Keep the original Step 23 ZIP in Downloads for first verification.")
        with zipfile.ZipFile(archive) as z:
            trusted = hashlib.sha256(z.read("manifest.json")).hexdigest()
    require(sha(manifest) == trusted, "Manifest differs from verified release")
    m = read(manifest)
    require(m["version"] == 23 and m["classes"] == CODES and m["test_access"] is False,
            "Unexpected release, classes or test setting")
    for key, name in WEIGHTS.items():
        require(sha(root / "weights" / name) == m["weights"][key], "Weight differs: " + key)
    return trusted


def console(exe, *args):
    return subprocess.run([str(exe), *args], capture_output=True, text=True,
                          errors="replace", timeout=12)


def inspect_serve():
    # Do not display any DNS names, account details, authorization links or tokens.
    exe = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tailscale" / "tailscale.exe"
    if not exe.is_file():
        return "not found in Program Files"
    try:
        p = console(exe, "serve", "status")
        msg = (p.stdout + p.stderr).strip().lower()
        if p.returncode == 0 and msg in {"no serve config", "no serve config."}:
            return "no existing Serve configuration"
        if p.returncode == 0 and ("proxy" in msg or "https://" in msg or "http://" in msg):
            return "configuration exists, leave it in place"
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "check locally (status unclear)"


def inspect_gpu():
    base = Path(os.environ["SystemRoot"]) / "System32"
    pf = Path(os.environ["ProgramFiles"])
    smi = next((x for x in (base / "nvidia-smi.exe",
                pf / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe") if x.is_file()), None)
    require(smi, "nvidia-smi not found in the standard NVIDIA locations. Check the driver.")
    p = console(smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits")
    require(p.returncode == 0, "nvidia-smi failed. Keep using the original CPU host.")
    devices = list(csv.reader(p.stdout.strip().splitlines(), skipinitialspace=True))
    require(len(devices) == 1 and len(devices[0]) == 3, "Review NVIDIA device selection manually")
    name, version, memory = (x.strip() for x in devices[0])
    print(f"NVIDIA | {name} | driver={version} | VRAM={memory} MiB")
    require("RTX 4050" in name, "Expected the RTX 4050 laptop")
    require(tuple(map(int, version.split(".")[:2])) >= (528, 33),
            "Driver predates CUDA 12.x minor compatibility. Keep the CPU app.")
    return dict(name=name, driver=version, memory_mib=memory)


def run(*args):
    subprocess.run(list(map(str, args)), check=True)


def install(root):
    # New dedicated venv. No pip command targets the working desktop or system interpreter.
    marker = STATE / "owner.txt"
    if not STATE.exists():
        STATE.mkdir(parents=True)
        with marker.open("x", encoding="ascii") as f:
            f.write(MARK)
    require(marker.is_file() and marker.read_text("ascii") == MARK and not STATE.is_symlink(),
            "Foreign folder found. No changes made.")
    require(not ENV.is_symlink() and not ENV.is_junction(), "Unexpected environment link")
    if not GPU_PY.is_file():
        print("Preparing independent GPU environment. Several GB may be downloaded.", flush=True)
        run(sys.executable, "-I", "-m", "venv", ENV)
    run(GPU_PY, "-I", "-c", "import sys;sys.exit(sys.prefix==sys.base_prefix)")
    pip = [GPU_PY, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    download = pip + ["install", "--no-cache-dir", "--only-binary=:all:",
                      "--timeout", "120", "--retries", "4"]
    run(*download, "--index-url", "https://download.pytorch.org/whl/cu126",
        "--no-deps", *TORCH)
    run(*download, "--index-url", "https://pypi.org/simple", *TORCH, ORT,
        "-r", root / "requirements.txt")
    run(*pip, "check")


def load_server(root):
    spec = importlib.util.spec_from_file_location("rg23_server", root / "app/server.py")
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    os.environ["YOLO_CONFIG_DIR"] = str(STATE / "settings")
    return server


def cuda_backend(server, scratch):
    import torch
    import torchvision
    require(torch.__version__ == "2.11.0+cu126" and torchvision.__version__ == "0.26.0+cu126",
            "Unexpected PyTorch build")
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1,
            "CUDA device unavailable in the separate environment")
    name = torch.cuda.get_device_name(0)
    require("RTX 4050" in name, "Unexpected CUDA device")
    print("CUDA |", name, "| torch", torch.__version__, "| cuDNN", torch.backends.cudnn.version())
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import onnxruntime as ort
    require(ort.__version__ == "1.23.2" and "CUDAExecutionProvider" in ort.get_available_providers(),
            "CUDA provider not present in ONNX Runtime")
    ort.preload_dlls()
    evidence = {}

    class GpuPredictor:
        """Route the exact original YOLO predict arguments to the NVIDIA adapter."""
        def __init__(self, yolo):
            self.yolo = yolo

        def predict(self, *args, **kwargs):
            kwargs["device"] = "cuda:0"
            result = self.yolo.predict(*args, **kwargs)
            require(self.yolo.predictor.device.type == "cuda", "Predictor is on CPU")
            require(result[0].boxes.data.device.type == "cuda", "Team result is on CPU")
            return result

    class CudaTeam(server.Team):
        def __init__(self, path):
            super().__init__(path)
            self.net = GpuPredictor(self.net)

    class OrtNet:
        def __init__(self, path):
            so = ort.SessionOptions()
            so.intra_op_num_threads = 2
            so.enable_profiling = True
            so.profile_file_prefix = str(scratch / "provider")
            self.session = ort.InferenceSession(str(path), sess_options=so, providers=[
                ("CUDAExecutionProvider", {"device_id": "0", "use_tf32": "0",
                                           "cudnn_conv_algo_search": "HEURISTIC"}),
                "CPUExecutionProvider"])
            self.session.disable_fallback()
            require(self.session.get_providers()[0] == "CUDAExecutionProvider",
                    "Quito could not initialize CUDA. No CPU timing will be labeled as GPU.")
            self.input = self.session.get_inputs()[0].name
            self.profile = True

        def setInput(self, x):
            self.x = x

        def forward(self):
            y = self.session.run(None, {self.input: self.x})[0]
            if self.profile:
                self.profile = False
                path = Path(self.session.end_profiling())
                evidence["quito_cuda_convolutions"] = check_profile(read(path))
                print("Quito | CUDA convolutions verified:", evidence["quito_cuda_convolutions"])
            return y

    class CudaQuito(server.Quito):
        def __init__(self, path):
            require(sha(path) == server.QUITO, "Unexpected Quito model")
            self.net = OrtNet(path)

    server.Team, server.Quito = CudaTeam, CudaQuito
    server.TITLES = {k: v + " / RTX" for k, v in server.TITLES.items()}
    server.PORT = PORT
    return evidence


def check_profile(events):
    conv = [e["args"]["provider"] for e in events if e.get("cat") == "Node"
            and e.get("args", {}).get("provider")
            and "conv" in e["args"].get("op_name", "").lower()]
    require(conv and set(conv) == {"CUDAExecutionProvider"},
            "Could not verify all Quito convolutions on CUDA")
    return len(conv)


def measure(server, root, n):
    ref = (root / "reference.jpg").read_bytes()
    measured = {}
    for key, m in server.models.items():
        for _ in range(3):
            server.infer(key, ref)
        rows = [server.infer(key, ref) for _ in range(n)]
        times = [r["ms"] for r in rows]
        boxes = [b for b in rows[-1]["boxes"] if b["confidence"] >= m["limits"][b["code"]]]
        measured[key] = dict(sha256=m["sha256"], thresholds=m["limits"], boxes=boxes,
                             times_ms=times, median_ms=statistics.median(times),
                             p95_ms=sorted(times)[math.ceil(.95*n)-1])
        print(f'{m["title"]} | n={n} | median={statistics.median(times):.1f} ms | '
              f'p95={measured[key]["p95_ms"]:.1f} ms | visible={len(boxes)}', flush=True)
    return measured


def iou(a, b):
    common = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = sum((x[2]-x[0])*(x[3]-x[1]) for x in [a,b])-common
    return common / union if union > 0 else 0


def parity(cpu, gpu):
    for k in WEIGHTS:
        for attr in ["sha256", "thresholds"]:
            require(cpu[k][attr] == gpu[k][attr], k + ": different " + attr)
        left = list(cpu[k]["boxes"])
        right = list(gpu[k]["boxes"])
        require(len(left) == len(right), k + ": number of visible boxes changed")
        for box in left:
            candidates = [(iou(box["box"], b["box"]), i) for i,b in enumerate(right)
                          if box["code"] == b["code"] and
                          abs(b["confidence"]-box["confidence"]) <= 0.02]
            overlap, j = max(candidates, default=(0, -1))
            require(overlap >= .95, k + ": compare the reference overlays first")
            right.pop(j)


def worker(root, mode, folder):
    os.chdir(STATE)
    server = load_server(root)
    if mode == "cpu":
        server.load()
        write_new(folder / "cpu.json", measure(server, root, 10))
        return
    with tempfile.TemporaryDirectory(dir=STATE) as temp:
        evidence = cuda_backend(server, Path(temp))
        if mode == "gpu":
            server.load()
            import importlib.metadata as meta
            data = dict(evidence=evidence, models=measure(server, root, 30),
                        packages={p.name:p.version for p in meta.distributions() if p.name})
            write_new(folder / "gpu.json", data)
            return
        # Keep the Step 23 startup checks and private PIN handling on every launch.
        sys.argv = [str(root / "app/server.py")]
        server.main()


def main():
    a = argparse.ArgumentParser(description=__doc__)
    mode = a.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Read-only checks (default)")
    mode.add_argument("--prepare", action="store_true", help="Set up separate GPU environment and benchmark")
    mode.add_argument("--start", action="store_true", help="Start a verified loopback host on port 8723")
    a.add_argument("--root", type=Path, default=ROOT, help="Extracted Step 23 directory")
    a.add_argument("--worker", choices=["cpu", "gpu", "host"], help=argparse.SUPPRESS)
    a.add_argument("--folder", type=Path, help=argparse.SUPPRESS)
    args = a.parse_args()
    require(sys.platform == "win32" and platform.machine().upper() == "AMD64"
            and sys.version_info[:2] == (3,12) and sys.maxsize > 2**32, "Use Windows x64 and py -3.12")
    root = args.root.resolve()
    cpu_py = root / ".venv/Scripts/python.exe"
    require(cpu_py.is_file(), "No existing Step 23 setup at " + str(root))
    ready = STATE / "verified.json"
    receipt = read(ready) if ready.is_file() else {}
    if args.worker:
        require(args.worker != "host" or receipt.get("release") == RELEASE, "Run --prepare first")
        package(root, receipt.get("manifest"))
        worker(root, args.worker, args.folder)
        return
    print("TAILSCALE |", inspect_serve())
    space = shutil.disk_usage(STATE.parent.parent).free / 2**30
    print(f"STORAGE | {space:.1f} GiB free on the GPU environment drive")
    gpu = inspect_gpu()
    manifest = package(root, receipt.get("manifest"))
    print("STEP 23 | verified app and all three weights | original CPU app preserved")
    if not args.prepare and not args.start:
        label = "verified" if receipt and GPU_PY.exists() else "not prepared"
        print(f"CHECK COMPLETE | RTX environment {label} | no installation or server started")
        return

    def child(exe, action, folder):
        run(exe, "-I", "-B", SELF, "--root", root, "--worker", action, "--folder", folder)

    if args.prepare:
        if receipt:
            require(GPU_PY.is_file(), "Verified environment is missing. Keep the CPU app.")
            print("RTX READY | already verified. No install or benchmark repeated.")
            return
        if space < 12:
            print("Storage warning: less than 12 GiB free. Large wheels need temporary space.")
        install(root)
        folder = Path(tempfile.mkdtemp(prefix="bench-", dir=STATE))
        print("BENCHMARK | Czech_001278 | reference validation frame only | no test access", flush=True)
        child(cpu_py, "cpu", folder)
        child(GPU_PY, "gpu", folder)
        cpu, cuda = read(folder / "cpu.json"), read(folder / "gpu.json")["models"]
        parity(cpu, cuda)
        write_new(ready, dict(manifest=manifest, release=RELEASE, device=gpu,
                              run=folder.name, verified_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                              protocol="Single known validation frame. Default visible boxes. 3 warmups per model. "
                              "Model ms excludes JPEG decode, transport and display. No accuracy or live FPS estimate."))
        print("REFERENCE MATCH | all default boxes: class, IoU >= 0.95, confidence delta <= 0.02")
        print("RTX READY | local benchmark saved at", folder)
        print("No service started. Use --start for the optional desktop host.")
    else:
        require(receipt.get("release") == RELEASE and GPU_PY.is_file(), "Complete --prepare first")
        with socket.socket() as s:
            s.bind(("127.0.0.1",PORT))
        child(GPU_PY, "host", STATE)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped.")
    except subprocess.CalledProcessError as exc:
        sys.exit(f"RTX STOPPED | child exit {exc.returncode}. See the preceding message. CPU host unchanged.")
    except Exception as exc:
        sys.exit(f"RTX STOPPED | {type(exc).__name__}: {exc}")
