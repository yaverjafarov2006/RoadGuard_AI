#!/usr/bin/env bash
#SBATCH --job-name=roadguard-gpu
#SBATCH --gres=gpu:1g.20gb:1
#SBATCH --time=00:05:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=%x-%j.out
set -eu

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit this script with sbatch on the Academy server." >&2
    exit 2
fi
python_bin="${1:?Pass the absolute path to the team Python executable.}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$PWD/.config/Ultralytics}"
mkdir -p "$YOLO_CONFIG_DIR"
printf 'Slurm job: %s\nPython: %s\n' "$SLURM_JOB_ID" "$python_bin"
nvidia-smi -L
"$python_bin" - <<'PY'
import torch
import torchvision
import ultralytics
from torchvision.ops import nms
from ultralytics import YOLO

print(f"torch={torch.__version__}, torchvision={torchvision.__version__}, CUDA build={torch.version.cuda}")
if torch.version.cuda != "12.8":
    raise RuntimeError("Expected the Academy CUDA 12.8 PyTorch build.")
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise RuntimeError("Expected one visible CUDA device in the Slurm allocation.")

device = torch.device("cuda:0")
properties = torch.cuda.get_device_properties(device)
print(f"GPU: {properties.name}, visible memory: {properties.total_memory / 2**30:.2f} GiB")
matrix = torch.ones((32, 32), device=device)
if (matrix @ matrix)[0, 0].item() != 32:
    raise RuntimeError("CUDA matrix multiplication returned an unexpected result.")

boxes = torch.tensor([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=torch.float32, device=device)
scores = torch.tensor([0.9, 0.8], device=device)
if nms(boxes, scores, 0.5).tolist() != [0]:
    raise RuntimeError("CUDA NMS returned an unexpected result.")
model = YOLO("yolo11n.yaml").model.to(device).eval()
with torch.inference_mode():
    model(torch.zeros((1, 3, 128, 128), device=device))
torch.cuda.synchronize()
print(f"Ultralytics {ultralytics.__version__}: YOLO11n forward pass and CUDA NMS passed.")
print("GPU smoke test passed.")
PY
