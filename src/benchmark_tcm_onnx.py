from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List

import numpy as np


try:
    import onnxruntime as ort
except ImportError:
    ort = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark ONNX TCM inference latency")
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--input-height", type=int, default=224)
    parser.add_argument("--input-width", type=int, default=224)
    parser.add_argument("--raw-length", type=int, default=4096)
    parser.add_argument("--provider", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--run-trtexec", action="store_true")
    parser.add_argument("--trtexec-path", type=str, default="trtexec")
    parser.add_argument("--save-json", type=str, default="outputs/tcm_benchmark.json")
    return parser.parse_args()


def summarize(times_ms: List[float]) -> Dict[str, float]:
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "count": float(len(arr)),
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "throughput_fps": float(1000.0 / np.mean(arr)) if np.mean(arr) > 0 else 0.0,
    }


def run_onnxruntime(args: argparse.Namespace) -> Dict[str, object]:
    if ort is None:
        raise SystemExit("onnxruntime is not installed. Install: pip install onnxruntime or onnxruntime-gpu")

    providers = ["CPUExecutionProvider"]
    if args.provider == "cuda":
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    session = ort.InferenceSession(args.onnx, providers=providers)
    inp = session.get_inputs()[0]
    out_names = [o.name for o in session.get_outputs()]

    shape = list(inp.shape)
    if len(shape) != 4 and len(shape) != 3:
        raise SystemExit(f"Unsupported input rank {len(shape)} for benchmark")

    concrete = []
    for dim in shape:
        if isinstance(dim, int) and dim > 0:
            concrete.append(dim)
        else:
            concrete.append(-1)

    if len(concrete) == 4:
        # Likely spectrogram model: (B, C, H, W)
        b = args.batch_size if concrete[0] == -1 else concrete[0]
        c = 3 if concrete[1] == -1 else concrete[1]
        h = args.input_height if concrete[2] == -1 else concrete[2]
        w = args.input_width if concrete[3] == -1 else concrete[3]
        x = np.random.randn(b, c, h, w).astype(np.float32)
    else:
        # Likely raw model: (B, C, L)
        b = args.batch_size if concrete[0] == -1 else concrete[0]
        c = 3 if concrete[1] == -1 else concrete[1]
        l = args.raw_length if concrete[2] == -1 else concrete[2]
        x = np.random.randn(b, c, l).astype(np.float32)

    for _ in range(args.warmup):
        session.run(out_names, {inp.name: x})

    times_ms = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        session.run(out_names, {inp.name: x})
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

    return {
        "engine": "onnxruntime",
        "providers": providers,
        "input_name": inp.name,
        "input_shape": list(x.shape),
        "latency": summarize(times_ms),
    }


def run_trtexec(args: argparse.Namespace) -> Dict[str, object]:
    trtexec_bin = shutil.which(args.trtexec_path)
    if trtexec_bin is None:
        raise SystemExit("trtexec not found in PATH. Install TensorRT or pass --trtexec-path")

    cmd = [
        trtexec_bin,
        f"--onnx={Path(args.onnx).resolve()}",
        "--fp16",
        "--separateProfileRun",
        "--useCudaGraph",
        "--dumpProfile",
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")

    return {
        "engine": "trtexec",
        "command": " ".join(cmd),
        "return_code": proc.returncode,
        "raw_output": output[-12000:],
    }


def main() -> None:
    args = parse_args()

    result: Dict[str, object] = {
        "onnx": str(Path(args.onnx).resolve()),
        "provider": args.provider,
        "batch_size": args.batch_size,
    }

    ort_result = run_onnxruntime(args)
    result["onnxruntime"] = ort_result

    if args.run_trtexec:
        result["trtexec"] = run_trtexec(args)

    out_path = Path(args.save_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("Saved benchmark report:", out_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
