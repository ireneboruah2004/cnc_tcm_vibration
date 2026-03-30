from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tcm_models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trained TCM model to ONNX")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, default="models/tcm/model.onnx")
    parser.add_argument("--opset", type=int, default=17)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    train_args = ckpt["args"]

    model = build_model(
        model_name=train_args["model"],
        in_channels=ckpt["in_channels"],
        n_outputs=ckpt["n_outputs"],
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if train_args["model"] == "raw1d":
        dummy = torch.randn(1, ckpt["in_channels"], train_args["window_size"], dtype=torch.float32)
        dynamic_axes = {
            "input": {0: "batch", 2: "length"},
            "output": {0: "batch"},
        }
    else:
        dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
        dynamic_axes = {
            "input": {0: "batch", 2: "height", 3: "width"},
            "output": {0: "batch"},
        }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
        dynamo=False,
    )

    print("Exported ONNX model to", output_path)


if __name__ == "__main__":
    main()
