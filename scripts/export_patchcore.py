from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a trained PatchCore checkpoint for live inference.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("results/patchcore/patchcore_bottle.ckpt"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("models/patchcore"))
    parser.add_argument("--model-name", default="patchcore_bottle")
    parser.add_argument("--coreset-ratio", type=float, default=0.01)
    return parser.parse_args()


def main() -> None:
    try:
        from anomalib.deploy import ExportType
        from anomalib.engine import Engine
        from anomalib.models import Patchcore
    except ImportError as exc:
        raise SystemExit("Install ML dependencies first: uv sync --extra ml --extra dev") from exc

    args = parse_args()
    if not args.checkpoint.exists():
        raise FileNotFoundError(f"PatchCore checkpoint not found: {args.checkpoint}")

    model = Patchcore(coreset_sampling_ratio=args.coreset_ratio)
    engine = Engine(accelerator="cpu", devices=1, logger=False)
    exported_path = engine.export(
        model=model,
        export_type=ExportType.TORCH,
        export_root=args.output_root,
        model_file_name=args.model_name,
        ckpt_path=args.checkpoint,
    )
    if exported_path is None:
        raise RuntimeError("Anomalib did not return an exported model path.")
    print(f"Exported PatchCore inference model: {exported_path.resolve()}")


if __name__ == "__main__":
    main()
