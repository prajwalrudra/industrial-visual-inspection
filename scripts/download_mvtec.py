from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download one official MVTec AD category through Anomalib.")
    parser.add_argument("--category", default="bottle")
    parser.add_argument("--root", type=Path, default=Path("data/mvtec"))
    return parser.parse_args()


def main() -> None:
    try:
        from anomalib.data import MVTecAD
    except ImportError as exc:
        raise SystemExit("Install ML dependencies first: uv sync --extra ml --extra dev") from exc

    args = parse_args()
    datamodule = MVTecAD(root=args.root, category=args.category)
    datamodule.prepare_data()
    print(f"Prepared MVTec AD category '{args.category}' under {args.root.resolve()}")


if __name__ == "__main__":
    main()
