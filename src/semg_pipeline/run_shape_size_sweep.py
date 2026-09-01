from __future__ import annotations

import argparse
import json
from pathlib import Path

from .run_shape_cnn import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fixed-size shape CNN LOSO experiments")
    parser.add_argument("--base-config", type=Path, default=Path("configs/modeling_shape_cnn_fixed_50mm.json"))
    parser.add_argument("--sizes", type=int, nargs="+", default=[30, 40, 60, 70, 80])
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/shape_cnn_fixed_size_sweep"))
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--segments", type=Path, default=Path("artifacts/segmentation/segments.csv"))
    parser.add_argument("--preprocessing-config", type=Path, default=Path("configs/preprocessing.json"))
    args = parser.parse_args()

    base = json.loads(args.base_config.read_text(encoding="utf-8"))
    args.output_root.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        config = json.loads(json.dumps(base))
        config["version"] = f'0.4-size-{size}'
        config["task"]["name"] = f"shape_three_class_sph_fixed_{size}mm"
        config["task"]["include_sizes_mm"] = [size]
        output_dir = args.output_root / f"{size}mm"
        output_dir.mkdir(parents=True, exist_ok=True)
        config_path = output_dir / "effective_config.json"
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"starting fixed-size shape LOSO: {size} mm")
        run_experiment(
            args.project_root,
            config_path,
            args.segments,
            args.preprocessing_config,
            output_dir,
            outer_limit=None,
            max_epochs=None,
        )


if __name__ == "__main__":
    main()
