from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVR

from .cnn_data import WindowRecord, choose_validation_participants, participant_group_folds
from .run_shape_classic_baselines import load_data
from .size_regression import aggregate_predictions, regression_metrics


def _build(name: str, parameter: object, seed: int):
    if name == "ridge":
        estimator = Ridge(alpha=float(parameter))
    elif name == "elastic_net":
        alpha, l1_ratio = parameter
        estimator = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=5000, random_state=seed)
    elif name == "linear_svr":
        estimator = LinearSVR(C=float(parameter), epsilon=5.0, dual="auto", max_iter=10000, random_state=seed)
    elif name == "extra_trees":
        estimator = ExtraTreesRegressor(
            n_estimators=300, max_features="sqrt", min_samples_leaf=int(parameter),
            n_jobs=-1, random_state=seed,
        )
    elif name == "hist_gradient_boosting":
        estimator = HistGradientBoostingRegressor(
            max_leaf_nodes=int(parameter), learning_rate=0.08, max_iter=250,
            l2_regularization=1.0, random_state=seed,
        )
    else:
        raise ValueError(name)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Classic size regression on fixed participant-grouped 5-fold splits")
    parser.add_argument("--features", type=Path, default=Path("artifacts/features/features_500ms_50pct_overlap.csv"))
    parser.add_argument("--split-config", type=Path, default=Path("configs/shape_grouped_12_train_3_test.json"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/size_classic_grouped_12_3"))
    parser.add_argument("--fold-limit", type=int)
    parser.add_argument("--models", nargs="+", choices=("ridge", "elastic_net", "linear_svr", "extra_trees", "hist_gradient_boosting"))
    args = parser.parse_args()

    split_config = json.loads(args.split_config.read_text(encoding="utf-8"))
    seed = int(split_config["random_seed"])
    test_groups = [fold["test_participants"] for fold in split_config["folds"]]
    x, _, participants, files, segments, metadata = load_data(args.features)
    target = np.asarray([float(row["size_mm"]) for row in metadata], dtype=np.float64)
    records = [
        WindowRecord(
            str(index), str(segments[index]), str(files[index]), "", str(participants[index]),
            str(metadata[index]["hand"]), str(metadata[index]["shape"]), int(target[index]),
            "SPH", int(metadata[index]["cycle_index"]), 0, 1,
        )
        for index in range(len(target))
    ]
    grids: dict[str, list[object]] = {
        "ridge": [0.1, 1.0, 10.0, 100.0],
        "elastic_net": [(0.01, 0.1), (0.01, 0.5), (0.1, 0.5)],
        "linear_svr": [0.01, 0.1, 1.0],
        "extra_trees": [2, 5, 10],
        "hist_gradient_boosting": [15, 31, 63],
    }
    if args.models:
        grids = {name: grids[name] for name in args.models}
    splits = participant_group_folds(records, test_groups)
    if args.fold_limit is not None:
        splits = splits[:args.fold_limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    fold_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []

    print(f"windows={len(records)} files={len(set(files))} participants={len(set(participants))}", flush=True)
    for fold_number, (test_group, outer_train, test_idx) in enumerate(splits, 1):
        fit_idx, validation_idx, validation_participants = choose_validation_participants(
            records, outer_train, 3, seed + fold_number
        )
        for model_name, candidates in grids.items():
            scored: list[tuple[float, float, int, object]] = []
            for candidate_position, candidate in enumerate(candidates):
                model = _build(model_name, candidate, seed + fold_number)
                model.fit(x[fit_idx], target[fit_idx])
                validation_prediction = np.clip(model.predict(x[validation_idx]), 30.0, 80.0)
                validation_truth, validation_estimate, _ = aggregate_predictions(
                    files[validation_idx], target[validation_idx], validation_prediction
                )
                metrics = regression_metrics(validation_truth, validation_estimate)
                scored.append((float(metrics["mae_mm"]), float(metrics["rmse_mm"]), candidate_position, candidate))
            selected = min(scored, key=lambda row: (row[0], row[1], row[2]))
            best_parameter = selected[3]
            model = _build(model_name, best_parameter, seed + fold_number)
            model.fit(x[outer_train], target[outer_train])
            test_prediction = np.clip(model.predict(x[test_idx]), 30.0, 80.0)
            truth, estimate, rows = aggregate_predictions(files[test_idx], target[test_idx], test_prediction)
            result = regression_metrics(truth, estimate)
            fold_rows.append({
                "fold": fold_number, "test_group": test_group, "model": model_name,
                "selected_parameter": json.dumps(best_parameter),
                "validation_participants": ",".join(validation_participants),
                **{key: value for key, value in result.items() if key != "rounded_confusion"},
            })
            by_file = {str(file_id): index for index, file_id in enumerate(files[test_idx])}
            for row in rows:
                source_index = test_idx[by_file[str(row["group_id"])]]
                prediction_rows.append({
                    "fold": fold_number, "test_group": test_group, "model": model_name,
                    "participant": records[source_index].participant_id,
                    "shape": records[source_index].shape,
                    "file_id": row.pop("group_id"), **row,
                })
            print(
                f"fold {fold_number}/{len(splits)} {test_group} {model_name}: "
                f"MAE={result['mae_mm']:.3f} RMSE={result['rmse_mm']:.3f} "
                f"within10={result['within_10mm']:.3f} rounded_acc={result['rounded_accuracy']:.3f}",
                flush=True,
            )
        _write_rows(args.output_root / "fold_metrics.csv", fold_rows)
        _write_rows(args.output_root / "file_predictions.csv", prediction_rows)

    summary: dict[str, object] = {
        "protocol": split_config["protocol"], "folds": len(splits), "window_count": len(records),
        "file_count": len(set(files)), "models": {},
    }
    participant_rows: list[dict[str, object]] = []
    shape_rows: list[dict[str, object]] = []
    for model_name in grids:
        selected = [row for row in prediction_rows if row["model"] == model_name]
        truth = np.asarray([float(row["size_true_mm"]) for row in selected])
        estimate = np.asarray([float(row["size_predicted_mm"]) for row in selected])
        pooled = regression_metrics(truth, estimate)
        summary["models"][model_name] = {
            "pooled": pooled,
            "fold_mean_mae_mm": float(np.mean([float(row["mae_mm"]) for row in fold_rows if row["model"] == model_name])),
        }
        for column, output_rows in (("participant", participant_rows), ("shape", shape_rows)):
            for value in sorted({str(row[column]) for row in selected}):
                group = [row for row in selected if str(row[column]) == value]
                group_result = regression_metrics(
                    np.asarray([float(row["size_true_mm"]) for row in group]),
                    np.asarray([float(row["size_predicted_mm"]) for row in group]),
                )
                output_rows.append({"model": model_name, column: value, **{key: val for key, val in group_result.items() if key != "rounded_confusion"}})
    _write_rows(args.output_root / "participant_metrics.csv", participant_rows)
    _write_rows(args.output_root / "shape_metrics.csv", shape_rows)
    (args.output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
