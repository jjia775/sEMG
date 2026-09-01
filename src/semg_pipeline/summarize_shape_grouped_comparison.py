from __future__ import annotations

import csv
import json
from pathlib import Path

from .evaluate_shape_grouped_ensembles import load, score


def main() -> None:
    root = Path("artifacts/modeling")
    split_config = json.loads(Path("configs/shape_grouped_12_train_3_test.json").read_text(encoding="utf-8"))
    expected_fold = {
        participant: int(fold["fold"])
        for fold in split_config["folds"]
        for participant in fold["test_participants"]
    }
    classic_path = root / "shape_classic_grouped_12_3/file_predictions.csv"
    sources = {
        name: load(classic_path, name)
        for name in ("lda", "logistic_regression", "linear_svm", "extra_trees", "hist_gradient_boosting")
    }
    sources.update(
        {
            "ordinary_cnn": load(root / "shape_cnn_grouped_12_3/ordinary/file_predictions.csv"),
            "size_specific_cnn": load(root / "shape_cnn_grouped_12_3/size_specific_heads/file_predictions.csv"),
            "size_specific_mixup_cnn": load(root / "shape_cnn_grouped_12_3/size_specific_mixup/file_predictions.csv"),
            "minirocket_shared_seed_20260830": load(
                root / "shape_minirocket_grouped_12_3/file_predictions.csv", "shared"
            ),
            "minirocket_size_seed_20260830": load(
                root / "shape_minirocket_grouped_12_3/file_predictions.csv", "size_specific"
            ),
            "minirocket_size_seed_20260831": load(
                root / "shape_minirocket_grouped_12_3_seed_20260831/file_predictions.csv", "size_specific"
            ),
            "minirocket_size_seed_20260832": load(
                root / "shape_minirocket_grouped_12_3_seed_20260832/file_predictions.csv", "size_specific"
            ),
            "tcn_mixup": load(
                root / "shape_cnn_grouped_12_3_alternatives/tcn_mixup/file_predictions.csv"
            ),
            "eegnet_mixup": load(
                root / "shape_cnn_grouped_12_3_alternatives/eegnet_mixup/file_predictions.csv"
            ),
            "shared_size_residual_mixup": load(
                root / "shape_cnn_grouped_12_3_alternatives/shared_size_residual_mixup/file_predictions.csv"
            ),
            "distilled_cnn": load(
                root / "shape_cnn_distillation_grouped_12_3/distilled_file_predictions.csv"
            ),
            "distilled_swa_cnn": load(
                root / "shape_cnn_distillation_grouped_12_3/distilled_swa_file_predictions.csv"
            ),
            "inceptiontime_mixup": load(
                root / "shape_cnn_grouped_12_3_inception/inceptiontime_mixup/file_predictions.csv"
            ),
            "long_cosine_seed_20260830": load(
                root / "shape_cnn_training_diagnostic_grouped_12_3/long_cosine_file_predictions.csv"
            ),
            "long_swa_seed_20260830": load(
                root / "shape_cnn_training_diagnostic_grouped_12_3/long_swa_file_predictions.csv"
            ),
            "long_cosine_seed_20260831": load(
                root / "shape_cnn_training_diagnostic_grouped_12_3_seed_20260831/long_cosine_file_predictions.csv"
            ),
            "long_swa_seed_20260831": load(
                root / "shape_cnn_training_diagnostic_grouped_12_3_seed_20260831/long_swa_file_predictions.csv"
            ),
            "long_cosine_seed_20260832": load(
                root / "shape_cnn_training_diagnostic_grouped_12_3_seed_20260832/long_cosine_file_predictions.csv"
            ),
            "long_swa_seed_20260832": load(
                root / "shape_cnn_training_diagnostic_grouped_12_3_seed_20260832/long_swa_file_predictions.csv"
            ),
            "multigroup_mixup_seed_20260830": load(
                root / "shape_cnn_multigroup_groupdro_12_3/multigroup_mixup/file_predictions.csv"
            ),
            "participant_groupdro_seed_20260830": load(
                root / "shape_cnn_multigroup_groupdro_12_3/multigroup_groupdro/file_predictions.csv"
            ),
            "participant_groupdro_seed_20260831": load(
                root / "shape_cnn_multigroup_groupdro_12_3_seed_20260831/multigroup_groupdro/file_predictions.csv"
            ),
            "participant_groupdro_seed_20260832": load(
                root / "shape_cnn_multigroup_groupdro_12_3_seed_20260832/multigroup_groupdro/file_predictions.csv"
            ),
        }
    )
    ensemble_root = root / "shape_grouped_12_3_ensembles"
    for path in sorted(ensemble_root.glob("*_predictions.csv")):
        sources[path.stem.removesuffix("_predictions")] = load(path)

    reference_files = set(next(iter(sources.values())))
    reference_truth = {key: value["truth"] for key, value in next(iter(sources.values())).items()}
    validation = {"protocol": split_config["protocol"], "expected_files": 534, "models": {}}
    rows = []
    for name, source in sources.items():
        if set(source) != reference_files or len(source) != 534:
            raise ValueError(f"{name} does not cover the shared 534-file test set")
        for file_id, value in source.items():
            participant = str(value["participant"])
            if int(value["fold"]) != expected_fold[participant]:
                raise ValueError(f"{name} has wrong fold for {file_id}")
            if int(value["truth"]) != int(reference_truth[file_id]):
                raise ValueError(f"{name} has inconsistent truth for {file_id}")
        metrics, _ = score([source])
        validation["models"][name] = {
            "file_count": len(source),
            "participant_count": len({str(value["participant"]) for value in source.values()}),
            "fold_count": len({int(value["fold"]) for value in source.values()}),
            "validated": True,
        }
        rows.append({"model": name, **{key: value for key, value in metrics.items() if key not in {"class_recall", "confusion_matrix"}}})
    rows.sort(key=lambda row: (float(row["macro_f1"]), float(row["accuracy"])), reverse=True)
    output = root / "shape_grouped_12_3_comparison"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"validation": validation, "ranking_by_pooled_macro_f1": rows}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
