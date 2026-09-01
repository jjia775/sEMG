from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .batch_qc import load_config as load_preprocessing_config
from .cnn_data import (
    apply_channel_normalization,
    apply_window_joint_rms_normalization,
    choose_validation_participants,
    fit_channel_normalization,
    load_shape_window_index,
    materialize_windows,
    participant_loso,
)
from .cnn_models import ShapeVariantModel
from .run_shape_cnn import _aggregate_probabilities, _metrics, _predict as _unused_predict


VARIANTS = ("size_embedding", "multitask", "size_specific_heads", "dual_representation", "feature_fusion", "phase_dual", "size_specific_supcon", "size_specific_groupnorm", "envelope_dual", "size_group_experts", "size_specific_coral", "size_specific_adversarial", "size_hand_embedding", "size_hand_specific_heads", "size_film", "size_hand_film", "size_specific_label_smoothing", "size_specific_mixup", "size_specific_time_shift", "size_specific_adabn", "stft_dual", "file_ssl_pretrain", "size_specific_mixstyle")
SIZE_TO_INDEX = {size: index for index, size in enumerate((30, 40, 50, 60, 70, 80))}


def _seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def _load_handcrafted(path: Path, records) -> tuple[np.ndarray, list[str]]:
    metadata = {
        "window_id", "window_config", "segment_id", "file_id", "relative_path", "participant_id",
        "hand", "gender", "shape", "size_mm", "grip", "condition_key", "cycle_index",
        "segmentation_status", "segmentation_flags", "window_start_sample", "window_end_sample",
        "window_start_s", "window_end_s",
    }
    lookup = {(r.segment_id, r.start_sample, r.end_sample): i for i, r in enumerate(records)}
    output: np.ndarray | None = None
    names: list[str] = []
    found = np.zeros(len(records), dtype=bool)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        names = [name for name in reader.fieldnames or [] if name not in metadata]
        output = np.empty((len(records), len(names)), dtype=np.float32)
        for row in reader:
            key = (row["segment_id"], int(row["window_start_sample"]), int(row["window_end_sample"]))
            index = lookup.get(key)
            if index is not None:
                output[index] = [float(row[name]) for name in names]
                found[index] = True
    if output is None or not found.all():
        raise ValueError(f"Missing handcrafted features for {int((~found).sum())} CNN windows")
    return output, names


def _phase_records(records, segments_path: Path, window_samples: int):
    from .cnn_data import WindowRecord
    with segments_path.open(encoding="utf-8-sig", newline="") as handle:
        segments={row["segment_id"]:row for row in csv.DictReader(handle)}
    output=[]
    for record in records:
        row=segments[record.segment_id]; end=int(row["stable_start_sample"]); start=end-window_samples
        if start < 0:
            raise ValueError(f"Negative phase window for {record.segment_id}")
        output.append(WindowRecord(record.window_id+"_phase",record.segment_id,record.file_id,record.relative_path,record.participant_id,record.hand,record.shape,record.size_mm,record.grip,record.cycle_index,start,end))
    return output


@torch.no_grad()
def _predict(model, loader, device) -> np.ndarray:
    model.eval(); batches = []
    for raw, normalized, features, size, _, _, hand, _ in loader:
        logits, _ = model(raw.to(device), size.to(device), normalized.to(device), features.to(device), hand.to(device))
        batches.append(torch.softmax(logits, 1).cpu().numpy())
    return np.concatenate(batches)


def _supervised_contrastive(embedding: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    z=torch.nn.functional.normalize(embedding,dim=1); similarity=z@z.T/temperature
    eye=torch.eye(len(z),device=z.device,dtype=torch.bool); positive=(labels[:,None]==labels[None,:]) & ~eye
    similarity=similarity.masked_fill(eye,-1e4); log_probability=similarity-torch.logsumexp(similarity,dim=1,keepdim=True)
    counts=positive.sum(1); valid=counts>0
    if not bool(valid.any()):
        return embedding.sum() * 0.0
    return -(log_probability*positive).sum(1)[valid].div(counts[valid]).mean()


def _coral_loss(embedding: torch.Tensor, participants: torch.Tensor) -> torch.Tensor:
    means=[]; covariances=[]
    for participant in torch.unique(participants):
        values=embedding[participants==participant]
        if len(values)<2: continue
        means.append(values.mean(0)); centered=values-values.mean(0,keepdim=True)
        covariances.append(centered.T@centered/(len(values)-1))
    if len(means)<2: return embedding.new_tensor(0.)
    mean_stack=torch.stack(means); covariance_stack=torch.stack(covariances)
    return mean_stack.var(0,unbiased=False).mean()+covariance_stack.var(0,unbiased=False).mean()


@torch.no_grad()
def _adapt_batch_norm(model: nn.Module, loader: DataLoader, device: torch.device) -> None:
    model.eval()
    batch_norm_layers = [module for module in model.modules() if isinstance(module, nn.BatchNorm1d)]
    original_momenta = [module.momentum for module in batch_norm_layers]
    for module in batch_norm_layers:
        module.reset_running_stats()
        module.momentum = None
        module.train()
    for raw, normalized, features, size, _, _, hand, _ in loader:
        model(raw.to(device), size.to(device), normalized.to(device), features.to(device), hand.to(device))
    for module, momentum in zip(batch_norm_layers, original_momenta, strict=True):
        module.momentum = momentum
    model.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare five six-size shape CNN strategies")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--outer-limit", type=int, default=3)
    parser.add_argument("--outer-participants", nargs="+")
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/modeling/shape_cnn_variants_dev3"))
    parser.add_argument("--window-length-ms", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20260829)
    args = parser.parse_args()
    seed = args.seed; _seed(seed); device = torch.device("cuda")
    _, preprocessing = load_preprocessing_config(Path("configs/preprocessing.json"))
    window_s=args.window_length_ms/1000.0
    records = load_shape_window_index(
        Path("artifacts/segmentation/segments.csv"), preprocessing.sampling_rate_hz, window_s, window_s/2.0,
        "SPH", ("cuboid", "cylinder", "sphere"), {"pass", "warning"}, None,
    )
    indices = np.arange(len(records), dtype=np.int64)
    print(f"materializing {len(records)} windows")
    raw, _ = materialize_windows(Path("."), records, indices, Path("configs/preprocessing.json"), ("EDC", "FCR", "FDS", "FCU"), True)
    joint = apply_window_joint_rms_normalization(raw)
    envelope=None
    if "envelope_dual" in args.variants:
        envelope=np.sqrt(np.maximum(uniform_filter1d(np.square(raw),size=int(round(.1*preprocessing.sampling_rate_hz)),axis=2,mode="nearest"),0)).astype(np.float32)
    phase_raw=None
    if "phase_dual" in args.variants:
        phase_records=_phase_records(records,Path("artifacts/segmentation/segments.csv"),int(round(window_s*preprocessing.sampling_rate_hz)))
        phase_raw,_=materialize_windows(Path("."),phase_records,indices,Path("configs/preprocessing.json"),("EDC","FCR","FDS","FCU"),True)
    if "feature_fusion" in args.variants and args.window_length_ms != 500:
        raise ValueError("feature_fusion is currently available only for the frozen 500 ms feature table")
    if "feature_fusion" in args.variants:
        handcrafted, feature_names = _load_handcrafted(Path("artifacts/features/features_500ms_50pct_overlap.csv"), records)
    else:
        handcrafted=np.zeros((len(records),1),dtype=np.float32); feature_names=["unused"]
    shape_y = np.asarray([("cuboid", "cylinder", "sphere").index(r.shape) for r in records], dtype=np.int64)
    size_y = np.asarray([SIZE_TO_INDEX[r.size_mm] for r in records], dtype=np.int64)
    participant_names=sorted({r.participant_id for r in records}); participant_map={p:i for i,p in enumerate(participant_names)}
    participant_y=np.asarray([participant_map[r.participant_id] for r in records],dtype=np.int64)
    hand_y=np.asarray([0 if r.hand == "L" else 1 for r in records],dtype=np.int64)
    file_names=sorted({r.file_id for r in records}); file_map={name:index for index,name in enumerate(file_names)}
    file_y=np.asarray([file_map[r.file_id] for r in records],dtype=np.int64)
    splits = participant_loso(records)
    if args.outer_participants:
        selected = set(args.outer_participants)
        splits = [split for split in splits if split[0] in selected]
        missing = selected - {split[0] for split in splits}
        if missing:
            raise ValueError(f"Unknown participants: {sorted(missing)}")
    elif args.outer_limit is not None:
        splits = splits[: args.outer_limit]
    args.output_root.mkdir(parents=True, exist_ok=True)
    comparison = []
    for variant in args.variants:
        print(f"starting variant: {variant}")
        variant_dir = args.output_root / variant; variant_dir.mkdir(parents=True, exist_ok=True)
        fold_rows = []; prediction_rows = []
        for fold, (test_participant, outer_train, test_idx) in enumerate(splits, 1):
            fit_idx, val_idx, validation_participants = choose_validation_participants(records, outer_train, 3, seed + fold)
            raw_mean, raw_std = fit_channel_normalization(raw[fit_idx])
            norm_mean, norm_std = fit_channel_normalization(joint[fit_idx])
            raw_x = apply_channel_normalization(raw, raw_mean, raw_std)
            norm_x = apply_channel_normalization(joint, norm_mean, norm_std)
            if variant == "phase_dual":
                phase_mean,phase_std=fit_channel_normalization(phase_raw[fit_idx])
                norm_x=apply_channel_normalization(phase_raw,phase_mean,phase_std)
            elif variant == "envelope_dual":
                envelope_mean,envelope_std=fit_channel_normalization(envelope[fit_idx])
                norm_x=apply_channel_normalization(envelope,envelope_mean,envelope_std)
            feature_mean = handcrafted[fit_idx].mean(0, dtype=np.float64).astype(np.float32)
            feature_std = handcrafted[fit_idx].std(0, dtype=np.float64).astype(np.float32)
            feature_std[feature_std < 1e-8] = 1.0
            feature_x = ((handcrafted - feature_mean) / feature_std).astype(np.float32)
            loaders = {}
            for name, selected, shuffle in (("fit", fit_idx, True), ("validation", val_idx, False), ("test", test_idx, False)):
                dataset = TensorDataset(
                    torch.from_numpy(raw_x[selected]), torch.from_numpy(norm_x[selected]),
                    torch.from_numpy(feature_x[selected]), torch.from_numpy(size_y[selected]),
                    torch.from_numpy(shape_y[selected]), torch.from_numpy(participant_y[selected]),
                    torch.from_numpy(hand_y[selected]),
                    torch.from_numpy(file_y[selected]),
                )
                loaders[name] = DataLoader(dataset, batch_size=256, shuffle=shuffle, pin_memory=True)
            model = ShapeVariantModel(variant, len(feature_names)).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5)
            shape_loss = nn.CrossEntropyLoss(label_smoothing=0.05 if variant == "size_specific_label_smoothing" else 0.0)
            ordinal_loss = nn.BCEWithLogitsLoss(); scaler = torch.amp.GradScaler("cuda")
            if variant == "file_ssl_pretrain":
                ssl_optimizer = torch.optim.AdamW(model.raw_encoder.parameters(), lr=1e-3, weight_decay=1e-4)
                ssl_scaler = torch.amp.GradScaler("cuda")
                for _ in range(10):
                    model.train()
                    for batch_raw, batch_norm, batch_features, batch_size, _, _, batch_hand, batch_file in loaders["fit"]:
                        batch_raw=batch_raw.to(device); batch_norm=batch_norm.to(device); batch_features=batch_features.to(device)
                        batch_size=batch_size.to(device); batch_hand=batch_hand.to(device); batch_file=batch_file.to(device)
                        ssl_optimizer.zero_grad(set_to_none=True)
                        with torch.autocast("cuda", dtype=torch.float16):
                            _, embedding = model(batch_raw, batch_size, batch_norm, batch_features, batch_hand)
                            ssl_loss = _supervised_contrastive(embedding, batch_file)
                        ssl_scaler.scale(ssl_loss).backward(); ssl_scaler.step(ssl_optimizer); ssl_scaler.update()
            best_score = -1.0; best_state = None; stale = 0
            for epoch in range(1, 61):
                model.train()
                for batch_raw, batch_norm, batch_features, batch_size, batch_shape, batch_participant, batch_hand, _ in loaders["fit"]:
                    batch_raw=batch_raw.to(device); batch_norm=batch_norm.to(device); batch_features=batch_features.to(device)
                    batch_size=batch_size.to(device); batch_shape=batch_shape.to(device); batch_participant=batch_participant.to(device); batch_hand=batch_hand.to(device); optimizer.zero_grad(set_to_none=True)
                    mix_permutation = None; mix_weight = None
                    if variant == "size_specific_time_shift":
                        shifts = torch.randint(-60, 61, (len(batch_raw),), device=device)
                        positions = (torch.arange(batch_raw.shape[-1], device=device)[None, :] - shifts[:, None]) % batch_raw.shape[-1]
                        batch_raw = torch.gather(batch_raw, 2, positions[:, None, :].expand(-1, batch_raw.shape[1], -1))
                    elif variant == "size_specific_mixup":
                        mix_permutation = torch.arange(len(batch_raw), device=device)
                        for size_value in torch.unique(batch_size):
                            members = torch.where(batch_size == size_value)[0]
                            mix_permutation[members] = members[torch.randperm(len(members), device=device)]
                        mix_weight = float(np.random.beta(0.2, 0.2))
                        batch_raw = mix_weight * batch_raw + (1.0 - mix_weight) * batch_raw[mix_permutation]
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits, auxiliary = model(batch_raw, batch_size, batch_norm, batch_features, batch_hand)
                        if mix_permutation is None:
                            loss = shape_loss(logits, batch_shape)
                        else:
                            loss = mix_weight * shape_loss(logits, batch_shape) + (1.0 - mix_weight) * shape_loss(logits, batch_shape[mix_permutation])
                        if variant == "multitask" and auxiliary is not None:
                            ordinal_target = (batch_size[:, None] > torch.arange(5, device=device)[None, :]).float()
                            loss = loss + 0.3 * ordinal_loss(auxiliary, ordinal_target)
                        elif variant == "size_specific_supcon" and auxiliary is not None:
                            loss = loss + 0.1 * _supervised_contrastive(auxiliary,batch_shape)
                        elif variant == "size_specific_coral" and auxiliary is not None:
                            loss = loss + 0.01 * _coral_loss(auxiliary,batch_participant)
                        elif variant == "size_specific_adversarial" and auxiliary is not None:
                            loss = loss + nn.functional.cross_entropy(auxiliary, batch_participant)
                    scaler.scale(loss).backward(); scaler.unscale_(optimizer); nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    scaler.step(optimizer); scaler.update()
                val_probability = _predict(model, loaders["validation"], device)
                val_truth, val_pred, _ = _aggregate_probabilities(records, val_idx, val_probability, "file_id")
                score = _metrics(val_truth, val_pred, 3)["macro_f1"]; scheduler.step(score)
                if score > best_score + 1e-8:
                    best_score = score; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; stale = 0
                else: stale += 1
                if stale >= 10: break
            model.load_state_dict(best_state)
            torch.save({"model_state": best_state, "variant": variant, "feature_names": feature_names}, variant_dir / f"fold_{fold:02d}_{test_participant}.pt")
            if variant == "size_specific_adabn":
                _adapt_batch_norm(model, loaders["test"], device)
            probability = _predict(model, loaders["test"], device)
            truth, pred, rows = _aggregate_probabilities(records, test_idx, probability, "file_id")
            metrics = _metrics(truth, pred, 3)
            fold_rows.append({"participant": test_participant, "macro_f1": metrics["macro_f1"], "balanced_accuracy": metrics["balanced_accuracy"], "epochs": epoch, "validation_participants": ",".join(validation_participants)})
            prediction_rows.extend({"participant": test_participant, **row} for row in rows)
            print(f"{variant} {test_participant}: macro_f1={metrics['macro_f1']:.4f} bacc={metrics['balanced_accuracy']:.4f}")
        with (variant_dir / "fold_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer=csv.DictWriter(handle, fieldnames=list(fold_rows[0])); writer.writeheader(); writer.writerows(fold_rows)
        with (variant_dir / "file_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer=csv.DictWriter(handle, fieldnames=list(prediction_rows[0])); writer.writeheader(); writer.writerows(prediction_rows)
        mean_macro=float(np.mean([r["macro_f1"] for r in fold_rows])); mean_bacc=float(np.mean([r["balanced_accuracy"] for r in fold_rows]))
        summary={"variant":variant,"seed":seed,"outer_folds":len(fold_rows),"mean_file_macro_f1":mean_macro,"mean_file_balanced_accuracy":mean_bacc}
        (variant_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        comparison.append(summary)
    (args.output_root / "comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
