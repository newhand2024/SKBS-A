from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR.parent / 'raw' / 'aseados'
DEFAULT_OUTPUT = SCRIPT_DIR.parent / 'workspace' / 'experiments' / 'aseados_hybrid7_20261112a' / 'prepared'
META_COLUMNS = {
    "Flow ID",
    "Src IP",
    "Src Port",
    "Dst IP",
    "Dst Port",
    "Protocol",
    "Timestamp",
    "Label",
}
PROTOCOL_VALUES = (0, 6, 17)
SPLIT_NAMES = ("train", "validation", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare leakage-aware InSDN windows with train-only feature selection."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument("--step-size", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mi-sample-size", type=int, default=150_000)
    parser.add_argument("--mi-bins", type=int, default=32)
    parser.add_argument("--mi-permutations", type=int, default=8)
    parser.add_argument("--correlation-threshold", type=float, default=0.995)
    parser.add_argument("--near-constant-threshold", type=float, default=0.999)
    return parser.parse_args()


def mutual_information(codes: np.ndarray, labels: np.ndarray) -> float:
    valid = codes >= 0
    codes = codes[valid]
    labels = labels[valid]
    if codes.size == 0:
        return 0.0
    bins = int(codes.max()) + 1
    joint = np.bincount(codes * 2 + labels, minlength=bins * 2).reshape(bins, 2)
    joint = joint.astype(np.float64)
    joint /= joint.sum()
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    expected = px @ py
    selected = joint > 0
    return float((joint[selected] * np.log(joint[selected] / expected[selected])).sum())


def quantile_codes(values: np.ndarray, bins: int) -> np.ndarray:
    series = pd.Series(values)
    unique = int(series.nunique(dropna=True))
    if unique <= 1:
        return np.zeros(len(series), dtype=np.int16)
    q = min(bins, unique)
    result = pd.qcut(series, q=q, labels=False, duplicates="drop")
    return result.fillna(-1).to_numpy(dtype=np.int16)


def assign_splits(frame: pd.DataFrame) -> pd.Series:
    """Approximate chronological 70/15/15 split while keeping each Flow ID intact."""
    assignments = pd.Series(index=frame.index, dtype="string")
    grouped = frame.groupby(["_source", "_day", "Label"], sort=True)
    for _, segment in grouped:
        flow_order = (
            segment.groupby("Flow ID", sort=False)
            .agg(first_time=("_timestamp", "min"), rows=("Flow ID", "size"))
            .reset_index()
            .sort_values(["first_time", "Flow ID"], kind="stable")
        )
        total = int(flow_order["rows"].sum())
        cumulative = flow_order["rows"].cumsum().to_numpy()
        midpoints = cumulative - flow_order["rows"].to_numpy() / 2
        split = np.where(
            midpoints < total * 0.70,
            "train",
            np.where(midpoints < total * 0.85, "validation", "test"),
        )
        flow_to_split = dict(zip(flow_order["Flow ID"], split, strict=True))
        assignments.loc[segment.index] = segment["Flow ID"].map(flow_to_split)
    if assignments.isna().any():
        raise RuntimeError("Some InSDN rows were not assigned to a split")
    return assignments


def select_features(
    training: pd.DataFrame,
    candidates: list[str],
    *,
    sample_size: int,
    bins: int,
    permutations: int,
    correlation_threshold: float,
    near_constant_threshold: float,
    seed: int,
) -> tuple[list[str], dict[str, Any], dict[str, float], dict[str, float]]:
    rng = np.random.default_rng(seed)
    medians: dict[str, float] = {}
    transformed: dict[str, np.ndarray] = {}
    removed: dict[str, dict[str, Any]] = {}

    for name in candidates:
        values = pd.to_numeric(training[name], errors="coerce").to_numpy(
            dtype=np.float64, copy=True
        )
        values[~np.isfinite(values)] = np.nan
        values[values < 0] = np.nan
        median = float(np.nanmedian(values)) if not np.isnan(values).all() else 0.0
        medians[name] = median
        values = np.where(np.isnan(values), median, values)
        values = np.log1p(values)
        unique, counts = np.unique(values, return_counts=True)
        if unique.size <= 1:
            removed[name] = {"reason": "constant"}
            continue
        majority_fraction = float(counts.max() / counts.sum())
        if majority_fraction >= near_constant_threshold:
            removed[name] = {
                "reason": "near_constant",
                "majority_fraction": majority_fraction,
            }
            continue
        transformed[name] = values

    if not transformed:
        raise RuntimeError("Feature selection removed every candidate")

    labels_all = training["_binary_label"].to_numpy(dtype=np.int8)
    normal_indices = np.flatnonzero(labels_all == 0)
    attack_indices = np.flatnonzero(labels_all == 1)
    target = min(sample_size, len(labels_all))
    normal_target = min(len(normal_indices), max(1, round(target * len(normal_indices) / len(labels_all))))
    attack_target = min(len(attack_indices), target - normal_target)
    sampled = np.concatenate(
        [
            rng.choice(normal_indices, size=normal_target, replace=False),
            rng.choice(attack_indices, size=attack_target, replace=False),
        ]
    )
    rng.shuffle(sampled)
    labels = labels_all[sampled]

    codes: dict[str, np.ndarray] = {}
    scores: dict[str, float] = {}
    for name, values in transformed.items():
        feature_codes = quantile_codes(values[sampled], bins)
        codes[name] = feature_codes
        scores[name] = mutual_information(feature_codes, labels)

    null_scores: list[float] = []
    for _ in range(permutations):
        shuffled = rng.permutation(labels)
        null_scores.extend(mutual_information(value, shuffled) for value in codes.values())
    null_threshold = float(np.quantile(null_scores, 0.995)) if null_scores else 0.0
    mi_threshold = max(null_threshold, 1e-5)
    selected = []
    for name in transformed:
        if scores[name] > mi_threshold:
            selected.append(name)
        else:
            removed[name] = {
                "reason": "mutual_information_below_null",
                "mutual_information": scores[name],
                "threshold": mi_threshold,
            }

    if not selected:
        selected = sorted(scores, key=scores.get, reverse=True)[: min(8, len(scores))]

    matrix = np.column_stack([transformed[name][sampled] for name in selected])
    correlation = np.corrcoef(matrix, rowvar=False)
    kept: list[str] = []
    for name in sorted(selected, key=lambda item: scores[item], reverse=True):
        index = selected.index(name)
        redundant_with = None
        for kept_name in kept:
            kept_index = selected.index(kept_name)
            if abs(float(correlation[index, kept_index])) >= correlation_threshold:
                redundant_with = kept_name
                break
        if redundant_with is None:
            kept.append(name)
        else:
            removed[name] = {
                "reason": "correlated_redundancy",
                "kept_feature": redundant_with,
                "absolute_correlation": abs(float(correlation[index, selected.index(redundant_with)])),
            }

    means: dict[str, float] = {}
    standard_deviations: dict[str, float] = {}
    for name in kept:
        values = transformed[name]
        means[name] = float(values.mean())
        std = float(values.std(ddof=0))
        standard_deviations[name] = std if std > 1e-12 else 1.0

    report = {
        "candidate_count": len(candidates),
        "selected_count": len(kept),
        "selected_features": kept,
        "mutual_information": scores,
        "mi_null_threshold": mi_threshold,
        "correlation_threshold": correlation_threshold,
        "near_constant_threshold": near_constant_threshold,
        "removed_features": removed,
        "selection_rows": int(len(sampled)),
        "selection_is_train_only": True,
    }
    return kept, report, medians, {
        "means": means,
        "standard_deviations": standard_deviations,
    }


def make_windows(values: np.ndarray, labels: np.ndarray, window: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    count = max(0, (len(values) - window) // step + 1)
    if count == 0:
        return (
            np.empty((0, window, values.shape[1]), dtype=np.float32),
            np.empty((0,), dtype=np.uint8),
        )
    starts = np.arange(count, dtype=np.int64) * step
    windows = np.stack([values[start : start + window] for start in starts]).astype(np.float32)
    targets = labels[starts + window - 1].astype(np.uint8, copy=False)
    return windows, targets


def main() -> int:
    args = parse_args()
    if args.window_size <= 1 or args.step_size <= 0:
        raise ValueError("window-size must be >1 and step-size must be positive")
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_files = sorted(input_dir.glob("*.csv"))
    if len(csv_files) != 1:
        raise RuntimeError(f"Expected 1 ASEADOS CSV file, found {len(csv_files)}")
    frames: list[pd.DataFrame] = []
    schemas: list[list[str]] = []
    for path in csv_files:
        frame = pd.read_csv(path, low_memory=False)
        frame.columns = [str(column).strip() for column in frame.columns]
        schemas.append(list(frame.columns))
        frame["_source"] = path.name
        frame["_source_row"] = np.arange(len(frame), dtype=np.int64)
        frames.append(frame)
    if any(schema != schemas[0] for schema in schemas[1:]):
        raise RuntimeError("InSDN CSV schemas differ")
    original_columns = schemas[0]
    data = pd.concat(frames, ignore_index=True)
    original_rows = len(data)
    data["Label"] = data["Label"].astype("string").str.strip()
    data["Flow ID"] = data["Flow ID"].astype("string").str.strip()
    data["_timestamp"] = pd.to_datetime(
        data["Timestamp"].astype("string").str.strip(),
        format="mixed",
        dayfirst=True,
        errors="coerce",
    )
    if data["_timestamp"].isna().any():
        raise RuntimeError("Timestamp parsing failed")
    data["_day"] = data["_timestamp"].dt.strftime("%Y-%m-%d")
    data["_binary_label"] = data["Label"].ne("Benign").astype(np.uint8)

    duplicate_mask = data.duplicated(subset=original_columns, keep="first")
    exact_duplicates_removed = int(duplicate_mask.sum())
    data = data.loc[~duplicate_mask].copy()
    mixed_flow_ids = (
        data.groupby("Flow ID")["_binary_label"].nunique().loc[lambda value: value > 1].index
    )
    mixed_flow_rows_removed = int(data["Flow ID"].isin(mixed_flow_ids).sum())
    data = data.loc[~data["Flow ID"].isin(mixed_flow_ids)].copy()
    data["_split"] = assign_splits(data)
    # A Flow ID can reappear in more than one source/day segment.  The
    # segment-wise chronological split above preserves local class balance,
    # then this pass makes the leakage boundary global: every occurrence of a
    # Flow ID follows its earliest occurrence into exactly one split.
    flow_split_before = data.groupby("Flow ID")["_split"].nunique()
    cross_split_flow_ids_reassigned = int((flow_split_before > 1).sum())
    earliest_flow_split = (
        data.sort_values(["_timestamp", "_source", "_source_row"], kind="stable")
        .drop_duplicates("Flow ID", keep="first")
        .set_index("Flow ID")["_split"]
    )
    data["_split"] = data["Flow ID"].map(earliest_flow_split).astype("string")
    remaining_cross_split_flow_ids = int(
        (data.groupby("Flow ID")["_split"].nunique() > 1).sum()
    )
    if remaining_cross_split_flow_ids:
        raise RuntimeError("Flow ID leakage remains after global split enforcement")

    candidates = [column for column in original_columns if column not in META_COLUMNS]
    for name in candidates:
        data[name] = pd.to_numeric(data[name], errors="coerce")
    training = data.loc[data["_split"].eq("train")]
    selected, selection_report, medians, scaling = select_features(
        training,
        candidates,
        sample_size=args.mi_sample_size,
        bins=args.mi_bins,
        permutations=args.mi_permutations,
        correlation_threshold=args.correlation_threshold,
        near_constant_threshold=args.near_constant_threshold,
        seed=args.seed,
    )

    numeric = np.empty((len(data), len(selected)), dtype=np.float32)
    invalid_counts: dict[str, int] = {}
    for index, name in enumerate(selected):
        values = data[name].to_numpy(dtype=np.float64, copy=True)
        invalid = ~np.isfinite(values) | (values < 0)
        invalid_counts[name] = int(invalid.sum())
        values[invalid] = medians[name]
        values = np.log1p(values)
        values = (values - scaling["means"][name]) / scaling["standard_deviations"][name]
        numeric[:, index] = values.astype(np.float32)

    protocol_raw = pd.to_numeric(data["Protocol"], errors="raise").to_numpy(dtype=np.int64)
    unknown = sorted(set(protocol_raw.tolist()) - set(PROTOCOL_VALUES))
    if unknown:
        raise RuntimeError(f"Unknown Protocol values: {unknown}")
    protocol = np.column_stack([protocol_raw == value for value in PROTOCOL_VALUES]).astype(np.float32)
    features = np.concatenate([numeric, protocol], axis=1)
    labels = data["_binary_label"].to_numpy(dtype=np.uint8)
    data["_array_index"] = np.arange(len(data), dtype=np.int64)

    manifest_files: list[dict[str, Any]] = []
    total_split_counts = {name: 0 for name in SPLIT_NAMES}
    total_class_counts = {name: {"Normal": 0, "Attack": 0} for name in SPLIT_NAMES}
    for source in [path.name for path in csv_files]:
        source_frame = data.loc[data["_source"].eq(source)]
        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []
        ranges: dict[str, list[int]] = {}
        cursor = 0
        segment_counts: list[dict[str, Any]] = []
        for split in SPLIT_NAMES:
            split_x: list[np.ndarray] = []
            split_y: list[np.ndarray] = []
            split_frame = source_frame.loc[source_frame["_split"].eq(split)]
            for (day, original_label), segment in split_frame.groupby(["_day", "Label"], sort=True):
                segment = segment.sort_values(["_timestamp", "_source_row"], kind="stable")
                indices = segment["_array_index"].to_numpy(dtype=np.int64)
                windows, targets = make_windows(
                    features[indices], labels[indices], args.window_size, args.step_size
                )
                if len(windows):
                    split_x.append(windows)
                    split_y.append(targets)
                segment_counts.append(
                    {
                        "split": split,
                        "day": str(day),
                        "original_label": str(original_label),
                        "flows": int(len(segment)),
                        "windows": int(len(windows)),
                    }
                )
            combined_x = (
                np.concatenate(split_x, axis=0)
                if split_x
                else np.empty((0, args.window_size, features.shape[1]), dtype=np.float32)
            )
            combined_y = (
                np.concatenate(split_y, axis=0)
                if split_y
                else np.empty((0,), dtype=np.uint8)
            )
            x_parts.append(combined_x)
            y_parts.append(combined_y)
            ranges[split] = [cursor, cursor + len(combined_x)]
            cursor += len(combined_x)
            total_split_counts[split] += int(len(combined_y))
            total_class_counts[split]["Normal"] += int((combined_y == 0).sum())
            total_class_counts[split]["Attack"] += int((combined_y == 1).sum())

        x_all = np.concatenate(x_parts, axis=0)
        y_all = np.concatenate(y_parts, axis=0)
        stem = Path(source).stem.replace("-", "_")
        x_path = output_dir / f"{stem}_X_windows.npy"
        y_path = output_dir / f"{stem}_y_windows.npy"
        train_indices_path = output_dir / f"{stem}_train_indices.npy"
        np.save(x_path, x_all)
        np.save(y_path, y_all)
        np.save(
            train_indices_path,
            np.arange(*ranges["train"], dtype=np.uint32),
        )
        manifest_files.append(
            {
                "source_file": source,
                "x_windows": str(x_path),
                "y_windows": str(y_path),
                "train_indices": str(train_indices_path),
                "ranges": ranges,
                "segment_counts": segment_counts,
                "window_count": int(len(y_all)),
            }
        )

    train_normal = total_class_counts["train"]["Normal"]
    train_attack = total_class_counts["train"]["Attack"]
    train_total = train_normal + train_attack
    if min(train_normal, train_attack) <= 0:
        raise RuntimeError("Training split must contain both classes")
    class_weight_values = [
        train_total / (2 * train_normal),
        train_total / (2 * train_attack),
    ]
    feature_stats = {
        name: {
            "mean": scaling["means"][name],
            "standard_deviation": scaling["standard_deviations"][name],
            "imputation_median_raw": medians[name],
            "transform": "clip_invalid_negative_to_train_median_then_log1p_zscore",
            "invalid_rows_all_splits": invalid_counts[name],
        }
        for name in selected
    }
    manifest = {
        "dataset": "ASEADOS-SDN-IoT",
        "seed": args.seed,
        "window_size": args.window_size,
        "step_size": args.step_size,
        "label_mapping": {"Benign": 0, "all_other_labels": 1},
        "numeric_feature_names": selected,
        "protocol_feature_names": [f"Protocol_{value}" for value in PROTOCOL_VALUES],
        "feature_names": selected + [f"Protocol_{value}" for value in PROTOCOL_VALUES],
        "feature_selection": selection_report,
        "data_quality": {
            "original_rows": original_rows,
            "rows_after_cleaning": int(len(data)),
            "exact_duplicates_removed": exact_duplicates_removed,
            "cross_label_flow_rows_removed": mixed_flow_rows_removed,
            "cross_split_flow_ids_reassigned": cross_split_flow_ids_reassigned,
            "remaining_cross_split_flow_ids": remaining_cross_split_flow_ids,
            "split_precedes_windowing": True,
            "flow_id_grouped_within_source_day_label": True,
            "flow_id_disjoint_across_splits": True,
            "window_crosses_source_day_or_label": False,
        },
        "train_only_standardization": {
            "features": feature_stats,
            "existing_window_affine_correction": {
                name: {"multiplier": 1.0, "offset": 0.0} for name in selected
            },
        },
        "training_balance": {
            "class_counts": total_class_counts["train"],
            "cross_entropy_class_weights": class_weight_values,
            "sampling": "all_training_windows_no_resampling",
        },
        "split_window_counts": total_split_counts,
        "split_class_counts": total_class_counts,
        "files": manifest_files,
    }
    (output_dir / "feature_selection.json").write_text(
        json.dumps(selection_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output_dir": str(output_dir),
        "selected_feature_count": len(selected),
        "selected_features": selected,
        "split_window_counts": total_split_counts,
        "split_class_counts": total_class_counts,
        "class_weights": class_weight_values,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
