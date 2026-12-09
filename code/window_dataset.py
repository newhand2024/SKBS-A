from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import ConcatDataset, Dataset


NUMERIC_FEATURES = [
    "Packet Length Mean",
    "Bwd Packet Length Min",
    "CWE Flag Count",
    "Flow IAT Mean",
    "Fwd Packet Length Mean",
    "Max Packet Length",
    "Down/Up Ratio",
    "Fwd Packet Length Std",
    "Bwd Packet Length Mean",
    "Avg Bwd Segment Size",
    "Fwd IAT Mean",
    "Avg Fwd Segment Size",
    "RST Flag Count",
    "ACK Flag Count",
    "Packet Length Std",
]


class WindowShardDataset(Dataset[tuple[Tensor, Tensor]]):
    """从单个内存映射 NPY 分片按索引读取窗口。"""

    def __init__(
        self,
        x_path: str | Path,
        y_path: str | Path,
        multiplier: NDArray[np.float32],
        offset: NDArray[np.float32],
        *,
        num_features: int = 18,
        numeric_feature_count: int = 15,
        index_path: str | Path | None = None,
        indices: NDArray[np.integer[Any]] | None = None,
        start: int = 0,
        end: int | None = None,
    ) -> None:
        super().__init__()
        if index_path is not None and indices is not None:
            raise ValueError("index_path 和 indices 只能设置一个")

        self.x_path = Path(x_path)
        self.y_path = Path(y_path)
        self.index_path = Path(index_path) if index_path is not None else None
        self.explicit_indices = (
            np.asarray(indices, dtype=np.int64) if indices is not None else None
        )
        self.start = start
        self.end = end
        self.multiplier = np.asarray(multiplier, dtype=np.float32)
        self.offset = np.asarray(offset, dtype=np.float32)
        self.num_features = int(num_features)
        self.numeric_feature_count = int(numeric_feature_count)
        self._x: NDArray[np.float32] | None = None
        self._y: NDArray[np.uint8] | None = None
        self._disk_indices: NDArray[np.uint32] | None = None

        x, y = self._open_arrays()
        if x.ndim != 3 or x.shape[-1] != self.num_features:
            raise ValueError(
                f"X 必须为 (samples, window, {self.num_features})：{self.x_path}"
            )
        if y.ndim != 1 or len(y) != len(x):
            raise ValueError(f"X/y 形状不一致：{self.x_path}，{self.y_path}")
        expected = (self.numeric_feature_count,)
        if self.multiplier.shape != expected or self.offset.shape != expected:
            raise ValueError(
                f"标准化仿射参数必须各包含{self.numeric_feature_count}个值"
            )
        if self.end is None:
            self.end = len(x)
        if not 0 <= self.start <= self.end <= len(x):
            raise ValueError("窗口范围越界")

    def _open_arrays(self) -> tuple[NDArray[np.float32], NDArray[np.uint8]]:
        if self._x is None:
            self._x = np.load(self.x_path, mmap_mode="r")
        if self._y is None:
            self._y = np.load(self.y_path, mmap_mode="r")
        if self.index_path is not None and self._disk_indices is None:
            self._disk_indices = np.load(self.index_path, mmap_mode="r")
        return self._x, self._y

    def __len__(self) -> int:
        if self.explicit_indices is not None:
            return len(self.explicit_indices)
        if self.index_path is not None:
            self._open_arrays()
            if self._disk_indices is None:
                raise RuntimeError("训练索引加载失败")
            return len(self._disk_indices)
        if self.end is None:
            raise RuntimeError("数据集结束位置未初始化")
        return self.end - self.start

    def __getitem__(self, item: int) -> tuple[Tensor, Tensor]:
        x_array, y_array = self._open_arrays()
        if item < 0:
            item += len(self)
        if not 0 <= item < len(self):
            raise IndexError(item)

        if self.explicit_indices is not None:
            window_index = int(self.explicit_indices[item])
        elif self.index_path is not None:
            if self._disk_indices is None:
                raise RuntimeError("训练索引加载失败")
            window_index = int(self._disk_indices[item])
        else:
            window_index = self.start + item

        window = np.asarray(x_array[window_index], dtype=np.float32).copy()
        count = self.numeric_feature_count
        window[:, :count] = window[:, :count] * self.multiplier + self.offset
        label = int(y_array[window_index])
        return torch.from_numpy(window), torch.tensor(label, dtype=torch.long)

    def __getstate__(self) -> dict[str, Any]:
        """Windows 多进程 DataLoader 只序列化路径，不复制内存映射。"""
        state = self.__dict__.copy()
        state["_x"] = None
        state["_y"] = None
        state["_disk_indices"] = None
        return state


def load_manifest(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_manifest_file(
    declared_path: str | Path,
    manifest_dir: Path,
    *,
    window_data: bool,
) -> Path:
    """Resolve manifest paths after moving a prepared dataset to another host."""
    path = Path(declared_path)
    if path.is_file():
        return path

    # A Windows absolute path is not split into components on Linux, so normalize
    # separators before extracting the file name.
    file_name = Path(str(declared_path).replace("\\", "/")).name
    candidates = [manifest_dir / file_name]
    if window_data:
        candidates.insert(0, manifest_dir.parent / "滑动窗口_K20_S5" / file_name)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    searched = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"Cannot locate manifest file {declared_path!s}; searched: {searched}"
    )


def feature_layout(manifest: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return numeric and protocol feature names with legacy-manifest fallback."""
    numeric = manifest.get("numeric_feature_names")
    protocol = manifest.get("protocol_feature_names")
    if numeric is None:
        numeric = NUMERIC_FEATURES
    if protocol is None:
        protocol = ["Protocol_0", "Protocol_6", "Protocol_17"]
    numeric_names = [str(name) for name in numeric]
    protocol_names = [str(name) for name in protocol]
    if not numeric_names or len(protocol_names) != 3:
        raise ValueError("清单必须包含至少1个数值特征和3个Protocol特征")
    return numeric_names, protocol_names


def affine_parameters(
    manifest: dict[str, Any],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    numeric_names, _ = feature_layout(manifest)
    correction = manifest["train_only_standardization"][
        "existing_window_affine_correction"
    ]
    multiplier = np.asarray(
        [correction[name]["multiplier"] for name in numeric_names],
        dtype=np.float32,
    )
    offset = np.asarray(
        [correction[name]["offset"] for name in numeric_names],
        dtype=np.float32,
    )
    return multiplier, offset


def sampled_validation_indices(
    y_path: str | Path,
    start: int,
    end: int,
    *,
    attack_to_normal: int = 10,
    minimum_attacks: int = 1_000,
    seed: int = 42,
) -> NDArray[np.int64]:
    """保留全部正常验证窗口，并分层抽取攻击窗口以加快每轮验证。"""
    labels = np.load(y_path, mmap_mode="r")
    section = np.asarray(labels[start:end])
    normal = np.flatnonzero(section == 0).astype(np.int64) + start
    attack = np.flatnonzero(section == 1).astype(np.int64) + start
    target = min(len(attack), max(len(normal) * attack_to_normal, minimum_attacks))
    rng = np.random.default_rng(seed)
    if target < len(attack):
        attack = rng.choice(attack, size=target, replace=False)
    selected = np.concatenate([normal, attack]).astype(np.int64, copy=False)
    rng.shuffle(selected)
    return selected


def create_datasets(
    manifest_path: str | Path,
    *,
    sampled_validation: bool = True,
    validation_attack_to_normal: int = 10,
    validation_minimum_attacks_per_file: int = 1_000,
) -> tuple[
    ConcatDataset[tuple[Tensor, Tensor]],
    ConcatDataset[tuple[Tensor, Tensor]],
    ConcatDataset[tuple[Tensor, Tensor]],
]:
    """根据清单创建训练、验证和完整测试数据集。"""
    manifest_file = Path(manifest_path).resolve()
    manifest = load_manifest(manifest_file)
    manifest_dir = manifest_file.parent
    multiplier, offset = affine_parameters(manifest)
    numeric_names, protocol_names = feature_layout(manifest)
    numeric_feature_count = len(numeric_names)
    num_features = numeric_feature_count + len(protocol_names)
    seed = int(manifest["seed"])
    train_shards: list[Dataset[tuple[Tensor, Tensor]]] = []
    validation_shards: list[Dataset[tuple[Tensor, Tensor]]] = []
    test_shards: list[Dataset[tuple[Tensor, Tensor]]] = []

    for file_number, file_info in enumerate(manifest["files"]):
        x_path = resolve_manifest_file(
            file_info["x_windows"], manifest_dir, window_data=True
        )
        y_path = resolve_manifest_file(
            file_info["y_windows"], manifest_dir, window_data=True
        )
        train_indices_path = resolve_manifest_file(
            file_info["train_indices"], manifest_dir, window_data=False
        )
        common = {
            "x_path": x_path,
            "y_path": y_path,
            "multiplier": multiplier,
            "offset": offset,
            "num_features": num_features,
            "numeric_feature_count": numeric_feature_count,
        }
        train_shards.append(
            WindowShardDataset(
                **common,
                index_path=train_indices_path,
            )
        )

        validation_start, validation_end = file_info["ranges"]["validation"]
        if sampled_validation:
            indices = sampled_validation_indices(
                y_path,
                validation_start,
                validation_end,
                attack_to_normal=validation_attack_to_normal,
                minimum_attacks=validation_minimum_attacks_per_file,
                seed=seed + file_number,
            )
            validation_shards.append(WindowShardDataset(**common, indices=indices))
        else:
            validation_shards.append(
                WindowShardDataset(
                    **common,
                    start=validation_start,
                    end=validation_end,
                )
            )

        test_start, test_end = file_info["ranges"]["test"]
        test_shards.append(
            WindowShardDataset(**common, start=test_start, end=test_end)
        )

    return (
        ConcatDataset(train_shards),
        ConcatDataset(validation_shards),
        ConcatDataset(test_shards),
    )


def class_weights(manifest_path: str | Path) -> Tensor:
    manifest = load_manifest(manifest_path)
    weights = manifest["training_balance"]["cross_entropy_class_weights"]
    return torch.tensor(weights, dtype=torch.float32)
