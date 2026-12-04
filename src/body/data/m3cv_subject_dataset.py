from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def read_h5_array_by_indices(
    h5_file: h5py.File,
    key: str,
    indices: np.ndarray,
) -> np.ndarray:
    """
    h5py 对 fancy indexing 的 indices 通常要求递增。
    这里先排序读取，再恢复原始顺序。
    """
    indices = np.asarray(indices, dtype=np.int64)

    if indices.ndim != 1:
        raise ValueError("indices should be a 1D array.")

    order = np.argsort(indices)
    sorted_indices = indices[order]

    data_sorted = np.asarray(h5_file[key][sorted_indices])

    inverse_order = np.empty_like(order)
    inverse_order[order] = np.arange(len(order))

    return data_sorted[inverse_order]


def normalize_eeg_sample(
    x: np.ndarray,
    mode: str = "sample_channel",
) -> np.ndarray:
    """
    x: [C, T]

    none:
        不做标准化。
    sample_channel:
        每个样本每个通道独立标准化。
    sample:
        每个样本整体标准化。
    """
    x = x.astype(np.float32)

    if mode == "none":
        return x

    if mode == "sample_channel":
        mean = x.mean(axis=-1, keepdims=True)
        std = x.std(axis=-1, keepdims=True) + 1e-8
        return (x - mean) / std

    if mode == "sample":
        mean = x.mean()
        std = x.std() + 1e-8
        return (x - mean) / std

    raise ValueError("Unknown normalize mode: {}".format(mode))


def normalize_eeg_batch(
    x: np.ndarray,
    mode: str = "sample_channel",
) -> np.ndarray:
    """
    x: [B, C, T]
    """
    x = x.astype(np.float32)

    if mode == "none":
        return x

    if mode == "sample_channel":
        mean = x.mean(axis=-1, keepdims=True)
        std = x.std(axis=-1, keepdims=True) + 1e-8
        return (x - mean) / std

    if mode == "sample":
        mean = x.mean(axis=(1, 2), keepdims=True)
        std = x.std(axis=(1, 2), keepdims=True) + 1e-8
        return (x - mean) / std

    raise ValueError("Unknown normalize mode: {}".format(mode))


def load_m3cv_metadata(h5_path: Union[str, Path]) -> Dict[str, np.ndarray]:
    h5_path = Path(h5_path)

    with h5py.File(h5_path, "r") as f:
        metadata = {
            "labels": np.asarray(f["labels"]),
            "sessions": np.asarray(f["sessions"]),
            "sources": np.asarray(f["sources"]),
            "subject_ids": np.asarray(f["subject_ids"]),
            "task": np.asarray(f["task"]),
            "usages": np.asarray(f["usages"]),
        }

    return metadata


def print_subject_summary(h5_path: Union[str, Path]) -> None:
    """
    打印每个 subject 的样本数量，方便你选择 SUBJECT_ID。
    """
    metadata = load_m3cv_metadata(h5_path)
    subject_ids = metadata["subject_ids"]

    unique_subjects, counts = np.unique(subject_ids, return_counts=True)

    pairs = sorted(zip(unique_subjects.tolist(), counts.tolist()), key=lambda x: x[1], reverse=True)

    print("\n========== Subject summary ==========")
    print("subject_id\tcount")
    for sid, cnt in pairs:
        print("{}\t\t{}".format(sid, cnt))


def select_subject_id_with_most_samples(h5_path: Union[str, Path]) -> int:
    metadata = load_m3cv_metadata(h5_path)
    subject_ids = metadata["subject_ids"]

    unique_subjects, counts = np.unique(subject_ids, return_counts=True)
    best_idx = int(np.argmax(counts))

    return int(unique_subjects[best_idx])


def make_m3cv_subject_indices(
    h5_path: Union[str, Path],
    subject_id: int,
    task_id: Optional[int] = None,
    session_id: Optional[int] = None,
    source_id: Optional[int] = None,
    usage_id: Optional[int] = None,
    allowed_labels: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """
    根据 subject_id 以及可选条件筛选样本索引。
    """
    metadata = load_m3cv_metadata(h5_path)

    labels = metadata["labels"]
    sessions = metadata["sessions"]
    sources = metadata["sources"]
    subject_ids = metadata["subject_ids"]
    task = metadata["task"]
    usages = metadata["usages"]

    mask = subject_ids == subject_id

    if task_id is not None:
        mask = mask & (task == task_id)

    if session_id is not None:
        mask = mask & (sessions == session_id)

    if source_id is not None:
        mask = mask & (sources == source_id)

    if usage_id is not None:
        mask = mask & (usages == usage_id)

    if allowed_labels is not None:
        allowed_labels_arr = np.asarray(list(allowed_labels), dtype=labels.dtype)
        mask = mask & np.isin(labels, allowed_labels_arr)

    indices = np.where(mask)[0].astype(np.int64)

    if len(indices) == 0:
        raise ValueError(
            "No samples found for subject_id={}, task_id={}, session_id={}, "
            "source_id={}, usage_id={}, allowed_labels={}.".format(
                subject_id, task_id, session_id, source_id, usage_id, allowed_labels
            )
        )

    return indices


def build_label_mapping(labels: np.ndarray) -> Dict[int, int]:
    """
    将原始 label 映射为 0,1,...,K-1，便于 CrossEntropyLoss 使用。
    """
    unique_labels = sorted(np.unique(labels).astype(int).tolist())
    return {label: i for i, label in enumerate(unique_labels)}


def apply_label_mapping(labels: np.ndarray, label_mapping: Dict[int, int]) -> np.ndarray:
    mapped = [label_mapping[int(v)] for v in labels.tolist()]
    return np.asarray(mapped, dtype=np.int64)


def stratified_split_indices(
    indices: np.ndarray,
    labels: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    按 label 分层划分 train / val / test。

    indices:
        原始样本索引。
    labels:
        与 indices 对齐的标签。
    """
    rng = np.random.RandomState(seed)

    indices = np.asarray(indices, dtype=np.int64)
    labels = np.asarray(labels)

    train_list: List[np.ndarray] = []
    val_list: List[np.ndarray] = []
    test_list: List[np.ndarray] = []

    for label in np.unique(labels):
        label_indices = indices[labels == label].copy()
        rng.shuffle(label_indices)

        n = len(label_indices)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))

        # 避免某一类极少样本导致切分越界
        n_train = min(n_train, n)
        n_val = min(n_val, max(n - n_train, 0))

        train_list.append(label_indices[:n_train])
        val_list.append(label_indices[n_train:n_train + n_val])
        test_list.append(label_indices[n_train + n_val:])

    train_indices = np.concatenate(train_list, axis=0)
    val_indices = np.concatenate(val_list, axis=0)
    test_indices = np.concatenate(test_list, axis=0)

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)

    return train_indices, val_indices, test_indices


class M3CVSubjectDataset(Dataset):
    """
    M3CV 单被试 Dataset。

    每个样本返回:
        x: [64, 200] 或 [1, 64, 200]
        y: 映射后的分类标签
        raw_label: 原始标签
        subject_id
        session
        source
        task
        usage
        index: 原始 h5 样本索引
    """

    def __init__(
        self,
        h5_path: Union[str, Path],
        indices: np.ndarray,
        label_mapping: Optional[Dict[int, int]] = None,
        normalize: str = "sample_channel",
        add_channel_dim: bool = False,
        cache_data: bool = False,
    ):
        self.h5_path = Path(h5_path)
        self.indices = np.asarray(indices, dtype=np.int64)
        self.label_mapping = label_mapping
        self.normalize = normalize
        self.add_channel_dim = bool(add_channel_dim)
        self.cache_data = bool(cache_data)

        if not self.h5_path.exists():
            raise FileNotFoundError(self.h5_path)

        with h5py.File(self.h5_path, "r") as f:
            self.data_shape = tuple(f["data"].shape)

            labels_all = np.asarray(f["labels"])
            sessions_all = np.asarray(f["sessions"])
            sources_all = np.asarray(f["sources"])
            subject_ids_all = np.asarray(f["subject_ids"])
            task_all = np.asarray(f["task"])
            usages_all = np.asarray(f["usages"])

            self.raw_labels = labels_all[self.indices].astype(np.int64)
            self.sessions = sessions_all[self.indices].astype(np.int64)
            self.sources = sources_all[self.indices].astype(np.int64)
            self.subject_ids = subject_ids_all[self.indices].astype(np.int64)
            self.task = task_all[self.indices].astype(np.int64)
            self.usages = usages_all[self.indices].astype(np.int64)

            if self.label_mapping is None:
                self.label_mapping = build_label_mapping(self.raw_labels)

            self.labels = apply_label_mapping(self.raw_labels, self.label_mapping)

            if self.cache_data:
                self.data_cache = read_h5_array_by_indices(f, "data", self.indices).astype(np.float32)
            else:
                self.data_cache = None

        print(
            "M3CVSubjectDataset: {} samples, cache_data={}, normalize={}, add_channel_dim={}".format(
                len(self.indices), self.cache_data, self.normalize, self.add_channel_dim
            )
        )

    def __len__(self) -> int:
        return len(self.indices)

    def _read_x(self, local_idx: int) -> np.ndarray:
        if self.data_cache is not None:
            return self.data_cache[local_idx].astype(np.float32)

        real_idx = int(self.indices[local_idx])
        with h5py.File(self.h5_path, "r") as f:
            x = np.asarray(f["data"][real_idx], dtype=np.float32)

        return x

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        x = self._read_x(idx)
        x = normalize_eeg_sample(x, mode=self.normalize)

        if self.add_channel_dim:
            x = x[None, :, :]

        return {
            "x": torch.tensor(x, dtype=torch.float32),
            "y": torch.tensor(int(self.labels[idx]), dtype=torch.long),
            "raw_label": torch.tensor(int(self.raw_labels[idx]), dtype=torch.long),
            "subject_id": torch.tensor(int(self.subject_ids[idx]), dtype=torch.long),
            "session": torch.tensor(int(self.sessions[idx]), dtype=torch.long),
            "source": torch.tensor(int(self.sources[idx]), dtype=torch.long),
            "task": torch.tensor(int(self.task[idx]), dtype=torch.long),
            "usage": torch.tensor(int(self.usages[idx]), dtype=torch.long),
            "index": torch.tensor(int(self.indices[idx]), dtype=torch.long),
        }


def load_tensor_for_pca(
    h5_path: Union[str, Path],
    indices: np.ndarray,
    max_samples: int = 4096,
    normalize: str = "sample_channel",
    seed: int = 42,
) -> torch.Tensor:
    """
    从训练集索引中抽样若干样本，用于拟合 PCA。
    注意：正式实验中 PCA 只能在训练集上拟合，不能用验证/测试集。
    """
    rng = np.random.RandomState(seed)
    indices = np.asarray(indices, dtype=np.int64)

    if len(indices) > max_samples:
        chosen = rng.choice(indices, size=max_samples, replace=False)
    else:
        chosen = indices.copy()

    with h5py.File(h5_path, "r") as f:
        x_np = read_h5_array_by_indices(f, "data", chosen).astype(np.float32)

    x_np = normalize_eeg_batch(x_np, mode=normalize)
    return torch.tensor(x_np, dtype=torch.float32)