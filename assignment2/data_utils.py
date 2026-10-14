"""BME1322 Assignment 2 —— 数据读取与校验工具。

课程随讲义发布的数据包为 ``assignment2-data/mnist/``，内含标准 MNIST 的四个
IDX gzip 文件、课程提供的 ``mnist_loader.py`` 与记录 SHA-256 的 ``manifest.json``。

本模块负责：

1. 自动定位数据目录（``--data-dir`` → 环境变量 → 仓库内约定位置）；
2. 优先复用课程提供的 ``mnist_loader.py``，缺失时退回到本模块自带的等价读取器；
3. 按 ``manifest.json`` 校验四个文件的 SHA-256，防止用错数据；
4. 把 ``(n, 28, 28)`` 的原始图像展平成协议要求的 ``(n, 784)`` 矩阵。

注意：MNIST 原始数据文件不进入课程仓库（见 ``.gitignore``）。
"""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import struct
from pathlib import Path

import numpy as np

__all__ = [
    "find_data_dir",
    "load_mnist",
    "verify_manifest",
    "sha256_of",
    "flatten",
]

#: 四个数据文件名与期望形状。
_EXPECTED_SHAPES = {
    "train-images-idx3-ubyte.gz": (60000, 28, 28),
    "train-labels-idx1-ubyte.gz": (60000,),
    "t10k-images-idx3-ubyte.gz": (10000, 28, 28),
    "t10k-labels-idx1-ubyte.gz": (10000,),
}

#: 相对仓库根目录的候选取值顺序。
_CANDIDATES = (
    "assignment2-data/mnist",
    "assignment2/data/mnist",
    "data/mnist",
)


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def find_data_dir(explicit: str | os.PathLike | None = None) -> Path:
    """按优先级定位 MNIST 数据目录；找不到时抛出带指引的异常。"""
    tried: list[str] = []
    if explicit:
        p = Path(explicit)
        tried.append(str(p))
        if (p / "train-images-idx3-ubyte.gz").is_file():
            return p
        # 允许直接传 assignment2-data/ 这样的上级目录
        for sub in ("mnist", "assignment2-data/mnist"):
            if (p / sub / "train-images-idx3-ubyte.gz").is_file():
                return p / sub
        raise FileNotFoundError(
            f"在 --data-dir={p} 下找不到 MNIST 数据文件。\n已尝试：{tried}"
        )

    env = os.environ.get("MNIST_DATA_DIR")
    if env:
        p = Path(env)
        tried.append(str(p))
        if (p / "train-images-idx3-ubyte.gz").is_file():
            return p

    root = _repo_root()
    for rel in _CANDIDATES:
        p = root / rel
        tried.append(str(p))
        if (p / "train-images-idx3-ubyte.gz").is_file():
            return p

    raise FileNotFoundError(
        "未找到 MNIST 数据目录。请用 --data-dir 指定，"
        "或把课程数据包解压到仓库根的 assignment2-data/mnist/。\n已尝试：\n  "
        + "\n  ".join(tried)
    )


def _read_idx(path: Path) -> np.ndarray:
    """读取标准 IDX 格式（与课程提供的最简读取器等价）。"""
    with gzip.open(path, "rb") as f:
        magic = f.read(4)
        if len(magic) != 4 or magic[0:2] != b"\x00\x00":
            raise ValueError(f"非法的 IDX 头：{path}")
        dtype_code, ndim = magic[2], magic[3]
        dtype_map = {
            0x08: np.uint8,
            0x09: np.int8,
            0x0B: np.dtype(">i2"),
            0x0C: np.dtype(">i4"),
            0x0D: np.dtype(">f4"),
            0x0E: np.dtype(">f8"),
        }
        if dtype_code not in dtype_map:
            raise ValueError(f"不支持的 IDX 元素类型 {dtype_code:#04x}：{path}")
        dims = [struct.unpack(">I", f.read(4))[0] for _ in range(ndim)]
        data = f.read()
        if len(data) != int(np.prod(dims)):
            raise ValueError(f"{path} 数据长度不符：期望 {int(np.prod(dims))}，实际 {len(data)}")
        return np.frombuffer(data, dtype=dtype_map[dtype_code]).reshape(dims)


def _load_with_course_loader(data_dir: Path):
    """若数据目录里带有课程提供的 ``mnist_loader.py``，优先使用它。"""
    loader_path = data_dir / "mnist_loader.py"
    if not loader_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_course_mnist_loader", loader_path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception:
        return None
    fn = getattr(module, "load_mnist", None)
    if not callable(fn):
        return None
    try:
        return fn(str(data_dir))
    except Exception:
        return None


def load_mnist(data_dir: str | os.PathLike | None = None, *, check_sha256: bool = True):
    """加载 MNIST，返回 ``(X_train, y_train, X_test, y_test)``。

    图像保持原样的 ``(n, 28, 28)`` ``uint8`` 张量（由调用方决定是否展平），
    标签为 ``int64``。
    """
    data_dir = Path(data_dir) if data_dir is not None else find_data_dir()

    if check_sha256:
        verify_manifest(data_dir, strict=False)

    loaded = _load_with_course_loader(data_dir)
    if loaded is not None:
        X_train, y_train, X_test, y_test = loaded
    else:
        X_train = _read_idx(data_dir / "train-images-idx3-ubyte.gz")
        y_train = _read_idx(data_dir / "train-labels-idx1-ubyte.gz")
        X_test = _read_idx(data_dir / "t10k-images-idx3-ubyte.gz")
        y_test = _read_idx(data_dir / "t10k-labels-idx1-ubyte.gz")

    for name, arr in (
        ("train-images-idx3-ubyte.gz", X_train),
        ("train-labels-idx1-ubyte.gz", y_train),
        ("t10k-images-idx3-ubyte.gz", X_test),
        ("t10k-labels-idx1-ubyte.gz", y_test),
    ):
        want = _EXPECTED_SHAPES[name]
        if tuple(arr.shape) != want:
            raise ValueError(f"{name} 形状异常：{arr.shape}，期望 {want}")

    return (
        np.ascontiguousarray(X_train, dtype=np.uint8),
        np.asarray(y_train, dtype=np.int64).ravel(),
        np.ascontiguousarray(X_test, dtype=np.uint8),
        np.asarray(y_test, dtype=np.int64).ravel(),
    )


def flatten(X: np.ndarray) -> np.ndarray:
    """把 ``(n, 28, 28)`` 展平成协议要求的 ``(n, 784)``。"""
    X = np.asarray(X)
    if X.ndim == 3:
        return X.reshape(X.shape[0], -1)
    if X.ndim == 2:
        return X
    raise ValueError(f"无法展平 shape={X.shape} 的数组")


def sha256_of(path: str | os.PathLike) -> str:
    """分块计算文件的 SHA-256。"""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(data_dir: str | os.PathLike, *, strict: bool = True) -> dict:
    """按 ``manifest.json`` 校验数据文件哈希。

    :param strict: 为 True 时哈希不符直接抛错；为 False 时只返回结果，由调用方决定。
    :return: ``{"checked": n, "mismatched": [...], "missing": [...], "skipped": bool}``
    """
    data_dir = Path(data_dir)
    manifest_path = data_dir / "manifest.json"
    result = {"checked": 0, "mismatched": [], "missing": [], "skipped": False}
    if not manifest_path.is_file():
        result["skipped"] = True
        if strict:
            raise FileNotFoundError(f"缺少 manifest.json：{manifest_path}")
        return result

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes = manifest.get("sha256", {})
    for name, expected in hashes.items():
        path = data_dir / name
        if not path.is_file():
            result["missing"].append(name)
            continue
        actual = sha256_of(path)
        result["checked"] += 1
        if actual.lower() != str(expected).lower():
            result["mismatched"].append(
                {"file": name, "expected": expected, "actual": actual}
            )

    if strict and (result["mismatched"] or result["missing"]):
        raise ValueError(f"MNIST 数据校验失败：{result}")
    return result
