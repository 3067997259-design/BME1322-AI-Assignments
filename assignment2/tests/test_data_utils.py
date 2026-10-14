"""数据读取、展平与清单校验测试（不依赖真实 MNIST 是否已下载）。"""

from __future__ import annotations

import gzip
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from assignment2.data_utils import (                                 # noqa: E402
    _read_idx, find_data_dir, flatten, load_mnist, sha256_of, verify_manifest,
)

MNIST_FILES = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
               "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")


def write_idx(path: Path, arr: np.ndarray, dtype_code: int = 0x08):
    arr = np.asarray(arr)
    payload = arr.astype(np.uint8).tobytes() if dtype_code == 0x08 else arr.tobytes()
    with gzip.open(path, "wb") as f:
        f.write(bytes([0x00, 0x00, dtype_code, arr.ndim]))
        for d in arr.shape:
            f.write(struct.pack(">I", int(d)))
        f.write(payload)


def write_synthetic_mnist(root: Path, *, n_train=60000, n_test=10000, big=True):
    """写一套形状与真实 MNIST 完全一致（但内容随机/全零）的 IDX 文件。

    形状必须对齐，因为 :func:`load_mnist` 会校验；内容用全零以省内存。
    """
    root.mkdir(parents=True, exist_ok=True)
    if big:
        write_idx(root / "train-images-idx3-ubyte.gz", np.zeros((n_train, 28, 28), np.uint8))
        write_idx(root / "train-labels-idx1-ubyte.gz", np.zeros((n_train,), np.uint8))
        write_idx(root / "t10k-images-idx3-ubyte.gz", np.zeros((n_test, 28, 28), np.uint8))
        write_idx(root / "t10k-labels-idx1-ubyte.gz", np.zeros((n_test,), np.uint8))


class TestIdxReader(unittest.TestCase):

    def test_roundtrip_2d(self):
        with tempfile.TemporaryDirectory() as td:
            arr = np.arange(24, dtype=np.uint8).reshape(4, 6)
            path = Path(td) / "x.gz"
            write_idx(path, arr)
            np.testing.assert_array_equal(_read_idx(path), arr)

    def test_roundtrip_3d(self):
        with tempfile.TemporaryDirectory() as td:
            arr = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
            path = Path(td) / "x.gz"
            write_idx(path, arr)
            np.testing.assert_array_equal(_read_idx(path), arr)

    def test_bad_magic_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bad.gz"
            with gzip.open(path, "wb") as f:
                f.write(bytes([0x01, 0x02, 0x03, 0x04]))
            with self.assertRaises(ValueError):
                _read_idx(path)

    def test_truncated_payload_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "short.gz"
            with gzip.open(path, "wb") as f:
                f.write(bytes([0x00, 0x00, 0x08, 0x02]))
                f.write(struct.pack(">I", 10))
                f.write(struct.pack(">I", 10))
                f.write(b"\x00" * 50)          # 应该 100 字节
            with self.assertRaises(ValueError):
                _read_idx(path)


class TestFlatten(unittest.TestCase):

    def test_flattens_3d(self):
        X = np.zeros((7, 28, 28), np.uint8)
        self.assertEqual(flatten(X).shape, (7, 784))

    def test_passthrough_2d(self):
        X = np.zeros((7, 784), np.uint8)
        self.assertEqual(flatten(X).shape, (7, 784))

    def test_rejects_1d(self):
        with self.assertRaises(ValueError):
            flatten(np.zeros(784))


class TestFindDataDir(unittest.TestCase):

    def test_missing_dir_raises_with_guidance(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError) as ctx:
                find_data_dir(Path(td) / "nope")
            self.assertIn("data-dir", str(ctx.exception))

    def test_accepts_parent_directory(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sub = root / "mnist"
            write_synthetic_mnist(sub)
            self.assertEqual(find_data_dir(root), sub)


class TestManifest(unittest.TestCase):

    def test_verify_detects_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            payload = b"hello"
            (root / "f.bin").write_bytes(payload)
            (root / "manifest.json").write_text(json.dumps(
                {"sha256": {"f.bin": "0" * 64}}), encoding="utf-8")
            res = verify_manifest(root, strict=False)
            self.assertEqual(res["checked"], 1)
            self.assertEqual(len(res["mismatched"]), 1)
            with self.assertRaises(ValueError):
                verify_manifest(root, strict=True)

    def test_verify_accepts_correct_hash(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "f.bin").write_bytes(b"hello")
            digest = sha256_of(root / "f.bin")
            (root / "manifest.json").write_text(json.dumps(
                {"sha256": {"f.bin": digest}}), encoding="utf-8")
            res = verify_manifest(root, strict=True)
            self.assertEqual(res["mismatched"], [])
            self.assertEqual(res["checked"], 1)


class TestLoadMnistWithSyntheticData(unittest.TestCase):
    """用形状合法的合成数据走通 load_mnist；不涉及真实 MNIST 下载。"""

    def test_loads_expected_shapes_and_dtypes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "mnist"
            write_synthetic_mnist(root)
            Xtr, ytr, Xte, yte = load_mnist(root, check_sha256=False)
            self.assertEqual(Xtr.shape, (60000, 28, 28))
            self.assertEqual(Xte.shape, (10000, 28, 28))
            self.assertEqual(ytr.shape, (60000,))
            self.assertEqual(yte.shape, (10000,))
            self.assertEqual(Xtr.dtype, np.uint8)
            self.assertEqual(ytr.dtype, np.int64)

    def test_shape_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "mnist"
            root.mkdir(parents=True)
            write_idx(root / "train-images-idx3-ubyte.gz", np.zeros((10, 28, 28), np.uint8))
            write_idx(root / "train-labels-idx1-ubyte.gz", np.zeros((10,), np.uint8))
            write_idx(root / "t10k-images-idx3-ubyte.gz", np.zeros((5, 28, 28), np.uint8))
            write_idx(root / "t10k-labels-idx1-ubyte.gz", np.zeros((5,), np.uint8))
            with self.assertRaises(ValueError):
                load_mnist(root, check_sha256=False)


if __name__ == "__main__":
    unittest.main()
