#!/usr/bin/env python3
"""构建上云上传包（tar.gz）。

为什么不用 tar.exe：实测 Windows 自带 bsdtar 3.8.8 的 glob 形式 --exclude
（如 '*.pyc'、'assignment1/*/__pycache__'）会连带丢掉整批无关文件——
assignment1/configs 与 assignment1/baselines 会被清空。这里改用显式过滤，
并对结果做完整性校验，失败即非零退出。

用法：
    python make_cloud_bundle.py <输出.tar.gz> [仓库根目录]
"""

import sys
import tarfile
from pathlib import Path

# 上传包内允许出现的顶层内容
INCLUDE_ROOTS = ("assignment1", "CLAUDE.md", "README.md")

# 不上传：本地 venv、训练运行产物、字节码、跑速实验里的一次性检查点
EXCLUDE_DIRS = {
    ".venv-training",
    "runs",
    "__pycache__",
    "training-speed",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo"}

# 关键文件校验表：缺任何一个都判失败
REQUIRED = (
    "assignment1/configs/training/smoke.json",
    "assignment1/configs/training/rtx3060-pilot.json",
    "assignment1/configs/training/rtx3060-pilot-03.json",
    "assignment1/configs/training/rtx3060-pilot-04.json",
    "assignment1/configs/training/a10-pilot-01.json",
    "assignment1/configs/training/a10-pilot-02.json",
    "assignment1/configs/training/b1-opponent-stage-v2.json",
    "assignment1/baselines/b0/manifest.json",
    "assignment1/baselines/b1/manifest.json",
    "assignment1/baselines/b0/gomoku_ai.py",
    "assignment1/baselines/b1/gomoku_ai.py",
    "assignment1/vendor/arena.py",
    "assignment1/vendor/README.md",
    "assignment1/random_ai.py",
    "assignment1/gomoku_ai.py",
    "assignment1/verify_cloud_env.py",
    "assignment1/make_cloud_bundle.py",
    "assignment1/CLOUD_TRAINING_ASSESSMENT.md",
    "CLAUDE.md",
    "README.md",
)


def wanted(rel: Path) -> bool:
    if any(part in EXCLUDE_DIRS for part in rel.parts):
        return False
    if rel.suffix in EXCLUDE_SUFFIXES:
        return False
    return not any(part in EXCLUDE_DIRS for part in rel.parts)


def collect(root: Path):
    files, skipped = [], []
    for item in INCLUDE_ROOTS:
        target = root / item
        if not target.exists():
            continue
        if target.is_file():
            files.append(Path(item))
            continue
        for path in sorted(target.rglob("*")):
            rel = path.relative_to(root)
            if not wanted(rel):
                continue
            if path.is_file():
                files.append(rel)
            elif not path.is_dir():
                skipped.append((rel, "not a regular file"))
    return files, skipped


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1]).resolve()
    root = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else Path.cwd().resolve()

    files, skipped = collect(root)
    added, failed = [], []
    with tarfile.open(out, "w:gz") as tar:
        for rel in files:
            try:
                tar.add(root / rel, arcname=str(rel))
                added.append(str(rel).replace("\\", "/"))
            except Exception as exc:                      # noqa: BLE001
                failed.append((str(rel), repr(exc)))

    names = set(added)
    missing = [p for p in REQUIRED if p not in names]
    print(f"root    : {root}")
    print(f"output  : {out}")
    print(f"size    : {out.stat().st_size / 2**20:.2f} MB")
    print(f"entries : {len(names)}")
    if skipped:
        print(f"skipped : {len(skipped)} (not regular files)")
    if failed:
        print(f"FAILED  : {len(failed)}")
        for rel, exc in failed[:10]:
            print(f"    {rel}: {exc}")
    if missing:
        print(f"MISSING : {len(missing)} required files")
        for p in missing:
            print(f"    {p}")
    ok = not missing and not failed
    print("RESULT  :", "OK" if ok else "INCOMPLETE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
