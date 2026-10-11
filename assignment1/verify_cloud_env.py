#!/usr/bin/env python3
"""云 GPU 实例初始化自检（只读探测，不训练、不改仓库文件）。

用法（在仓库根目录）：
    python assignment1/verify_cloud_env.py
    python assignment1/verify_cloud_env.py --expect-gpu     # GPU 实例：显卡不通过就判 FAIL

设计意图：在 PAI-DSW 上把「环境是否能把本仓库跑起来」一次问清楚，
避免把环境问题误读成训练结果。所有检查都是新标签，不覆盖任何既有文件。
"""

import argparse
import json
import multiprocessing as mp
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"


def report(status, name, detail=""):
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    return status


def _spawn_probe(q):
    """必须是模块级函数，否则 spawn 无法 pickle。"""
    q.put(f"child-ok pid={os.getpid()}")


def check_platform():
    statuses = []
    statuses.append(report(OK, "python", f"{platform.python_version()} ({sys.executable})"))
    statuses.append(report(OK, "platform", platform.platform()))
    statuses.append(report(OK, "cpu_count", str(os.cpu_count())))
    if sys.version_info < (3, 12):
        statuses.append(report(FAIL, "python >= 3.12", "过旧，本仓库未在此版本验证"))
    return statuses


def check_repo():
    statuses = []
    root = Path(__file__).resolve().parents[1]
    statuses.append(report(OK, "repo_root", str(root)))
    if root.name == "BME1322-AI-Assignments":
        statuses.append(report(OK, "repo_dir_name", "符合相对路径硬约束"))
    else:
        statuses.append(report(WARN, "repo_dir_name",
                              f"目录名是 {root.name!r}，配置按仓库根相对路径解析，"
                              "重命名为 BME1322-AI-Assignments 更稳"))
    cwd = Path.cwd().resolve()
    if cwd == root:
        statuses.append(report(OK, "cwd == repo_root", "与 PLAN 的启动方式一致"))
    else:
        statuses.append(report(WARN, "cwd != repo_root",
                              f"当前在 {cwd}；请 cd 到 {root} 再执行训练命令"))
    for rel in ("assignment1/training/cli.py", "assignment1/gomoku_ai.py",
                "assignment1/configs/training/smoke.json",
                "assignment1/baselines/b1/manifest.json"):
        statuses.append(report(OK if (root / rel).is_file() else FAIL, f"exists {rel}"))
    return statuses


def check_persistence(root):
    statuses = []
    probe = Path(tempfile.mkdtemp(prefix="dsh-persist-probe-"))
    marker = probe / "probe.txt"
    marker.write_text("probe", encoding="utf-8")
    statuses.append(report(OK, "tempfile writable", str(probe)))
    under_workspace = "/mnt/workspace" in str(root)
    statuses.append(report(
        OK if under_workspace else WARN,
        "repo under /mnt/workspace",
        str(root) if under_workspace else
        "仓库不在 /mnt/workspace 下；免费实例重启后容器内数据会丢，建议把仓库放到持久卷"))
    usage = shutil.disk_usage(str(root))
    statuses.append(report(OK, "disk_free_repo",
                           f"{usage.free / 2**30:.1f} GiB free (注意 df 在 NFS 上会显示集群总量)"))
    return statuses


def check_torch(expect_gpu):
    statuses = []
    try:
        import torch
    except Exception as exc:                                  # noqa: BLE001
        return [report(FAIL, "import torch", repr(exc))]
    statuses.append(report(OK, "torch", torch.__version__))
    statuses.append(report(OK, "cuda_build", str(torch.version.cuda)))
    available = bool(torch.cuda.is_available())
    statuses.append(report(OK if available else (FAIL if expect_gpu else WARN),
                           "cuda.is_available", str(available)))
    if available:
        try:
            statuses.append(report(OK, "device", torch.cuda.get_device_name(0)))
            props = torch.cuda.get_device_properties(0)
            statuses.append(report(OK, "capability", f"sm_{props.major}{props.minor}"))
            vram = props.total_memory / 2**30
            statuses.append(report(OK if vram >= 4 else WARN, "vram", f"{vram:.1f} GiB"))
        except Exception as exc:                              # noqa: BLE001
            statuses.append(report(FAIL, "device_probe", repr(exc)))
        try:
            statuses.append(report(OK, "cudnn.enabled", str(torch.backends.cudnn.enabled)))
        except Exception as exc:                              # noqa: BLE001
            statuses.append(report(WARN, "cudnn.enabled", repr(exc)))
        for name in ("cudnn.allow_tf32", "cuda.matmul.allow_tf32"):
            try:
                obj = torch.backends.cudnn if name.startswith("cudnn") else torch.backends.cuda.matmul
                statuses.append(report(OK, name, str(getattr(obj, "allow_tf32"))))
            except Exception as exc:                          # noqa: BLE001
                statuses.append(report(WARN, name, repr(exc)))
        # 共享推理后端依赖 CUDA Graph；在 Linux/HIP 上并非总能捕获。
        try:
            graph = torch.cuda.CUDAGraph()
            buf = torch.zeros(2, 5, 15, 15, device="cuda")
            with torch.cuda.graph(graph):
                _ = buf * 2
            statuses.append(report(OK, "CUDA Graph capture", "可用（共享推理后端所需）"))
        except Exception as exc:                              # noqa: BLE001
            statuses.append(report(FAIL, "CUDA Graph capture",
                                   f"{type(exc).__name__}: {exc}"))
    try:
        import numpy
        statuses.append(report(OK, "numpy", numpy.__version__))
    except Exception as exc:                                  # noqa: BLE001
        statuses.append(report(FAIL, "import numpy", repr(exc)))
    return statuses


def check_spawn():
    """训练用真实 spawn 子进程；Windows 与 Linux 行为不同，必须实测。"""
    statuses = []
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_spawn_probe, args=(q,))
    proc.start()
    try:
        msg = q.get(timeout=60)
    finally:
        proc.join(timeout=30)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=10)
    statuses.append(report(OK, "spawn start_method", str(ctx.get_start_method())))
    statuses.append(report(OK if proc.exitcode == 0 else FAIL, "spawn handshake",
                           f"exitcode={proc.exitcode} msg={msg!r}"))
    return statuses


def check_cli(root):
    statuses = []
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "assignment1.training.cli", "--help"],
            cwd=str(root), capture_output=True, text=True, encoding="utf-8", timeout=300)
    except Exception as exc:                                  # noqa: BLE001
        return [report(FAIL, "cli --help", repr(exc))]
    out = (proc.stdout or "") + (proc.stderr or "")
    found = [name for name in ("doctor", "smoke", "benchmark", "train", "teacher", "b1-stage")
             if name in out]
    statuses.append(report(OK if proc.returncode == 0 and len(found) >= 5 else FAIL,
                           "cli --help", f"exit={proc.returncode} subcommands={found}"))
    return statuses


def main():
    parser = argparse.ArgumentParser(description="云 GPU 实例初始化自检")
    parser.add_argument("--expect-gpu", action="store_true",
                        help="GPU 实例：CUDA 不可用即判 FAIL")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    print("=" * 66)
    print("云实例初始化自检 — 只读探测，不训练")
    print("=" * 66)

    statuses = []
    statuses += check_platform()
    statuses += check_repo()
    statuses += check_persistence(root)
    statuses += check_torch(args.expect_gpu)
    statuses += check_spawn()
    statuses += check_cli(root)

    fails = statuses.count(FAIL)
    warns = statuses.count(WARN)
    print("=" * 66)
    print(f"SUMMARY ok={len(statuses) - fails - warns} warn={warns} fail={fails}")
    if fails:
        print("结论：环境未就绪。请把上面的 FAIL 行原样发回来，先别启动训练。")
    else:
        print("结论：环境就绪，可以进入 doctor / smoke。")
    print("=" * 66)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
