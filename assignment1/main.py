# -*- coding: utf-8 -*-
"""main.py — Assignment 1 程序入口（从仓库根目录 `python -m assignment1.main`）。

本入口负责解析参数并启动 GUI。基础版的 GUI 在 P3 由 `gui.py` 提供；此前调用
给清晰指引而不是静默失败。参数配置与 PLAN.md §4.1 要求一致：
校验整数 N/K、`3 ≤ K ≤ N`、正数时限；不硬编码 15/五连。
"""

import argparse
import sys


def build_parser():
    p = argparse.ArgumentParser(
        prog="assignment1",
        description="广义五子棋：人人/人机/机机 (GUI)")
    p.add_argument("--board", type=int, default=15, help="棋盘边长 N（默认 15，题面 5–15）")
    p.add_argument("--win", type=int, default=5, help="连珠数 K（默认 5，满足 3≤K≤N）")
    p.add_argument("--time", type=float, default=5.0, help="每步时限秒（默认 5.0）")
    p.add_argument("--mode", choices=["hh", "hv", "vv"], default=None,
                   help="开局即选模式：人人/人机/机机；缺省在 GUI 里设置")
    p.add_argument("--no-gui", action="store_true", help="不启动 GUI（占位，调试用）")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    # 配置校验（§4.1）
    if not (3 <= args.win <= args.board):
        raise SystemExit(f"error: require 3<=win<=board, got win={args.win} board={args.board}")
    if args.time <= 0:
        raise SystemExit(f"error: --time must be > 0, got {args.time}")

    if args.no_gui:
        print("[assignment1] no-gui placeholder：规则与协议已就绪；GUI 见 P3。")
        return 0
    try:
        from . import gui
    except Exception as exc:  # GUI 尚未实现或平台无 Tk
        raise SystemExit(
            "[assignment1] GUI 尚未可用（P3）；请先用 --no-gui 或 tests 验证。"
            f"\n  原因：{exc!r}")
    return gui.run(args)


if __name__ == "__main__":
    sys.exit(main())
