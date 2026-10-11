# -*- coding: utf-8 -*-
"""gui.py — Assignment 1 基础版的 Tkinter 界面（PLAN.md §6）。

规则：
- 三种模式（人人/人机/机机）共用同一 `gomoku_game.GameState` 控制器。
- AI 一律在独立 worker 进程中运行（§6.2，`ai_runner.AIWorker`），
  主进程通过队列收结果，所有 Tk 控件只由主线程操作（不在主线程等待搜索）。
- 超时/异常/非法按题面判该 AI 负；New game/stop/close 清理 worker 不阻塞窗口。
- 经验性的 UI 尺寸及节奏为可选实施细节（不是题面规定），以可用为帅；
  详细验收看 §8.2 手工清单。
"""

import math
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .gomoku_game import GameState, GameError, \
    REASON_WIN, REASON_BOARD_FULL, REASON_TIMEOUT, REASON_EXCEPTION, \
    REASON_ILLEGAL, REASON_STOPPED
from .gomoku_ai import opponent_of as _opp_ext
from .gomoku_ai import EMPTY, BLACK, WHITE
from . import ai_runner
from .records import make_record, save_record, source_identity


STONE_COLORS = {BLACK: "#111111", WHITE: "#f4f4f4"}
BACKGROUND = "#dcc09a"
LINE_COLOR = "#3a2412"
HILITE_LAST = "#e53935"


class GomokuGUI:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.root.title("BME1322 广义五子棋（基础版）")
        self.game = None
        self.game_id = 0
        self.turn_id = 0
        self.mode = "hh"            # hh: 人人 / hv: 人机 / vv: 机机
        self.human_plays_black = True
        self.workers = {}           # player -> ai_runner.AIWorker
        self._pending_search = None  # (player, worker, game_id, turn_id, deadline)
        self._poll_handle = None
        self._game_time = 5.0
        self.record_meta = {}
        self._board_canvas = None
        self._stone_items = {}      # (r,c) -> canvas item
        self._winning_line_items = []
        self._cell_items = {}
        self._build_ui()
        self._reset_geometry_vars()
        self._bind_close()
        self._init_from_args(args)
        if args.mode:
            # main 传入 --mode 时直接按该模式开局
            self._apply_config_and_start(args.mode)
        else:
            self._apply_config_and_start("hh")

    def _init_from_args(self, args):
        """用 main.py 传入的 --board/--win/--time 预设 UI 的默认值。"""
        try:
            self.n_var.set(int(args.board))
            self.k_var.set(int(args.win))
            self.time_var.set(float(args.time))
        except Exception:
            pass  # 保留 UI 默认

    # ---------------- UI 构造 ----------------
    def _build_ui(self):
        main = ttk.Frame(self.root, padding=6)
        main.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        side = ttk.Frame(main)
        side.grid(row=0, column=1, sticky="ns", padx=(8, 0))

        # 设置
        box = ttk.LabelFrame(side, text="新局设置", padding=6)
        box.pack(fill="x", pady=(0, 6))
        ttk.Label(box, text="模式").grid(row=0, column=0, sticky="w")
        self.mode_var = tk.StringVar(value="hv")
        ttk.Combobox(box, textvariable=self.mode_var, state="readonly",
                     values=["人人", "人机", "机机"], width=6).grid(row=0, column=1)
        self.mode_var.set("人机")

        ttk.Label(box, text="N").grid(row=1, column=0, sticky="w")
        self.n_var = tk.IntVar(value=15)
        ttk.Combobox(box, textvariable=self.n_var, state="readonly",
                     values=list(range(5, 16)), width=6).grid(row=1, column=1)
        ttk.Label(box, text="K").grid(row=2, column=0, sticky="w")
        self.k_var = tk.IntVar(value=5)
        ttk.Spinbox(box, textvariable=self.k_var, from_=3, to=15, width=7).grid(row=2, column=1)
        ttk.Label(box, text="每步时限(秒)").grid(row=3, column=0, sticky="w")
        self.time_var = tk.DoubleVar(value=5.0)
        ttk.Spinbox(box, textvariable=self.time_var, from_=0.1, to=60.0,
                    increment=0.5, width=8).grid(row=3, column=1)

        self.human_color_var = tk.StringVar(value="黑")
        ttk.Label(box, text="人机：人类执").grid(row=4, column=0, sticky="w")
        ttk.Combobox(box, textvariable=self.human_color_var, state="readonly",
                     values=["黑", "白"], width=6).grid(row=4, column=1)

        ttk.Button(box, text="新局", command=self._on_new_game) \
            .grid(row=5, column=0, columnspan=2, pady=(6, 0))

        self.stop_button = ttk.Button(side, text="停止本局", command=self._on_stop)
        self.stop_button.pack(fill="x", pady=(0, 6))
        ttk.Button(side, text="导出棋谱", command=self._on_export).pack(fill="x", pady=(0,6))

        # AI 选择
        aibox = ttk.LabelFrame(side, text="AI 选择", padding=6)
        aibox.pack(fill="x", pady=(0, 6))
        ttk.Label(aibox, text="黑方").grid(row=0, column=0, sticky="w")
        self.ai_black_var = tk.StringVar(value="基础搜索AI")
        ttk.Combobox(aibox, textvariable=self.ai_black_var, state="readonly",
                     values=list(ai_runner._AI_PRESETS)+["本地协议文件..."], width=14).grid(row=0, column=1)
        ttk.Label(aibox, text="白方").grid(row=1, column=0, sticky="w")
        self.ai_white_var = tk.StringVar(value="基础搜索AI")
        ttk.Combobox(aibox, textvariable=self.ai_white_var, state="readonly",
                     values=list(ai_runner._AI_PRESETS)+["本地协议文件..."], width=14).grid(row=1, column=1)

        # 状态区
        st = ttk.LabelFrame(side, text="状态", padding=6)
        st.pack(fill="x", pady=(0, 6))
        self.status_var = tk.StringVar(value="请选择并点击 [新局]")
        ttk.Label(st, textvariable=self.status_var, wraplength=240) \
            .pack(anchor="w")
        self.info_var = tk.StringVar(value="")
        ttk.Label(st, textvariable=self.info_var, wraplength=240) \
            .pack(anchor="w")

        # 棋盘画布
        self._board_canvas = tk.Canvas(main, bg=BACKGROUND, highlightthickness=0)
        self._board_canvas.grid(row=0, column=0, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(0, weight=1)
        self._board_canvas.bind("<Configure>", lambda e: self._redraw_board())
        self._board_canvas.bind("<Button-1>", self._on_board_click)

    def _reset_geometry_vars(self):
        self._cw = None
        self._ch = None
        self._margin = None
        self._step = None

    def _bind_close(self):
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------------- 配置与新局 ----------------
    def _mode_code(self):
        v = self.mode_var.get()
        return {"人人": "hh", "人机": "hv", "机机": "vv"}[v]

    def _apply_config_and_start(self, mode_override=None):
        mode = mode_override or self._mode_code()
        try:
            n = self.n_var.get()
            k = self.k_var.get()
            t = float(self.time_var.get())
        except (ValueError, tk.TclError):
            messagebox.showerror("配置错误", "请输入整数 N/K 和有效的秒数")
            return
        if not (3 <= k <= n):
            messagebox.showerror("配置错误", f"需满足 3 ≤ K ≤ N，当前 K={k}, N={n}")
            return
        if not math.isfinite(t) or t <= 0:
            messagebox.showerror("配置错误", "每步时限必须为正数")
            return
        self._start_new_game(mode, n, k, t)

    def _start_new_game(self, mode, n, k, t):
        self._cleanup_workers_and_pending()
        self.game_id += 1
        gid = self.game_id
        self.mode = mode
        self.mode_var.set({"hh":"人人", "hv":"人机", "vv":"机机"}[mode])
        self._game_time = t
        self.game = GameState(n, k)
        self.record_meta = {"mode": mode, "time_limit_s": t, "players": {},
                            "code": {name: source_identity(ai_runner._AIS_DIR / name)
                                     for name in ("gui.py", "gomoku_game.py", "records.py", "ai_runner.py")}}
        self.human_players = set()
        if mode == "hh":
            self.human_players = {BLACK, WHITE}
        elif mode == "hv":
            self.human_players = {BLACK if self.human_color_var.get() == "黑" else WHITE}
        # vv: human_players stays empty

        self.workers = {}
        self._pending_search = None
        self._stone_items.clear()
        self._winning_line_items.clear()

        # 为每个非人类颜色创建 worker。worker 在该局内复用（§6.2）。
        for player in (BLACK, WHITE):
            if player in self.human_players:
                self.record_meta["players"][str(player)] = {"kind": "human"}
            if player not in self.human_players:
                visible = self.ai_black_var.get() if player == BLACK else self.ai_white_var.get()
                if visible == "本地协议文件...":
                    visible = filedialog.askopenfilename(title="选择协议 AI", filetypes=[("Python", "*.py")])
                    if not visible:
                        self._on_stop()
                        return
                try:
                    self.workers[player] = ai_runner.start_worker_for_choice(
                        visible, n=n, k=k, t=t, player=player, game_id=gid, wait_ready=False)
                    worker = self.workers[player]
                    self.record_meta["players"][str(player)] = {
                        "kind": "ai", "selection": visible, "source": source_identity(worker.path)}
                except ai_runner.AILoadError as e:
                    messagebox.showerror("AI 启动失败", f"{e}")
                    self._cleanup_workers_and_pending()
                    self.game.force_end(REASON_EXCEPTION, winner=_opp_ext(player), detail=str(e))
                    self.record_meta["failure_player"] = player
                    self._redraw_board()
                    return
        self.status_var.set(f"模式={ {'hh':'人人','hv':'人机','vv':'机机'}[mode] }  "
                            f"N={n} K={k} 每步 {t}s  黑先行")
        self.info_var.set("")
        self._redraw_board()
        self._wait_for_workers(gid)

    def _schedule(self, callback, delay=20):
        if self._poll_handle is not None:
            self.root.after_cancel(self._poll_handle)
        def run():
            self._poll_handle = None
            callback()
        self._poll_handle = self.root.after(delay, run)

    def _wait_for_workers(self, gid):
        if gid != self.game_id or self.game.game_over:
            return
        for player, worker in self.workers.items():
            try:
                if not worker.poll_ready():
                    self.status_var.set("AI 初始化中…")
                    self._schedule(lambda: self._wait_for_workers(gid))
                    return
            except ai_runner.AILoadError as exc:
                self._finish_failure(player, REASON_EXCEPTION, str(exc), gid, self.turn_id)
                return
            self.record_meta["players"][str(player)]["name"] = worker.name
        self.status_var.set("黑先行；等待落子")
        self._maybe_dispatch_ai()

    # ---------------- worker 处理 ----------------
    def _maybe_dispatch_ai(self):
        g = self.game
        if g is None or g.game_over:
            return
        cur = g.current_player
        if cur is None or cur in self.human_players:
            return
        w = self.workers.get(cur)
        if w is None or not w.ready or self._pending_search is not None:
            return
        turn = self.turn_id + 1
        self.turn_id = turn
        t_limit = self._game_time
        deadline = time.perf_counter() + t_limit
        w.send_move(g.board_copy(), g.last_move_by[_opp_ext(cur)], t_limit,
                    game_id=self.game_id, turn_id=turn)
        self._pending_search = (cur, w, self.game_id, turn, deadline)
        self.status_var.set(f"AI 思考中（黑/白={ '黑' if cur==BLACK else '白' }）…")
        # 外部看门狗保护 UI 与第三方 AI 的调用（§6.2）
        self._schedule(self._poll_result)

    def _poll_result(self):
        pending = self._pending_search
        if pending is None:
            return
        player, w, gid, turn, deadline = pending
        # 首先检查 worker 是否已给结果
        res = w.try_result(game_id=gid, turn_id=turn)
        if res is not None:
            self._handle_ai_result(player, res, gid, turn)
            return
        # 您的回包还没来；如超时则按题面判负并清理
        if time.perf_counter() >= deadline:
            self._handle_ai_timeout(player, gid, turn)
            return
        self._schedule(self._poll_result)

    def _handle_ai_result(self, player, res, gid, turn):
        # 校验 results 轮次/合法性（防止旧对局的迟到结果污染新局 §6.2）
        if self._pending_search is None:
            if w_is_err(res):
                return
            return
        p, _w, pgid, pturn, _dl = self._pending_search
        if p != player or pgid != gid or pturn != turn:
            # 迟到结果，忽略
            return
        self._pending_search = None
        kind, move, err_text = res.kind, res.move, res.error_text
        if kind == "ok" and self.game and not self.game.game_over:
            if self.game.is_legal_move(player, move):
                self.game.place(player, move, elapsed_s=res.elapsed, search_info=res.search_info)
                self._update_status_after_move(player, move, res.elapsed)
                self._redraw_board()
                if not self.game.game_over:
                    self._maybe_dispatch_ai()
                else:
                    self._announce_game_end()
            else:
                self._finish_failure(player, REASON_ILLEGAL,
                                     f"illegal move {move!r}", gid, turn)
        else:
            reason = {"timeout": REASON_TIMEOUT, "illegal": REASON_ILLEGAL}.get(kind, REASON_EXCEPTION)
            self._finish_failure(player, reason,
                                 err_text or "AI did not return a valid move",
                                 gid, turn)

    def _handle_ai_timeout(self, player, gid, turn):
        self._pending_search = None
        self._finish_failure(player, REASON_TIMEOUT,
                             f"> {self._game_time:.1f}s", gid, turn)

    def _finish_failure(self, player, reason, detail, gid, turn):
        # 收官：终止该 AI 方对应 worker；GameState 记录结束原因
        g = self.game
        if g is None or g.game_over or gid != self.game_id:
            return
        self.record_meta["failure_player"] = player
        g.force_end(reason, winner=_opp_ext(player),
                    detail=f"{detail} (黑/白={'黑' if player==BLACK else '白'})")
        self.status_var.set(f"本局结束：{detail}")
        self.info_var.set(f"结束原因：{reason}；胜方：{'黑' if g.winner==BLACK else '白'}")
        self._cleanup_workers_and_pending()
        self._redraw_board()

    def _announce_game_end(self):
        g = self.game
        assert g is not None
        reason = g.end_reason
        rmap = {
            REASON_WIN: "连线获胜",
            REASON_BOARD_FULL: "满盘和棋",
            REASON_TIMEOUT: "AI 超时",
            REASON_EXCEPTION: "AI 异常",
            REASON_ILLEGAL: "AI 非法落子",
            REASON_STOPPED: "用户主动停止",
        }
        winner = "黑" if g.winner == BLACK else ("白" if g.winner == WHITE else "无")
        self.status_var.set(f"本局结束：{rmap.get(reason, reason)}  胜方：{winner}")
        self.info_var.set(f"结束原因：{g.end_reason}  步数：{g.moves}")
        self._cleanup_workers_and_pending()
        self._redraw_board()
        self.root.bell()

    # ---------------- 人类输入 ----------------
    def _on_board_click(self, event):
        g = self.game
        if g is None or g.game_over:
            return
        if g.current_player not in self.human_players:
            return
        mv = self._canvas_to_cell(event.x, event.y)
        if mv is None:
            return
        r, c = mv
        if not g.is_legal_move(g.current_player, mv):
            self.status_var.set("非法落子：坐标越界或已被占用")
            return
        player = g.current_player
        g.place(player, mv)
        self._update_status_after_move(player, mv, None)
        self._redraw_board()
        if g.game_over:
            self._announce_game_end()
        else:
            self._maybe_dispatch_ai()

    def _canvas_to_cell(self, x, y):
        n = self.game.board_size
        m = self._margin or self._compute_margin()
        step = self._step or self._compute_step()
        col = round((x - m) / step)
        row = round((y - m) / step)
        if not (0 <= row < n and 0 <= col < n):
            return None
        # 允许点击交点邻近范围（软化表达）：距交点≤step*0.44 才算
        ox, oy = m + col * step, m + row * step
        if abs(x - ox) > step * 0.44 or abs(y - oy) > step * 0.44:
            return None
        return (row, col)

    def _compute_margin(self):
        w = self._board_canvas.winfo_width()
        return max(24, int(w * 0.04))

    def _compute_step(self):
        n = self.game.board_size if self.game else 15
        w = self._board_canvas.winfo_width() or 600
        h = self._board_canvas.winfo_height() or 600
        s = (min(w, h) - 2 * (self._margin or self._compute_margin())) / max(1, n - 1)
        return max(10.0, s)

    def _update_status_after_move(self, player, move, elapsed):
        g = self.game
        name = "黑" if player == BLACK else "白"
        msg = f"{name}方落子：{move}"
        if elapsed is not None:
            msg += f"  上一步耗时 {elapsed:.3f}s"
        if g:
            msg += f"  步数 {g.moves}"
        self.status_var.set(msg)

    # ---------------- 渲染 ----------------
    def _redraw_board(self):
        cv = self._board_canvas
        cv.delete("all")
        if self.game is None:
            return
        n = self.game.board_size
        self._margin = self._compute_margin()
        self._step = self._compute_step()
        m, step = self._margin, self._step
        w = cv.winfo_width() or 600
        h = cv.winfo_height() or 600
        width = max(n * step + 2 * m, w)
        height = max(n * step + 2 * m, h)

        # 坐标标签
        for i in range(n):
            x = m + i * step
            cv.create_text(x, m / 2, text=str(i), fill="#4a3a24",
                           font=("TkDefaultFont", max(6, int(step * 0.32))))
            y = m + i * step
            cv.create_text(m / 2, y, text=str(i), fill="#4a3a24",
                           font=("TkDefaultFont", max(6, int(step * 0.32))))

        # 网格线
        for i in range(n):
            x = m + i * step
            cv.create_line(x, m, x, m + (n - 1) * step, fill=LINE_COLOR)
            y = m + i * step
            cv.create_line(m, y, m + (n - 1) * step, y, fill=LINE_COLOR)

        # 棋子
        for r in range(n):
            for c in range(n):
                v = self.game.board[r][c]
                if v == EMPTY:
                    continue
                cx, cy = m + c * step, m + r * step
                rad = max(4, int(step * 0.40))
                fill = STONE_COLORS[v]
                item = cv.create_oval(cx - rad, cy - rad, cx + rad, cy + rad,
                                      fill=fill, outline="#2a2a2a", width=1)
                self._cell_items[(r, c)] = item

        # 最后落子高亮
        lm_black = self.game.last_move_by.get(BLACK)
        lm_white = self.game.last_move_by.get(WHITE)
        latest = self.game.history[-1]["move"] if self.game.history else None
        for lm in (latest,):
            if lm is None:
                continue
            r, c = lm
            if self.game.board[r][c] == EMPTY:
                continue
            cx, cy = m + c * step, m + r * step
            rad = max(4, int(step * 0.40))
            rr = rad + max(2, int(step * 0.08))
            item = cv.create_oval(cx - rr, cy - rr, cx + rr, cy + rr,
                                  outline=HILITE_LAST, width=2)
            self._winning_line_items.append(item)

        # 胜利连线高亮（连点数 ≥ K）
        if self.game.winner != EMPTY:
            self._draw_winning_line()

    def _draw_winning_line(self):
        g = self.game
        if not g:
            return
        # 用 gomoku_ai 的四方向 line 全频已能确定终局点；简化：重新算最后落点的方向
        from .gomoku_ai import _line_run_length  # 复用同源
        winner, r, c = g.winner, None, None
        # 查找最后一个导致胜利的位置：通过快照重播太重；直接用最后落子
        cand = g.last_move_by.get(winner)
        if cand is None:
            return
        r, c = cand
        # 在四个方向上判断是否达到 K；若是，则沿该方向高亮相邻同色段
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            cells = [(r, c)]
            for sign in (1, -1):
                rr, cc = r + sign * dr, c + sign * dc
                while 0 <= rr < g.board_size and 0 <= cc < g.board_size and \
                        g.board[rr][cc] == winner:
                    cells.append((rr, cc))
                    rr += sign * dr
                    cc += sign * dc
            if len(cells) >= g.win_length:
                # 画高亮线
                m, step = self._margin, self._step
                pts = []
                for (rr, cc) in sorted(cells):
                    pts.extend([m + cc * step, m + rr * step])
                item = self._board_canvas.create_line(
                    *pts, fill=HILITE_LAST, width=max(2, int(step * 0.1)),
                    capstyle="round", joinstyle="round")
                self._winning_line_items.append(item)
                # 也圈出这些关键格
                rad = max(4, int(step * 0.40)) + 2
                for (rr, cc) in cells:
                    cx, cy = m + cc * step, m + rr * step
                    item2 = self._board_canvas.create_oval(
                        cx - rad, cy - rad, cx + rad, cy + rad,
                        outline=HILITE_LAST, width=2)
                    self._winning_line_items.append(item2)
                break

    # ---------------- Worker / 清理 ----------------
    def _cleanup_workers_and_pending(self):
        if self._poll_handle is not None:
            self.root.after_cancel(self._poll_handle)
            self._poll_handle = None
        for p, w in list(self.workers.items()):
            try:
                w.shutdown()
            except Exception:
                pass
        self.workers = {}
        self._pending_search = None

    def _on_stop(self):
        # 主动停止（§4.4：非胜非和）
        if self.game is None or self.game.game_over:
            return
        self.game.force_end(REASON_STOPPED, detail="user stopped")
        self.status_var.set("已停止本局（不计胜负）")
        self.info_var.set("可以开始 [新局]")
        self._cleanup_workers_and_pending()
        self._redraw_board()

    def _on_close(self):
        try:
            self._cleanup_workers_and_pending()
        finally:
            self.root.destroy()

    def _on_new_game(self):
        self._apply_config_and_start()

    def export_record(self, path):
        if self.game is None:
            raise ValueError("尚无对局")
        save_record(path, make_record(self.game, self.record_meta))

    def _on_export(self):
        path = filedialog.asksaveasfilename(title="导出棋谱", defaultextension=".json",
                                           filetypes=[("棋谱 JSON", "*.json")])
        if path:
            try:
                self.export_record(path)
                self.info_var.set("棋谱已导出，可用 records 模块校验重放")
            except (OSError, ValueError) as exc:
                messagebox.showerror("导出失败", str(exc))


def w_is_err(res):
    return res.kind != "ok"


def run(args):
    """main.py 调用的入口。"""
    root = tk.Tk()
    app = GomokuGUI(root, args)
    root.mainloop()
    return 0
