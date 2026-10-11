"""真实 Tk 事件循环回归；需 RUN_TK_TESTS=1，在具备桌面权限的运行环境执行。"""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from assignment1.records import replay_record


@unittest.skipUnless(os.environ.get("RUN_TK_TESTS")=="1", "requires desktop Tk runtime")
class TkTests(unittest.TestCase):
    def setUp(self):
        import tkinter as tk
        from assignment1.gui import GomokuGUI
        self.root=tk.Tk();self.root.geometry("850x650")
        self.root.withdraw()
        self.errors=[]
        self.root.report_callback_exception=lambda *args:self.errors.append(str(args))
        self.app=GomokuGUI(self.root,SimpleNamespace(board=5,win=3,time=5.,mode="hh"))
        self.root.update()
        self.addCleanup(self.app._on_close)

    def wait(self,predicate,limit=5):
        end=time.perf_counter()+limit
        while time.perf_counter()<end:
            self.root.update()
            if predicate():return
            time.sleep(.005)
        self.fail("Tk condition timed out")

    def click(self,r,c):
        self.app._redraw_board()
        m,s=self.app._margin,self.app._step
        self.app._on_board_click(SimpleNamespace(x=m+c*s,y=m+r*s))
        self.root.update()

    def test_human_game_export_and_replay(self):
        for move in ((0,0),(1,0),(0,1),(1,1),(0,2)):self.click(*move)
        self.assertEqual(self.app.game.winner,1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"game.json";self.app.export_record(p)
            g=replay_record(json.loads(p.read_text(encoding="utf8")))
            self.assertEqual(g.moves,5)
        self.assertEqual(self.errors,[])

    def test_ai_seconds_budget_returns_without_seconds_delay(self):
        self.app.human_color_var.set("白")
        self.app._start_new_game("hv",5,3,5.)
        self.wait(lambda:self.app.game.moves==1,limit=3)
        self.assertEqual(self.app.game.history[0]["search_info"]["decision"],"opening_center")
        self.assertEqual(self.errors,[])

    def test_stop_restart_cancels_pending_and_preserves_config(self):
        self.app.human_color_var.set("黑")
        self.app._start_new_game("hv",15,5,.5)
        self.wait(lambda:all(w.ready for w in self.app.workers.values()))
        old=list(self.app.workers.values())
        self.click(7,7)
        self.app.time_var.set(.01)
        self.assertEqual(self.app._game_time,.5)
        self.app._start_new_game("hh",5,3,1.)
        for _ in range(20):self.root.update();time.sleep(.01)
        self.assertEqual(self.app.game.moves,0)
        self.assertTrue(all(not w._proc.is_alive() for w in old))
        self.assertIsNone(self.app._poll_handle)
        self.assertEqual(self.errors,[])

    def test_mcts_variants_complete_and_export(self):
        self.app.ai_black_var.set("MCTS 战术模拟")
        self.app.ai_white_var.set("MCTS 随机模拟")
        self.app._start_new_game("vv",5,3,.05)
        self.wait(lambda:self.app.game.game_over,limit=8)
        self.assertIn(self.app.game.end_reason,("win","draw"))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"mcts.json"
            self.app.export_record(p)
            record=json.loads(p.read_text(encoding="utf8"))
            replay_record(record)
            self.assertTrue(all(m["search_info"]["algorithm"]=="UCT" for m in record["moves"]))
        self.assertEqual(self.errors,[])

    def test_ai_vs_ai_completes_and_exports(self):
        self.app.ai_black_var.set("一步战术AI")
        self.app.ai_white_var.set("随机AI")
        self.app._start_new_game("vv",5,3,.2)
        self.wait(lambda:self.app.game.game_over,limit=6)
        self.assertEqual(self.app.game.end_reason,"win")
        self.assertEqual(self.app.workers,{})
        self.assertEqual(self.errors,[])
