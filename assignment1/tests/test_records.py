import copy
import json
import tempfile
import unittest
from pathlib import Path
from assignment1.gomoku_game import GameState
from assignment1.records import make_record, replay_record, save_record
from assignment1.experiments.run_matches import opening_pool, summarize


class RecordTests(unittest.TestCase):
    def test_roundtrip_and_tamper(self):
        g=GameState(5,3)
        for m in ((0,0),(1,0),(0,1),(1,1),(0,2)):
            g.place(g.current_player,m,elapsed_s=.01,search_info={"completed_depth":1})
        rec=make_record(g,{"time_limit_s":.2})
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"game.json";save_record(p,rec)
            loaded=json.loads(p.read_text(encoding="utf8"))
            self.assertEqual(replay_record(loaded).board,g.board)
        bad=copy.deepcopy(rec);bad["moves"][2]["move"]=[0,0]
        with self.assertRaises(RuntimeError):replay_record(bad)
        bad=copy.deepcopy(rec);bad["outcome"]["winner"]=2
        with self.assertRaises(ValueError):replay_record(bad)

    def test_stopped_and_failure(self):
        for reason,winner in (("stopped",0),("timeout",2),("exception",2),("illegal_move",2)):
            g=GameState(5,3);g.force_end(reason,winner)
            self.assertEqual(replay_record(make_record(g,{})).end_reason,reason)

    def test_initialization_failure_noncurrent_player(self):
        g=GameState(5,3);g.force_end("exception",1)
        self.assertEqual(replay_record(make_record(g,{"failure_player":2})).winner,1)

    def test_per_side_timing_includes_faults(self):
        games=[{"labels":{"1":"A","2":"B"},"fault_impl":"A",
                "record":{"outcome":{"winner":2}},
                "attempts":[{"impl":"A","elapsed_s":2.0},
                            {"impl":"B","elapsed_s":.01}]}]
        s=summarize(games)
        self.assertEqual(s["A"]["mean_s"],2)
        self.assertEqual(s["A"]["faults"],1)
        self.assertEqual(s["A"]["losses"],1)
        self.assertEqual(s["B"]["mean_s"],.01)

    def test_opening_families_disjoint_legal_and_reproducible(self):
        for n,k in ((5,3),(9,4),(15,5)):
            pool=opening_pool(n,k)
            self.assertEqual(pool,opening_pool(n,k))
            self.assertEqual(len({p["family"] for p in pool}),12)
            for entry in pool:
                g=GameState(n,k)
                for m in entry["moves"]:g.place(g.current_player,m)
                self.assertFalse(g.game_over)
