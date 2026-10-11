"""真实 spawn 进程测试，不用线程替代进程验收。"""
import tempfile
import time
import unittest
from pathlib import Path
from assignment1.ai_runner import AIWorker, AILoadError, WorkerInitTimeout

class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def worker(self,body,*,init="pass",timeout=3):
        path=Path(self.temp.name)/"fixture.py"
        path.write_text("class GomokuAI:\n    def __init__(self,*args):\n        "+init+"\n    def get_move(self,board,last,t):\n        "+body+"\n",encoding="utf8")
        worker=AIWorker(str(path),1,5,3,.2,1,init_timeout_s=timeout)
        self.addCleanup(worker.shutdown)
        self.assertNotEqual(worker._proc.pid,None)
        return worker

    def result(self,w,limit=.2):
        w.send_move([[0]*5 for _ in range(5)],None,limit,1,1)
        end=time.perf_counter()+limit+1
        while time.perf_counter()<end:
            r=w.try_result(1,1)
            if r is not None:return r
            time.sleep(.005)
        self.fail("no bounded result")

    def test_real_process_ok_diagnostics_and_reuse(self):
        w=self.worker("self.last_search_info={'completed_depth':3}; return (0,0)")
        self.assertEqual(self.result(w).search_info,{"completed_depth":3})
        self.assertEqual(self.result(w).kind,"ok")
        w.shutdown()
        self.assertFalse(w._proc.is_alive())

    def test_exception(self):
        self.assertEqual(self.result(self.worker("raise RuntimeError('fixture')")).kind,"exception")

    def test_illegal_tuple_and_occupied(self):
        for body in ("return (999,0)","return [0,0]","return (True,0)"):
            with self.subTest(body=body):
                w=self.worker(body);self.assertEqual(self.result(w).kind,"illegal");w.shutdown()
        w=self.worker("return (0,0)")
        b=[[0]*5 for _ in range(5)];b[0][0]=2
        w.send_move(b,None,.2,1,1)
        time.sleep(.05)
        self.assertEqual(w.try_result(1,1).kind,"illegal")

    def test_infinite_loop_timeout_terminates_process(self):
        w=self.worker("import time; time.sleep(60); return (0,0)")
        self.assertEqual(self.result(w,.1).kind,"timeout")
        start=time.perf_counter();w.shutdown()
        self.assertLess(time.perf_counter()-start,1)
        self.assertFalse(w._proc.is_alive())

    def test_late_poll_does_not_accept_late_return(self):
        w=self.worker("import time; time.sleep(.15); return (0,0)")
        w.send_move([[0]*5 for _ in range(5)],None,.05,1,1)
        time.sleep(.25)
        self.assertEqual(w.try_result(1,1).kind,"timeout")

    def test_late_poll_accepts_on_time_result(self):
        w=self.worker("return (0,0)")
        w.send_move([[0]*5 for _ in range(5)],None,.2,1,1)
        time.sleep(.3)
        self.assertEqual(w.try_result(1,1).kind,"ok")

    def test_old_result_ignored_and_pending_protected(self):
        w=self.worker("return (0,0)")
        w.send_move([[0]*5 for _ in range(5)],None,.2,1,1)
        self.assertIsNone(w.try_result(2,1))
        with self.assertRaises(RuntimeError):
            w.send_move([[0]*5 for _ in range(5)],None,.2,2,1)
        time.sleep(.05)
        self.assertEqual(w.try_result(1,1).kind,"ok")

    def test_initialization_failure(self):
        with self.assertRaises(AILoadError):
            self.worker("return (0,0)",init="raise RuntimeError('init failed')")

    def test_initialization_timeout(self):
        with self.assertRaises(WorkerInitTimeout):
            self.worker("return (0,0)",init="import time; time.sleep(60)",timeout=.2)
