"""Scheduling must preserve exclusive ownership, resume evidence, and query spacing."""
import tempfile
from pathlib import Path
import threading
import unittest
from src.body.data.reaching_phasec import write_json,digest
from src.scripts.run_reaching_phasec3_parallel_sources import exclusive_fit,verify_completed
from src.scripts.wait_reaching_phasec3_gpus import latest_query,idle_devices


class SchedulingContracts(unittest.TestCase):
    def test_fit_exclusive_and_released(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);observed=[]
            def contender():
                with exclusive_fit(path) as acquired:
                    observed.append(acquired)
            with exclusive_fit(path) as acquired:
                self.assertTrue(acquired)
                thread=threading.Thread(target=contender);thread.start();thread.join()
                self.assertEqual(observed,[False])
            contender();self.assertEqual(observed,[False,True])

    def test_completion_requires_intact_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);self.assertIsNone(verify_completed(path))
            write_json(path/'contract.json',dict(example=True))
            (path/'best_checkpoint.pt').write_bytes(b'fixture')
            write_json(path/'FIT_COMPLETE.json',dict(status='completed',
                contract_sha256=digest(path/'contract.json'),checkpoint_sha256=digest(path/'best_checkpoint.pt')))
            self.assertEqual(verify_completed(path)['status'],'completed')
            (path/'best_checkpoint.pt').write_bytes(b'corrupt')
            with self.assertRaises(AssertionError):
                verify_completed(path)

    def test_global_latest_availability_query_and_idle_filter(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name,stamp in [('old','2026-09-14T13:00:00+00:00'),('new','2026-09-14T14:00:00+00:00')]:
                write_json(root/'queues'/name/'gpu_waiter_state.json',dict(checked_at=stamp))
            self.assertEqual(latest_query(root),1789394400.)
        idle=dict(utilization=0,used_mb=11,total_mb=49140,compute_process=False)
        self.assertEqual(idle_devices([idle,{**idle,'compute_process':True},{**idle,'utilization':90}]),[idle])


if __name__=='__main__':
    unittest.main()
