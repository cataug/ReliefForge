"""Non-destructive smoke tests for the unpacked distribution. No network, maps or GPU."""
from pathlib import Path

import os

import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT/"engine45/src")]
import numpy as np
import metrology as mt
import moo
import jobs46
import core as g

class Methods(unittest.TestCase):
    def test_strict_and_conflict(self):
        test = mt.selftest()
        self.assertEqual(test["strict_gate"], "PASS")
        self.assertTrue(test["disconnected_rejected"])

    def test_tolerance_is_percent(self):
        self.assertEqual(mt.tolerance([0,5,10]).tolist(), [0.,5.,10.])
        for bad in ([1,-1,0],[1,np.nan,2],[5],[1,1,100],[np.inf,0,1]):
            with self.assertRaises(ValueError):
                mt.tolerance(bad)

    def test_known_peak_and_mass(self):
        # Bernstein degree four, zero ends and all inner amplitudes 1.
        c=np.ones(3)
        y=moo.basis("ber3")@c
        r=mt.descriptor("ber3",c,y,10,(.875,10.,6.))
        self.assertAlmostEqual(r["H_cont"],.875)
        self.assertAlmostEqual(r["A_cont"],6.)
        self.assertLess(r["A_grid"],r["A_cont"])
        self.assertGreater(r["err_A_pct"],0)
        self.assertEqual(r["err_W_pct"],0)
        with self.assertRaises(ValueError):
            mt.descriptor("ber3",c,y,10,(0.,10.,6.))

    def test_resume_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"units").mkdir()
            a,b,tag=jobs46.paths(root,"LA-01_i")
            a.write_bytes(b"first")
            b.write_bytes(b"second")
            g.js(tag,[g.sha(a),g.sha(b)])
            self.assertTrue(jobs46.good(root,"LA-01_i"))
            a.write_bytes(b"changed")
            self.assertFalse(jobs46.good(root,"LA-01_i"))

    def test_cli_guards(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"untouched"
            for cmd in (["status"],["run","--eps","0","nan","2"]):
                r=subprocess.run(["bash",str(ROOT/"run.sh"),*cmd,"--out",str(out)],
                                 env={**os.environ,"PYTHON":sys.executable},text=True,
                                 capture_output=True,timeout=60)
                if cmd[0]=="status":
                    self.assertEqual(r.returncode,0,r.stderr)
                    self.assertIn("0 / 34",r.stdout)
                else:
                    self.assertNotEqual(r.returncode,0)
                    self.assertIn("finite percentages",r.stderr)
                self.assertFalse(out.exists())

if __name__=="__main__":
    unittest.main()
