import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from research.task007 import design, run
from research.task005 import run as historical
from research.task006 import run as paired
from research.task005.backend import COUNTS


class RadonDesignTests(unittest.TestCase):
    def test_exact_frozen_ceiling(self):
        c=run.config(1e-3)
        self.assertEqual(sum(design.allocations(c).values()),5156864)
        self.assertEqual(design.TOTAL_LIMIT,20627456)
        self.assertEqual([design.cumulative(c,h) for h in design.HORIZONS],[140288,532480,2588672,5156864])

    def test_identical_numeric_seed_starts(self):
        for i in design.ROOTS:
            a=historical.Trajectory(90,i,run.config(1e-3))
            b=historical.Trajectory(90,i,run.config(1e-4))
            np.testing.assert_array_equal(a.p,b.p)
            self.assertEqual(a.rng.bit_generator.state,b.rng.bit_generator.state)

    def test_common_scientific_mean(self):
        p=np.zeros((2,90))
        p[0,:85]=1.; p[0,87]=2.; p[0,88]=np.log(3)
        cp=run.scientific_mean(p,False); ncp=run.scientific_mean(p,True)
        np.testing.assert_allclose(cp[:85],1.)
        np.testing.assert_allclose(ncp[:85],2+3*np.exp(.5))
        self.assertAlmostEqual(ncp[88],3*np.exp(.5))

    def test_chunk_and_prefix(self):
        c=run.config(1e-3)
        a=historical.Trajectory(2,0,c); b=historical.Trajectory(2,0,c)
        class Gaussian:
            def value_grad(self,x):
                return -.5*np.sum(x*x,axis=1),-x
        a.advance(Gaussian(),50)
        with tempfile.TemporaryDirectory() as t:
            folder=Path(t)
            for before,after in [(0,25),(25,50)]:
                b.advance(Gaussian(),after)
                run.persist_chunk(folder,b,before)
            for x,y in zip(a.states,b.states): np.testing.assert_array_equal(x,y)
            p=json.loads((folder/"progress.json").read_text())
            self.assertEqual(p["steps"],50)
            with np.load(folder/"updates-00025-00050.npz",allow_pickle=False) as last:
                np.testing.assert_array_equal(last["postupdate_state"][-1],b.p)
                self.assertEqual(json.loads(str(last["rng_state"])),b.rng.bit_generator.state)

    def test_complete_scoped_profile_and_cost(self):
        from research.task005.backend import AtlasBudget
        c=run.config(1e-3)
        def gaussian(order, x, direction):
            args=(-.5*np.sum(x*x,axis=-1),-x,direction)
            return args[:order]
        meter=AtlasBudget(design.ARM_LIMIT,2,gaussian,design.allocations(c))
        trajs=[historical.Trajectory(2,i,c) for i in design.ROOTS]
        for i,tr in enumerate(trajs):
            paired.initial_elbo(meter.scope(f"initial/{i}"),tr.p,i,c)
            tr.advance(meter.scope(f"250/{i}/train"),250)
        p=run.profile_at(trajs,250,c,meter,"gaussian_fixture","test",float("inf"))
        self.assertEqual(p["budget"]["used"],140288)
        self.assertEqual([r["steps"] for r in p["runs"]],[250]*4)
        self.assertTrue(all(r["costs"]["train"]==32000 for r in p["runs"]))

    def test_interrupted_reservation_at_extended_checkpoint(self):
        with tempfile.TemporaryDirectory() as t:
            j=Path(t)/"journal.jsonl"
            j.write_text(json.dumps(dict(event="begin",key="5000/0/train",n=64,
                                         counts=COUNTS[2],reserve=True))+"\n")
            ledger=run.recover(j,run.config(1e-3))
            self.assertEqual(ledger["used"],128)
            self.assertEqual(ledger["accounting"],"conservative_interrupted_batch")
            self.assertEqual(ledger["ledger"]["5000/0/train"]["used"],128)

if __name__=="__main__":
    unittest.main()
