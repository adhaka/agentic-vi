"""No target evaluations: exact deterministic continuation fixture."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from research.task005 import run as historical
from research.task007 import run, resume

class TestResume(unittest.TestCase):
    def test_exact_restore(self):
        class Gaussian:
            def value_grad(self,x): return -.5*(x*x).sum(axis=-1),-x
        c=run.config(.001)
        uninterrupted=historical.Trajectory(2,0,c)
        prefix=historical.Trajectory(2,0,c)
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            run.save(d/'start.json',dict(start=historical.endpoint(prefix.p),rng_state=prefix.rng.bit_generator.state))
            for before in range(0,5000,25):
                prefix.advance(Gaussian(),before+25)
                run.persist_chunk(d,prefix,before)
            restored=resume.restore(d,c,2,0)
            restored.advance(Gaussian(),5050)
            uninterrupted.advance(Gaussian(),5050)
            for name in ('p','first','second','states','gradients','objectives'):
                np.testing.assert_array_equal(getattr(restored,name),getattr(uninterrupted,name))
            self.assertEqual(restored.rng.bit_generator.state,uninterrupted.rng.bit_generator.state)

if __name__=='__main__': unittest.main()
