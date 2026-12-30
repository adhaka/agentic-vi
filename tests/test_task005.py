import unittest
import numpy as np
from numpy.testing import assert_allclose
from agentic_vi.vdp.budget import Denied
from research.task005.backend import AtlasBudget,NativeStan

class FakeStan:
    def log_density(self,x,**kw):
        assert kw==dict(propto=True,jacobian=True); return -float(x@x)/2
    def log_density_gradient(self,x,**kw): return self.log_density(x,**kw),-x
    def log_density_hessian_vector_product(self,x,v,**kw): return self.log_density(x,**kw),-v

class TestAtlas(unittest.TestCase):
    def test_schedule_and_native_counts(self):
        native=NativeStan(FakeStan()); m=AtlasBudget(13,2,native,{'a':13}); a=m.scope('a')
        x=np.ones((2,2)); a.value(x[0]); a.value_grad(x); f,g,h=a.value_grad_hvp(x,x)
        assert_allclose(f,-1); assert_allclose(g,-x); assert_allclose(h,x)
        with self.assertRaises(Denied): a.value(x[0])
        report=m.report(); self.assertEqual((report['f'],report['g'],report['h'],report['used']), (7,4,2,13))
        self.assertEqual(dict(native.native),dict(value=1,value_grad=4,value_hvp=2))
    def test_charge_failed_batch(self):
        def fail(*args): raise RuntimeError('failed')
        m=AtlasBudget(8,2,fail,{'a':8}); x=np.ones((2,2))
        with self.assertRaises(RuntimeError): m.scope('a').value_grad_hvp(x,x)
        self.assertEqual((m.report()['used'],m.report()['failed']), (8,1))
        with self.assertRaises(Denied): m.scope('a').value(x)
    def test_no_reallocation(self):
        native=NativeStan(FakeStan()); m=AtlasBudget(10,2,native,{'a':2,'b':8})
        x=np.ones(2)
        with self.assertRaises(Denied): m.scope('a').value_grad_hvp(x,x)
        self.assertEqual(m.report()['used'],0)
        self.assertEqual(sum(native.native.values()),0)

class TestCheckpoint(unittest.TestCase):
    def test_exact_optimizer_prefix_and_endpoint_diagnostics(self):
        from agentic_vi.vdp.probe import Config,fit,streams,profile
        from agentic_vi.vdp.budget import Budget
        from research.task005.run import Trajectory,allocations,checkpoint_profile
        c=Config(1000,batch=4,G=12,S=64,J=3,R=4,bootstrap=8)
        q=allocations(c); native=NativeStan(FakeStan()); m=AtlasBudget(sum(q.values()),2,native,q)
        trajs=[Trajectory(2,i,c) for i in range(4)]
        for i,tr in enumerate(trajs): tr.advance(m.scope(f'250/{i}/train'),250)
        early=checkpoint_profile(trajs,250,c,m,'test','test',float('inf'))
        ce=Config(250,batch=4,G=12,S=64,J=3,R=4,bootstrap=8)
        b=Budget(ce.full_cost(),2,NativeStan(FakeStan()),ce.allocations(ce.full_cost()))
        original,_=profile(2,ce,b.scope,b.report,target_id='test',source='test')
        for i,tr in enumerate(trajs):
            assert_allclose(early['runs'][i]['end']['mu'],original['runs'][i]['end']['mu'],rtol=0,atol=0)
            assert_allclose(early['runs'][i]['importance']['value']['raw_ess'],original['runs'][i]['importance']['value']['raw_ess'],rtol=0,atol=0)
            assert_allclose(early['runs'][i]['curvature']['value']['dependence'],original['runs'][i]['curvature']['value']['dependence'],rtol=0,atol=0)
            tr.advance(m.scope(f'1000/{i}/train'),1000)
            # Uninterrupted original optimizer with exactly the same private seed and initial parameters.
            _,rng=streams(i,1000); p=np.stack([rng['init'].standard_normal(2),.25*rng['init'].standard_normal(2)])
            a=Budget(8000,2,NativeStan(FakeStan()),{'train':8000}).scope('train')
            end,old,st,_=fit(a,p,c,rng['train'])
            self.assertEqual(st,'ok'); assert_allclose(tr.p,end,rtol=0,atol=0); assert_allclose(tr.states,old['raw_states'],rtol=0,atol=0)
        final=checkpoint_profile(trajs,1000,c,m,'test','test',float('inf'))
        self.assertEqual(final['budget']['used'],sum(q.values()))

class TestReferenceMapping(unittest.TestCase):
    def test_reference_order_and_names(self):
        import tempfile,zipfile,json
        from pathlib import Path
        from research.task005.evaluate import reference_matrix
        # Synthetic, not posteriorDB oracle values.
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            path=Path(tmp)/'r.zip'
            with zipfile.ZipFile(path,'w') as z:
                z.writestr('draws.json',json.dumps([{'beta[2]':[2]*5000,'beta[1]':[1]*5000},{'beta[2]':[3]*5000,'beta[1]':[4]*5000}]))
            a=reference_matrix(path,['beta.1','beta.2'])
            self.assertEqual(a.shape,(10000,2)); assert_allclose(a[0],[1,2]); assert_allclose(a[-1],[4,3])
