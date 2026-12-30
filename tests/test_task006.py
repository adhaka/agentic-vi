import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from agentic_vi.vdp.probe import Config,streams
from research.task005.run import Trajectory
from research.task006 import preflight
from research.task006.run import (allocations,initial_elbo,initial_seed,classify,
                                  recover_journal,LIMIT,LIMITS,ARMS)
from research.task006.complete_radar import eligible


class Task006Tests(unittest.TestCase):
    def test_budget(self):
        for _,lr in ARMS:
            a=allocations(Config(1000,lr=lr))
            self.assertEqual(sum(a.values()),LIMIT)
            self.assertEqual(sum(v for k,v in a.items() if not k.startswith("1000/")),LIMITS[250])
            self.assertEqual(sum(v for k,v in a.items() if k.startswith("initial/")),4096)

    def test_initial_rng_isolation_and_paired_start(self):
        class Api:
            def __init__(self):self.points=[]
            def value(self,x):
                self.points.append(x.copy())
                return -0.5*(x*x).sum(axis=1)-x.shape[1]*.5*np.log(2*np.pi)
        a,b=[Trajectory(3,2,Config(1000,lr=lr)) for _,lr in ARMS]
        self.assertTrue(np.array_equal(a.p,b.p))
        state=json.dumps(a.rng.bit_generator.state)
        api1,api2=Api(),Api()
        x=initial_elbo(api1,a.p,2,a.config)
        y=initial_elbo(api2,b.p,2,b.config)
        self.assertEqual(x,y)
        self.assertEqual(x["status"],"ok")
        self.assertTrue(np.array_equal(api1.points[0],api2.points[0]))
        self.assertEqual(state,json.dumps(a.rng.bit_generator.state))
        self.assertEqual(len({initial_seed(i) for i in range(4)}),4)
        self.assertNotIn(initial_seed(2),streams(2,1000)[0].values())

    def test_optional_reference(self):
        with tempfile.TemporaryDirectory() as td:
            r=Path(td)
            for p in ("posteriors","models/stan","data/data"): (r/p).mkdir(parents=True)
            meta=dict(model_name="demo_model",data_name="demo_data",reference_posterior_name=None)
            (r/"posteriors/demo.json").write_text(json.dumps(meta))
            (r/"models/stan/demo_model.stan").write_text("parameters { real x; }")
            (r/"data/data/demo_data.json.zip").write_bytes(b"fixture")
            m=preflight.load_manifest(r,"demo",1,False)
            self.assertEqual(m["reference_status"],"reference_unavailable")
            self.assertNotIn("reference_archive",m["paths"])
            with self.assertRaises(ValueError):preflight.load_manifest(r,"demo",1,True)
            meta["reference_posterior_name"]="reference"
            (r/"posteriors/demo.json").write_text(json.dumps(meta))
            with patch.object(preflight.prior,"load_manifest",return_value={"sha256":{}}) as check:
                self.assertEqual(preflight.load_manifest(r,"demo",1,True)["reference_status"],"available")
                check.assert_called_once()

    def test_classifier(self):
        def rec(e,s=.5,status="ok"):return dict(elbo=e,se=s,status=status)
        self.assertEqual(classify(rec(0),rec(2),"ok",250,250)[0],"improvement")
        self.assertEqual(classify(rec(0),rec(1),"ok",250,250)[0],"soft")
        self.assertEqual(classify(rec(0),rec(-1),"ok",250,250)[0],"soft")
        self.assertEqual(classify(rec(0),rec(-2),"ok",250,250)[0],"hard")
        self.assertEqual(classify(rec(0),rec(None,status="nonfinite"),"ok",250,250)[0],"hard")
        self.assertEqual(classify(rec(None,status="target_exception"),rec(2),"ok",250,250)[0],"hard")
        self.assertEqual(classify(rec(0),rec(None,status="unavailable"),"ok",250,250)[0],"unevaluable")
        self.assertEqual(classify(rec(0),rec(2),"wall_limit",30,250)[0],"hard")

    def test_interrupted_reservation(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"journal"
            c=Config(1000)
            p.write_text(json.dumps(dict(event="begin",key="250/2/train",n=64,counts=[1,1,0],reserve=True))+"\n")
            r=recover_journal(p,c)
            self.assertEqual(r["used"],128)
            self.assertEqual(r["accounting"],"conservative_interrupted_batch")
            self.assertEqual(r["ledger"]["250/2/train"]["failed"],1)

    def test_plot_missingness(self):
        keys=("rhat_max","dependence_median","pareto_k_median","geometry_median","max_pair_kl_per_d")
        row={"status":"complete","complete_fits":"4",**{k:"1.2" for k in keys}}
        self.assertTrue(eligible(row))
        for bad in ("","nan","inf"):
            self.assertFalse(eligible({**row,"pareto_k_median":bad}))
        self.assertFalse(eligible({**row,"complete_fits":"3"}))
        self.assertFalse(eligible({**row,"status":"partial"}))
