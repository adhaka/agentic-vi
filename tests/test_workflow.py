"""Small controlled checks. Set PDP_STAN_LIBRARY to run the compiled comparison."""

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import arviz as az
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad

from agentic_vi.vdp.diagnostics import pooled_rhat, rhat
from agentic_vi.vdp.probe import endpoint
from agentic_vi.workflow import (
    Config,
    Gates,
    checkpoint_cost,
    run,
    stan_target,
    torch_target,
)
from agentic_vi.workflow.policy import summarize
from agentic_vi.workflow.probe import Student, pairs
from examples.pdp.location import log_density

SMALL = Config(80, batch=8, G=32, S=128, J=3, R=4, bootstrap=6)
# Synthetic thresholds force branches only in these tests.
LOOSE = Gates(
    within=10,
    drift=100,
    gradient=100,
    elbo_per_dimension=100,
    across=10,
    separation=100,
    min_relative_ess=0.001,
)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = torch_target(log_density, 2, name="location")
        self.cost = checkpoint_cost(self.model, SMALL)

    def evaluate(self, name="pdp", config=SMALL, **kwargs):
        return run(
            self.model,
            config=config,
            output=self.root / name,
            budget=kwargs.pop("budget", 4 * self.cost),
            **kwargs,
        )

    def raw(self, n=0, name="pdp"):
        return json.loads((self.root / name / f"round-{n:02}" / "diagnostics.json").read_text())

    def test_budget_and_failures(self):
        calls = []

        def broken(x):
            calls.append(len(x))
            raise ValueError("model error")

        self.model = torch_target(broken, 2, name="bad")
        with self.assertRaises(ValueError):
            self.evaluate(budget=self.cost - 1)
        self.assertEqual(calls, [])
        result = self.evaluate()
        self.assertIsNone(result["fit"])
        self.assertEqual(result["rounds"][0]["summary"]["unknown"], 4)
        self.assertEqual(result["used"], 2 * sum(calls))
        self.assertEqual(self.raw()["budget"]["failed"], 4)
        with self.assertRaises(FileExistsError):
            self.evaluate()

    def test_insufficient_follow_up(self):
        r = self.evaluate(budget=2 * self.cost - 1)
        self.assertEqual(r["used"], self.cost)
        self.assertEqual(r["outcome"], "abstain")
        self.assertIn("budget", r["stop_reason"])
        self.assertEqual(len(r["rounds"]), 1)
        self.assertEqual(len(self.raw()["pair_kl_per_d"]), 6)
        self.assertIsNone(r["rounds"][0]["summary"]["across_max"])
        self.assertEqual(self.raw()["budget"]["remaining"], 0)

    def test_callback_and_exact_continuation(self):
        def extend(context):
            self.assertIn("extend", context["actions"])
            self.assertEqual(context["actions"]["extend"]["cost"], self.cost)
            context["history"].clear()
            return dict(action="extend", reason="still moving", prediction="drift falls")

        result = self.evaluate(policy=extend, max_actions=1)
        self.assertEqual(result["used"], 2 * self.cost)
        self.assertIn("observed", result["rounds"][0]["decision"])
        self.evaluate("long", replace(SMALL, steps=160), max_actions=0)
        for a, b in zip(self.raw(1)["runs"], self.raw(name="long")["runs"]):
            self.assertEqual(a["steps"], 160)
            self.assertEqual(a["end"], b["end"])
            self.assertEqual(a["within_run_rhat"], b["within_run_rhat"])
            self.assertNotEqual(a["seeds"]["gradient"], b["seeds"]["gradient"])
        self.assertTrue((self.root / "pdp" / "report.md").is_file())
        self.assertEqual(json.loads((self.root / "pdp" / "report.json").read_text()), result)

    def test_lower_lr_replays_training_streams(self):
        def retry(_):
            return dict(action="lower_lr", reason="noisy", prediction="smaller gradients")

        result = self.evaluate(policy=retry, max_actions=1)
        self.assertEqual(result["rounds"][1]["lr"], SMALL.lr / 2)
        for a, b in zip(self.raw()["runs"], self.raw(1)["runs"]):
            self.assertEqual(a["start"], b["start"])
            self.assertEqual(a["seeds"]["train"], b["seeds"]["train"])
            self.assertNotEqual(a["seeds"]["importance"], b["seeds"]["importance"])

    def test_invalid_action_fails_closed(self):
        def bypass(context):
            context["actions"]["accept"] = {}
            return dict(action="accept", reason="ignore", prediction="success")

        result = self.evaluate(policy=bypass)
        self.assertIn("rejected", result["stop_reason"])
        self.assertEqual(result["outcome"], "abstain")
        self.assertEqual(result["used"], self.cost)

    def test_partial_screen_and_rhat_reference(self):
        self.evaluate(max_actions=0)
        runs = self.raw()["runs"]
        windows = []
        for i, rec in enumerate(runs):
            with np.load(self.root / "pdp" / "round-00" / f"trace-{i}.npz") as f:
                windows.append(f["raw_states"][-40:].reshape(40, 4))

        runs[3].update(status="run_failed", reason="nonfinite optimizer update")
        runs[1]["drift"]["value"]["mu"]["max_abs"] = 101.0
        summary = summarize(runs, windows, False, LOOSE)
        self.assertEqual(summary["retained"], [0, 2])
        self.assertEqual(summary["divergence_fraction"], 0.25)
        self.assertEqual(summary["unconverged"], 1)
        self.assertEqual(list(summary["pair_kl_per_d"]), ["0-2"])
        for n in (2, 3, 4):
            value = pooled_rhat(windows[:n])["value"]["maximum"]["values"]
            for j in range(4):
                assert_allclose(value[j], az.rhat(np.array(windows[:n])[:, :, j]))
        self.assertEqual(rhat(np.stack(windows[:3]))["status"], "run_failed")
        self.assertEqual(pooled_rhat(windows[:1])["status"], "insufficient_runs")

    def test_shared_streams_are_controls(self):
        r = self.evaluate(gates=replace(LOOSE, separation=1e-10))
        self.assertEqual(
            [x["action"] for x in r["rounds"]], ["initial", "shared_noise", "shared_noise"]
        )
        self.assertEqual(r["outcome"], "abstain")
        for idx in (1, 2):
            rows = self.raw(idx)["runs"]
            self.assertEqual(len({a["seeds"]["train"] for a in rows}), 1)
            self.assertEqual(len({a["seeds"]["init"] for a in rows}), 4)
        self.assertNotEqual(
            self.raw(1)["runs"][0]["seeds"]["train"], self.raw(2)["runs"][0]["seeds"]["train"]
        )

    def test_alternate_coordinates(self):
        def correlated(z):
            return -0.5 * ((z[:, 0] + z[:, 1]).square() + z[:, 1].square())

        self.model = torch_target(correlated, 2, name="correlated")
        alternative = torch_target(lambda z: -0.5 * z.square().sum(-1), 2, name="whitened")
        r = self.evaluate(
            gates=replace(LOOSE, dependence=0.01), alternative=alternative, max_actions=1
        )
        self.assertEqual(r["rounds"][1]["action"], "reparameterize")
        self.assertEqual(r["rounds"][1]["target"], "whitened")
        self.assertLess(r["rounds"][1]["summary"]["medians"]["dependence"], 0.01)

    def test_tail_intervention_and_student_distance(self):
        result = self.evaluate(gates=replace(LOOSE, min_relative_ess=1.0), max_actions=1)
        self.assertEqual(result["rounds"][1]["family"], "product_t6")
        self.assertEqual(result["used"], 2 * self.cost)
        points = [endpoint(np.array([[a], [b]])) for a, b in [(0.0, 0.0), (0.8, 0.3)]]
        val = pairs([dict(id=i, end=p) for i, p in enumerate(points)], True)["0-1"]

        def integrand(x):
            a = Student.logpdf(x)
            b = Student.logpdf((x - 0.8) * np.exp(-0.3)) - 0.3
            return 0.5 * (np.exp(a) - np.exp(b)) * (a - b)

        assert_allclose(val, quad(integrand, -np.inf, np.inf)[0], atol=1e-6)

    def test_single_point_and_detached_torch(self):
        model = torch_target(log_density, 2, name="point", batched=False)
        x = np.arange(6.0).reshape(3, 2)
        for a, b in zip(model.primitive(3, x, x), self.model.primitive(3, x, x)):
            assert_array_equal(a, b)
        self.model = torch_target(lambda x: x.sum(-1).detach(), 2, name="detached")
        self.assertEqual(self.evaluate()["outcome"], "abstain")
        self.assertIn("detached", self.raw()["runs"][0]["reason"])

    def test_example_accepts_only_after_extension(self):
        result = self.evaluate(config=Config(250), budget=280000)
        self.assertEqual(result["outcome"], "accept")
        self.assertEqual(result["rounds"][1]["action"], "extend")
        self.assertEqual(
            result["rounds"][0]["decision"]["prediction_check"], "consistent with prediction"
        )
        self.assertEqual(result["rounds"][1]["summary"]["retained"], list(range(4)))
        assert_allclose(result["fit"]["location"], [1.0, -0.5], atol=0.1)
        assert_allclose(result["fit"]["scale"], np.sqrt(0.5), atol=0.1)

    @unittest.skipUnless(
        os.getenv("PDP_STAN_LIBRARY"), "set PDP_STAN_LIBRARY to compiled location_model.so"
    )
    def test_native_stan_matches_torch(self):
        torch = self.evaluate("torch", max_actions=0)
        self.model = stan_target(os.environ["PDP_STAN_LIBRARY"], {"D": 2, "y": [2.0, -1.0]})
        stan = self.evaluate("stan", max_actions=0)
        self.assertEqual(stan["used"] - torch["used"], 4 * SMALL.J * SMALL.R)
        ledger = self.raw(name="stan")["budget"]
        self.assertEqual(ledger["used"], sum(ledger[k] for k in ("f", "g", "h")))
        for a, b in zip(self.raw(name="stan")["runs"], self.raw(name="torch")["runs"]):
            assert_allclose(a["end"]["mu"], b["end"]["mu"], atol=1e-9)
            assert_allclose(
                a["gradient"]["value"]["mean"], b["gradient"]["value"]["mean"], atol=1e-9
            )
            assert_allclose(
                a["curvature"]["value"]["total_energy"],
                b["curvature"]["value"]["total_energy"],
                atol=1e-9,
            )
