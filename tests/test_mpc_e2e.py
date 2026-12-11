"""
End-to-end prototype (src/mpc_e2e.py, mpc/secure_e2e.mpc, experiments/end_to_end/run.py).

Part 1 needs no MP-SPDZ: the dashboard's image order and encoding, the hidden counts, the audit of the winners, parsing, guards.
Part 2 (skipped without MP-SPDZ) runs a tiny model (16 inputs, 6 neurons, 8 steps, 5 images in blocks of 2) on shares with the model kept as
shares on disk between the blocks: the winners follow the plaintext chain, the model is never printed before the validation reveal,
a rerun with the journal resumes, a memory floor kills the run, and the secure readout runs on the counts.
Use a private copy of MP-SPDZ when other jobs run (MPSPDZ_ROOT=/home/pedro/spdz-copies/<name>).
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "plaintext"))
import mpc_e2e as E       # noqa: E402
import mpc_real           # noqa: E402
import mpc_train          # noqa: E402
from lif_model import LIFLayer  # noqa: E402

NEURON = {"beta": 0.9, "threshold": 3.0, "reset": "subtract", "w_norm": 4.0}
LEARN = {"threshold": 3.0, "lr": 0.05, "trace_decay": 0.8, "x_target": 2.0, "w_max": 1.0, "mu": 1.0, "theta_plus": 0.5}
T, N, H = 8, 16, 6


def layer(seed=1):
    return LIFLayer(N, H, NEURON, seed=seed)


def images(k, seed=5, p=0.6):
    return [(torch.rand(T, N, generator=torch.Generator().manual_seed(seed + i)) < p).float() for i in range(k)]


class TestPlaintextHelpers(unittest.TestCase):
    def test_dashboard_images_use_the_dashboards_order_and_encoding(self):
        from encoding import rate_encode
        g = torch.Generator().manual_seed(11)
        X, y = torch.rand(30, N, generator=g), torch.arange(30) % 10
        cfg = {"seed": 3, "simulation": {"num_steps": T}}
        get, labels, order = E.dashboard_images(cfg, {"train": (X, y)}, 7)
        ref_order = torch.randperm(30, generator=torch.Generator().manual_seed(3)).tolist()[:7]
        self.assertEqual(order, ref_order)
        self.assertEqual(labels, [int(y[i]) for i in ref_order])
        for k in (0, 4):
            torch.manual_seed(3 * 100003 + k)                       # app_server._stdp_run / pipeline.stdp_train
            reference = rate_encode(X[ref_order[k]], T)             # first: `get` below re-seeds and draws too
            self.assertTrue(torch.equal(get(k, k + 1)[0], reference))
        self.assertEqual(len(get(2, 5)), 3)

    def test_hidden_counts_equal_the_pipelines_features(self):
        import pipeline
        cfg = {"simulation": {"num_steps": T}, "learning": {"threshold": 3.0}, "architecture": {"num_hidden": H}}
        X = torch.rand(40, N, generator=torch.Generator().manual_seed(2))
        lay = layer()
        ref, _, _, _ = pipeline.features(lay, X, 1_000_000, cfg, chunk=16)
        mine = E.hidden_counts(lay, X, 1_000_000, T, 3.0, chunk=16)
        self.assertEqual(mine.dtype, torch.int64)
        self.assertTrue(torch.allclose(mine.float() / T, ref))

    def test_plain_stdp_equals_the_plain_chain_and_leaves_the_layer_alone(self):
        lay = layer()
        w0, t0 = lay.W.clone(), lay.theta.clone()
        spikes = images(4)
        L = E.plain_stdp(lay, LEARN, spikes)
        ref = mpc_train.plain_chain(lay, LEARN, spikes)
        self.assertTrue(torch.equal(lay.W, w0) and torch.equal(lay.theta, t0))
        self.assertLess(float((L.W - ref["W"]).abs().max()), 1e-5)
        self.assertTrue(torch.equal(L.theta, ref["theta"]))

    def test_audit_finds_no_mismatch_for_the_plain_winners_and_finds_a_flipped_one(self):
        lay, spikes = layer(), images(3)
        plain = mpc_train.plain_chain(lay, LEARN, spikes)
        a = E.audit_winners(lay, LEARN, spikes, plain["winners"])
        self.assertEqual(a["free_running_mismatches"], 0)
        self.assertEqual(a["decision_disagreements_following_secure"], 0)
        flipped = [list(r) for r in plain["winners"]]
        k, t = next((k, t) for k in range(3) for t in range(T) if flipped[k][t] >= 0)
        flipped[k][t] = (flipped[k][t] + 1) % H
        b = E.audit_winners(lay, LEARN, spikes, flipped)
        self.assertGreaterEqual(b["free_running_mismatches"], 1)
        self.assertEqual(b["first_free_mismatch"], [k, t])
        self.assertGreaterEqual(b["decision_disagreements_following_secure"], 1)
        self.assertEqual(b["disagreements_detail"][0]["image"], k)

    def test_blocks_and_parsers(self):
        self.assertEqual(E.blocks_of(5, 2), [(0, 2), (2, 4), (4, 5)])
        self.assertEqual(E.blocks_of(3, 10), [(0, 3)])
        self.assertEqual(E.parse_winners("WIN 0: 1 0 3\nWIN 1: 0 0 2\n", 2, 3, 3), [[0, -1, 2], [-1, -1, 1]])
        with self.assertRaises(RuntimeError):
            E.parse_winners("WIN 0: 1 0\n", 1, 3, 3)                 # too short
        with self.assertRaises(RuntimeError):
            E.parse_winners("WIN 0: 1 0 9\n", 1, 3, 3)               # a neuron that does not exist
        W, th = E.parse_model("W 0: 65536 0\nW 1: 131072 18446744073709551615\nTHETA 0: 32768 0\n", 2, 2)
        self.assertEqual(W.tolist(), [[1.0, 0.0], [2.0, -1.0 / 65536]])   # signed 64-bit
        self.assertEqual(th.tolist(), [0.5, 0.0])
        with self.assertRaises(RuntimeError):
            E.parse_model("W 0: 1 2\n", 2, 2)

    def test_schedule_names_separate_modes_and_flags(self):
        a = E.schedule_name("chain", 2, T, N, H, [0.9], ("aud",))
        self.assertNotEqual(a, E.schedule_name("cbase", 2, T, N, H, [0.9], ("aud",)))
        self.assertNotEqual(a, E.schedule_name("chain", 2, T, N, H, [0.9], ()))
        with self.assertRaises(ValueError):
            E.compile_mode("chain", 1, T, N, H, [0.9], ("fast",))

    def test_input_files_are_exact_bits(self):
        if not mpc_real.available()[0]:
            self.skipTest("MP-SPDZ is not built")
        sp = images(2)
        E.write_spikes(sp)
        text = (E.SPDZ / "Player-Data" / "Input-P0-0").read_text().split()
        self.assertEqual(len(text), 2 * T * N)
        self.assertEqual([float(v) for v in text], torch.cat([s.reshape(-1) for s in sp]).tolist())
        with self.assertRaises(RuntimeError):
            E.write_spikes([torch.full((T, N), 0.5)])


@unittest.skipUnless(mpc_real.available()[0], "MP-SPDZ is not built")
class TestOnShares(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not mpc_real.RUN_LOCK.acquire(timeout=900):
            raise unittest.SkipTest("another MP-SPDZ job holds the lock")
        cls.lay, cls.spikes = layer(), images(5)
        cls.plain = mpc_train.plain_chain(cls.lay, LEARN, cls.spikes)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.journal = Path(cls.tmp.name) / "j"
        cls.res = E.train_blocks(cls.lay, LEARN, lambda a, b: cls.spikes[a:b], 5, block_size=2, audit=True, journal=cls.journal,
                                 progress=lambda *_: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
        mpc_real.RUN_LOCK.release()

    def test_the_blockwise_secure_chain_follows_the_plaintext_chain(self):
        r = self.res
        self.assertEqual(r["winners"], self.plain["winners"])
        self.assertLess(float((r["model"]["W"] - self.plain["W"]).abs().max()), 5e-3)
        self.assertEqual(float((r["model"]["theta"] - self.plain["theta"]).abs().max()), 0.0)
        self.assertEqual([b["images"] for b in r["blocks"]], [2, 2, 1])
        a = E.audit_winners(self.lay, LEARN, self.spikes, r["winners"])
        self.assertEqual(a["free_running_mismatches"], 0)

    def test_blocks_of_equal_size_cost_the_same_and_the_cost_is_per_image(self):
        c = [b["cost"] for b in self.res["blocks"]]
        self.assertEqual(c[0]["rounds"], c[1]["rounds"])
        self.assertAlmostEqual(c[0]["global_bytes"], c[1]["global_bytes"], delta=0.02 * c[0]["global_bytes"])
        self.assertAlmostEqual(c[2]["global_bytes"] * 2, c[0]["global_bytes"], delta=0.08 * c[0]["global_bytes"])
        self.assertGreater(c[0]["global_bytes"], 0)

    def test_the_model_is_not_opened_before_the_validation_reveal(self):
        """A chain block with the audit reveal prints the winners and nothing of W or theta; only `reveal` does."""
        E.write_model(self.lay.W, self.lay.theta)
        E.clear_persistence()
        args = mpc_train._args(self.lay, LEARN)
        init, _ = E.run_mpc(E.compile_mode("init", 1, T, N, H, args), None, 300)
        self.assertNotRegex(init, r"(?m)^(W \d+|THETA \d+|WIN \d+):")
        E.write_spikes(self.spikes[:2])
        text, st = E.run_mpc(E.compile_mode("chain", 2, T, N, H, args, ("aud",)), None, 300)
        self.assertRegex(text, r"(?m)^WIN 0:")
        self.assertNotRegex(text, r"(?m)^(W \d+|THETA \d+):")
        self.assertIn("BLOCKDONE", text)
        rev, _ = E.run_mpc(E.compile_mode("reveal", 1, T, N, H, args), None, 300)
        W, th = E.parse_model(rev, N, H)
        ref = mpc_train.plain_chain(self.lay, LEARN, self.spikes[:2])
        self.assertLess(float((W - ref["W"]).abs().max()), 5e-3)               # the shares on disk carried the trained model
        self.assertEqual(float((th - ref["theta"]).abs().max()), 0.0)
        self.assertIn("peak_rss_mb_sum", st)

    def test_a_rerun_with_the_journal_resumes_and_a_foreign_journal_is_refused(self):
        again = E.train_blocks(self.lay, LEARN, lambda a, b: self.spikes[a:b], 5, block_size=2, audit=True, journal=self.journal,
                               progress=lambda *_: None)
        self.assertEqual(again["winners"], self.res["winners"])                 # nothing was recomputed: the same audit
        self.assertEqual([b["cost"] for b in again["blocks"]], [b["cost"] for b in self.res["blocks"]])
        self.assertLess(float((again["model"]["W"] - self.res["model"]["W"]).abs().max()), 1e-9)   # the same shares were opened again
        with self.assertRaises(RuntimeError):
            E.train_blocks(self.lay, LEARN, lambda a, b: self.spikes[a:b], 4, block_size=2, audit=True, journal=self.journal, progress=lambda *_: None)

    def test_a_layer_that_breaks_a_precondition_is_refused(self):
        bad = layer()
        bad.W[0, 0] += 1.0                                                       # a column no longer sums to w_norm ('nt' needs it)
        with self.assertRaises(RuntimeError):
            E.train_blocks(bad, LEARN, lambda a, b: self.spikes[a:b], 2, progress=lambda *_: None)

    def test_a_memory_floor_kills_the_run(self):
        args = mpc_train._args(self.lay, LEARN)
        E.write_model(self.lay.W, self.lay.theta)
        E.write_spikes(self.spikes[:2])
        name = E.compile_mode("cbase", 2, T, N, H, args, ("aud",))
        with self.assertRaises(E.MemoryFloor):
            E.run_mpc(name, None, 120, floor_mb=10 ** 9, tries=1)

    def test_the_secure_readout_runs_on_the_counts_and_reports_cost_and_memory(self):
        g = torch.Generator().manual_seed(4)
        counts = {k: (torch.randint(0, 4, (n, 6), generator=g), torch.randint(0, 10, (n,), generator=g)) for k, n in (("train", 40), ("val", 10), ("test", 30))}
        r = E.secure_readout_eval(counts, "mse", 10, 0.01, 1, progress=lambda *_: None)
        self.assertEqual(r["steps"], 4)
        self.assertLessEqual(r["check"]["max_lsb_vs_emulation"], 40)
        self.assertGreater(r["cost"]["global_bytes"], 0)
        self.assertEqual(len(r["secure"]["pred"]), 30)
        self.assertGreater(len(r["memory"]), 0)


if __name__ == "__main__":
    unittest.main()
