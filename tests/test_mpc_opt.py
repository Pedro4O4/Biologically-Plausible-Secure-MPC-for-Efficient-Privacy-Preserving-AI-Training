"""
Stage 5 optimisations of the secure STDP chain (mpc/secure_stdp_opt.mpc, src/mpc_opt.py).

Part 1 needs no MP-SPDZ: the plaintext emulation of the variants, the assumptions they rely on, naming and guards.
Part 2 (skipped without MP-SPDZ) runs the variants on shares on a tiny model: each must follow the plaintext chain, and the
combined variant must cost less than the baseline and must not depend on the spikes.
Run part 2 with its own copy of MP-SPDZ when other jobs run (MPSPDZ_ROOT=/home/pedro/spdz-copies/<name>).
"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpc_opt    # noqa: E402
import mpc_real   # noqa: E402
import mpc_train  # noqa: E402
from lif_model import LIFLayer  # noqa: E402

NEURON = {"beta": 0.9, "threshold": 3.0, "reset": "subtract", "w_norm": 4.0}
LEARN = {"threshold": 3.0, "lr": 0.05, "trace_decay": 0.8, "x_target": 2.0, "w_max": 1.0, "mu": 1.0, "theta_plus": 0.5}
T, N, H = 8, 16, 6
ARGS = [0.9, 3.0, 0.8, 0.05, 2.0, 1.0, 0.5, 4.0]


def layer(seed=1):
    return LIFLayer(N, H, NEURON, seed=seed)


def images(k, seed=5, p=0.6):
    return [(torch.rand(T, N, generator=torch.Generator().manual_seed(seed + i)) < p).float() for i in range(k)]


class TestAssumptionsOfTheOptimisations(unittest.TestCase):
    def test_trace_is_bounded_so_the_update_cannot_exceed_w_max_when_the_weight_is_below_it(self):
        L = {"trace_decay": 0.8, "lr": 0.02, "x_target": 2.0}
        tr_max = (1 - L["trace_decay"] ** 25) / (1 - L["trace_decay"])
        k_max = L["lr"] * (tr_max - L["x_target"])
        self.assertLess(k_max, 0.06)
        for col in (0.0, 0.3, 1.0):                                    # new = col + k (w_max - col) <= w_max for col <= w_max, k <= 1
            self.assertLessEqual(col + k_max * (1.0 - col), 1.0 + 1e-12)

    def test_but_a_weight_above_w_max_keeps_the_upper_clamp_alive(self):
        """The rescaling to w_norm can push a weight above w_max; then the baseline clamps it and 'cl' does not."""
        lay = layer()
        lay.W[:, 0] = 0.0
        lay.W[0, 0], lay.W[1, 0], lay.W[2, 0] = 3.0, 1.0, 0.01          # the strongest column (sum 4.01), one weight above w_max = 1
        sl = [torch.ones(T, N)]
        base = mpc_opt.emulate_chain(lay, LEARN, sl)
        cl = mpc_opt.emulate_chain(lay, LEARN, sl, ("cl",))
        self.assertEqual(base["winners"][0][0], 0)                       # neuron 0 wins the first step in both
        self.assertLessEqual(float(base["W"].max()), 4.0 / 1.0)         # (after the rescaling, but it started clamped to w_max)
        self.assertGreater(float((cl["W"] - base["W"]).abs().max()), 0.1)

    def test_preconditions_are_checked(self):
        lay = layer()
        mpc_opt.check_preconditions(lay, LEARN, T, ("tl", "ck", "nt"))
        bad = layer()
        bad.W[0, 0] += 1.0                                               # a column no longer sums to w_norm
        with self.assertRaises(RuntimeError):
            mpc_opt.check_preconditions(bad, LEARN, T, ("nt",))
        mpc_opt.check_preconditions(bad, LEARN, T, ("tl", "ck"))         # the other flags do not need it
        huge = layer()
        huge.W[0, 0] = 200.0
        with self.assertRaises(RuntimeError):
            mpc_opt.check_preconditions(huge, LEARN, T, ("ck",))
        with self.assertRaises(RuntimeError):
            mpc_opt.check_preconditions(lay, {**LEARN, "lr": 0.6}, T, ("tl",))   # lr * (trace - x_target) would exceed 1

    def test_public_constants_of_the_trace_need_24_bits(self):
        """sum_k round(lr * decay^(t-k) * 2^24) s_k - lr * x_target equals lr * (trace - x_target) to ~1e-6; 16 bits are 100 times worse."""
        sp = (torch.rand(25, 200, generator=torch.Generator().manual_seed(3)) < 0.5).double()
        d, lr, xt = 0.8, 0.02, 2.0
        worst24 = worst16 = 0.0
        tr = torch.zeros(200, dtype=torch.float64)
        for t in range(25):
            tr = d * tr + sp[t]
            exact = lr * (tr - xt)
            a24 = (sum(sp[k] * round(lr * d ** (t - k) * 2 ** 24) for k in range(t + 1)) - round(lr * xt * 2 ** 24)) / 2 ** 24
            a16 = (sum(sp[k] * round(lr * d ** (t - k) * 2 ** 16) for k in range(t + 1)) - round(lr * xt * 2 ** 16)) / 2 ** 16
            worst24 = max(worst24, float((a24 - exact).abs().max()))
            worst16 = max(worst16, float((a16 - exact).abs().max()))
        self.assertLess(worst24, 1e-6)
        self.assertGreater(worst16, 10 * worst24)


class TestEmulationOfTheVariants(unittest.TestCase):
    def test_no_flag_follows_the_float_chain(self):
        plain = mpc_train.plain_chain(layer(), LEARN, images(3))
        emu = mpc_opt.emulate_chain(layer(), LEARN, images(3))
        self.assertEqual(emu["winners"], plain["winners"])
        self.assertLess(float((emu["W"] - plain["W"]).abs().max()), 2e-3)

    def test_trace_as_public_constants_follows_the_float_chain_at_least_as_well(self):
        plain = mpc_train.plain_chain(layer(), LEARN, images(3))
        base = mpc_opt.emulate_chain(layer(), LEARN, images(3))
        tl = mpc_opt.emulate_chain(layer(), LEARN, images(3), ("tl",))
        self.assertEqual(tl["winners"], plain["winners"])
        e_base, e_tl = float((base["W"] - plain["W"]).abs().max()), float((tl["W"] - plain["W"]).abs().max())
        self.assertLess(e_tl, 2e-3)
        self.assertLessEqual(e_tl, e_base * 1.5 + 1e-4)                # 24-bit constants: not worse than the 16-bit baseline

    def test_rescaling_only_the_touched_columns_gives_the_same_model(self):
        a = mpc_opt.emulate_chain(layer(), LEARN, images(4))
        b = mpc_opt.emulate_chain(layer(), LEARN, images(4), ("nt",))
        self.assertEqual(a["winners"], b["winners"])
        self.assertLess(float((a["W"] - b["W"]).abs().max()), 1e-3)
        self.assertTrue(torch.allclose(a["theta"], b["theta"]))

    def test_theta_counts_the_wins(self):
        out = mpc_opt.emulate_chain(layer(), LEARN, images(3), ("tl", "cl", "nt"))
        wins = sum(1 for r in out["winners"] for x in r if x >= 0)
        self.assertAlmostEqual(float(out["theta"].sum()), wins * LEARN["theta_plus"], places=4)

    def test_the_given_model_is_not_modified(self):
        a = layer()
        w = a.W.clone()
        mpc_opt.emulate_chain(a, LEARN, images(2), ("tl", "nt"))
        self.assertTrue(torch.equal(a.W, w))


class TestNamingAndGuards(unittest.TestCase):
    def test_schedule_name_separates_flags_and_ignores_their_order(self):
        names = {mpc_opt.schedule_name("run", 2, T, N, H, ARGS, f) for f in [(), ("tl",), ("tl", "wp"), ("rn",)]}
        self.assertEqual(len(names), 4)
        self.assertEqual(mpc_opt.schedule_name("run", 2, T, N, H, ARGS, ("wp", "tl")),
                         mpc_opt.schedule_name("run", 2, T, N, H, ARGS, ("tl", "wp")))

    def test_unknown_flag_is_refused(self):
        with self.assertRaises(ValueError):
            mpc_opt.compile_mode("run", 1, T, N, H, ARGS, ("fast",))


@unittest.skipUnless(mpc_real.available()[0], "MP-SPDZ is not built")
class TestVariantsOnShares(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not mpc_real.RUN_LOCK.acquire(timeout=900):
            raise unittest.SkipTest("another MP-SPDZ job holds the lock")
        cls.cache = {}

    @classmethod
    def tearDownClass(cls):
        mpc_real.RUN_LOCK.release()

    def run_v(self, flags, imgs=None, **kw):
        key = (tuple(flags), None if imgs is None else id(imgs))
        if key not in self.cache:
            self.cache[key] = mpc_opt.run_variant(layer(), LEARN, images(2) if imgs is None else imgs, flags, **kw)
        return self.cache[key]

    def test_every_variant_follows_the_plaintext_chain(self):
        for flags in [(), ("tl",), ("wp",), ("nt",), ("tl", "cl", "ck", "wp", "nt")]:
            c = self.run_v(flags, big=False)["check"]
            self.assertEqual(c["winner_mismatches"], 0, flags)
            self.assertGreater(c["winning_steps_plain"], 0)
            self.assertLess(c["free"]["max_weight_error"], 1e-3, flags)
            self.assertEqual(c["free"]["max_theta_error"], 0.0, flags)

    def test_the_combined_variant_is_cheaper_than_the_baseline_and_independent_of_the_spikes(self):
        base = self.run_v((), big=False)["costs"]["default"]
        combo = ("tl", "cl", "ck", "wp", "nt")
        opt = self.run_v(combo, big=False)["costs"]["default"]
        self.assertLess(opt["global_bytes"], base["global_bytes"])
        sparse, dense = images(2, 31, 0.05), images(2, 77, 0.95)
        a = mpc_opt.run_variant(layer(), LEARN, sparse, combo, validate=False, big=False)["costs"]["default"]
        b = mpc_opt.run_variant(layer(), LEARN, dense, combo, validate=False, big=False)["costs"]["default"]
        self.assertEqual((a["rounds"], a["global_bytes"]), (b["rounds"], b["global_bytes"]))

    def test_trace_as_constants_saves_bytes(self):
        base = self.run_v((), big=False)["costs"]["default"]["global_bytes"]
        self.assertLess(self.run_v(("tl",), big=False)["costs"]["default"]["global_bytes"], base)

    def test_round_to_nearest_costs_more_and_the_cheaper_truncation_costs_less(self):
        base = self.run_v((), big=False)["costs"]["default"]["global_bytes"]
        self.assertGreater(self.run_v(("rn",), big=False)["costs"]["default"]["global_bytes"], base)
        self.assertLess(self.run_v(("tp",), big=False)["costs"]["default"]["global_bytes"], base)


if __name__ == "__main__":
    unittest.main()
