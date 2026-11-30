"""
Secure readout: the emulation of the secure arithmetic must follow the plaintext LinearReadout, and the MPC program must follow
the emulation. The integration tests need MP-SPDZ (replicated-ring-party.x) and are skipped without it; they use a tiny shape.
"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpc_readout as R   # noqa: E402
import mpc_real           # noqa: E402
from readout import LinearReadout  # noqa: E402

H, C, B, S = 8, 3, 2, 3


def batch(seed=1, h=H, c=C, b=B, s=S):
    g = torch.Generator().manual_seed(seed)
    Xs = torch.randint(0, 4, (s, b, h), generator=g)
    ys = torch.randint(0, c, (s, b), generator=g)
    W0 = (torch.randn(c, h + 1, generator=g) * 0.3 * R.SCALE).round().to(torch.int64)
    return Xs, ys, W0


class TestParametrisation(unittest.TestCase):
    def test_float_step_equals_linear_readout_in_its_own_units(self):
        """z = counts @ W_c + b is LinearReadout on counts/T with W_f = T*W_c, learning rate lr*T^2 for W_f and lr for b."""
        T, lr, n_in, n_out, nb = 25, 0.05, 6, 4, 8
        g = torch.Generator().manual_seed(3)
        counts = torch.randint(0, 5, (nb, n_in), generator=g)
        y = torch.randint(0, n_out, (nb,), generator=g)
        Wt = torch.randn(n_out, n_in + 1, generator=g).double() * 0.1
        new = R.step_float("softmax", Wt, counts, y, lr)
        ro = LinearReadout(n_in, n_out)
        ro.W = (T * Wt[:, :n_in].T.clone()).float().requires_grad_(True)
        ro.b = Wt[:, n_in].clone().float().requires_grad_(True)
        loss = torch.nn.functional.cross_entropy(ro.scores(counts.float() / T), y)
        loss.backward()
        with torch.no_grad():
            W_f = ro.W - lr * T ** 2 * ro.W.grad
            b = ro.b - lr * ro.b.grad
        self.assertTrue(torch.allclose(W_f, T * new[:, :n_in].T.float(), atol=1e-5))
        self.assertTrue(torch.allclose(b, new[:, n_in].float(), atol=1e-6))


class TestEmulation(unittest.TestCase):
    def test_trunc_modes(self):
        v = torch.full((20000,), 3 * 65536 + 16384, dtype=torch.int64)             # 3.25 in units of 2^16
        gen = torch.Generator().manual_seed(0)
        self.assertEqual(int(R.trunc(v[:1], 16, "floor")), 3)
        self.assertEqual(int(R.trunc(v[:1], 16, "nearest")), 3)
        self.assertEqual(int(R.trunc(-v[:1], 16, "floor")), -4)                     # floor, not toward zero
        self.assertAlmostEqual(float(R.trunc(v, 16, "stochastic", gen).double().mean()), 3.25, delta=0.02)   # unbiased

    def test_error_functions_agree_with_float(self):
        g = torch.Generator().manual_seed(0)
        Z = torch.randn(16, 5, generator=g).double() * 2
        y = torch.randint(0, 5, (16,), generator=g)
        Zr = (Z * R.SCALE).round().to(torch.int64)
        for algo, tol in (("mse", 1e-4), ("hardsig", 1e-4), ("perceptron", 0), ("softmax", 5e-4), ("polysoftmax", 5e-4)):
            E = R.error_fx(algo, Zr, R.one_hot(y, 5), "nearest").double() / R.SCALE
            ref = R.error_float(algo, Z, R.one_hot(y, 5).double())
            self.assertLess(float((E - ref).abs().max()), tol + 1e-9, algo)

    def test_softmax_error_sums_to_zero_and_is_bounded(self):
        Zr = (torch.randn(10, 6) * 3 * R.SCALE).round().to(torch.int64)
        E = R.error_fx("softmax", Zr, R.one_hot(torch.randint(0, 6, (10,)), 6), "nearest").double() / R.SCALE
        self.assertLess(float(E.sum(1).abs().max()), 1e-3)                          # p sums to 1, y sums to 1
        self.assertLessEqual(float(E.abs().max()), 1.0 + 1e-4)

    def test_training_learns_separable_features_in_fixed_point(self):
        g = torch.Generator().manual_seed(0)
        y = torch.randint(0, 3, (600,), generator=g)
        X = torch.zeros(600, 6, dtype=torch.int64)
        X[torch.arange(600), y] = torch.randint(1, 4, (600,), generator=g)           # neuron k fires for class k
        for algo in ("softmax", "polysoftmax", "hardsig", "mse"):
            W = R.train(algo, X, y, R.make_order(600, 20, 3, 0), 0.1, arith="fx", C=3)
            self.assertEqual(W.dtype, torch.int64)
            self.assertGreater(R.evaluate(W, X, y), 0.98, algo)

    def test_make_order_covers_each_sample_once_per_epoch(self):
        o = R.make_order(100, 10, 2, 0)
        self.assertEqual(tuple(o.shape), (20, 10))
        self.assertEqual(sorted(o[:10].reshape(-1).tolist()), list(range(100)))
        self.assertEqual(tuple(R.make_order(105, 10, 1, 0).shape), (10, 10))        # the partial batch is dropped

    def test_learning_rate_constant(self):
        k, eff = R.lr_constant(0.05, 50)
        self.assertEqual(k, round(0.05 / 50 * 2 ** 24))
        self.assertAlmostEqual(eff, 0.05, delta=1e-5)

    def test_range_guard(self):
        R.check_range(50, 0.01, 25)
        with self.assertRaises(RuntimeError):
            R.check_range(50, 1e6, 25)                                                # the update would overflow the ring

    def test_parse_helpers(self):
        t = R.parse_matrix("W 0: 1 -2 3\nW 1: 4 5 6\n", "W", 2, 3)
        self.assertEqual(t.tolist(), [[1, -2, 3], [4, 5, 6]])
        with self.assertRaises(RuntimeError):
            R.parse_matrix("W 0: 1 2\n", "W", 1, 3)
        with self.assertRaises(RuntimeError):
            R.parse_matrix("W 0: 1 2 3\n", "W", 2, 3)
        self.assertEqual(R.parse_preds("PRED 0 2\nPRED 1 0\n", 2).tolist(), [2, 0])


@unittest.skipUnless(mpc_real.available()[0], "MP-SPDZ is not built")
class TestSecureFollowsEmulation(unittest.TestCase):
    def run_tiny(self, algo, flags=()):
        Xs, ys, W0 = batch()
        with mpc_real.RUN_LOCK:
            return R.run_training(algo, H, C, B, S, 0.1, Xs.reshape(S * B, H), ys.reshape(-1), torch.arange(S * B).reshape(S, B), W0,
                                  flags, cost=False)

    def test_round_to_nearest_is_bit_exact_for_the_comparison_free_algorithms(self):
        for algo in ("mse", "hardsig", "perceptron"):
            r = self.run_tiny(algo, ("rn",))
            self.assertEqual(r["check"]["max_lsb_vs_emulation"], 0, algo)

    def test_default_truncation_is_within_a_few_lsb_of_the_emulation(self):
        for algo in ("mse", "softmax"):
            r = self.run_tiny(algo)
            self.assertLessEqual(r["check"]["max_lsb_vs_emulation"], 16, algo)         # probabilistic truncation: +-1 LSB per truncation
            self.assertLess(r["check"]["max_abs_vs_float"], 1e-3, algo)

    def test_error_matrix_matches_the_emulation(self):
        c5, b = 5, 4
        g = torch.Generator().manual_seed(2)
        Z = (torch.randn(b, c5, generator=g) * 3 * R.SCALE).round().to(torch.int64)
        y = torch.randint(0, c5, (b,), generator=g)
        for algo, tol in (("mse", 0), ("hardsig", 0), ("perceptron", 0), ("softmax", 16), ("polysoftmax", 16)):
            with mpc_real.RUN_LOCK:
                r = R.check_error(algo, H, c5, b, 0.1, Z, y)
            self.assertLessEqual(r["max_lsb_vs_emulation"], tol, algo)

    def test_costs_do_not_depend_on_the_data_and_follow_the_expected_order(self):
        Xs, ys, W0 = batch()
        costs = {}
        for name, X in (("data", Xs[0]), ("zeros", torch.zeros(B, H, dtype=torch.int64))):
            with mpc_real.RUN_LOCK:
                costs[name] = R.measure_ops("hardsig", H, C, B, 0.1, X, ys[0], W0, modes=("err", "step"))
        for m in ("err", "step"):
            self.assertEqual((costs["data"][m]["rounds"], costs["data"][m]["global_bytes"]),
                             (costs["zeros"][m]["rounds"], costs["zeros"][m]["global_bytes"]), m)
        per = {}
        for algo in ("mse", "hardsig", "polysoftmax", "softmax"):
            with mpc_real.RUN_LOCK:
                per[algo] = R.measure_ops(algo, H, C, B, 0.1, Xs[0], ys[0], W0, modes=("err",))["err"]
        self.assertEqual((per["mse"]["rounds"], per["mse"]["global_bytes"]), (0, 0))        # E = z - y needs no communication
        self.assertLess(per["hardsig"]["global_bytes"], per["polysoftmax"]["global_bytes"])
        self.assertLess(per["polysoftmax"]["global_bytes"], per["softmax"]["global_bytes"])
        self.assertLess(per["polysoftmax"]["rounds"], per["softmax"]["rounds"])

    def test_protocol_level_truncation_is_cheaper_than_the_default(self):
        Xs, ys, W0 = batch()
        with mpc_real.RUN_LOCK:
            default = R.measure_ops("mse", H, C, B, 0.1, Xs[0], ys[0], W0, modes=("step",))["step"]
            tp = R.measure_ops("mse", H, C, B, 0.1, Xs[0], ys[0], W0, ("tp",), modes=("step",))["step"]
        self.assertLess(tp["global_bytes"], default["global_bytes"])

    def test_predict_matches_plaintext_argmax(self):
        Xs, ys, W0 = batch()
        with mpc_real.RUN_LOCK:
            pred = R.run_predict(H, C, B, Xs[0], W0)
        plain = (R.augment(Xs[0]) @ W0.T).argmax(1)
        self.assertEqual(pred.tolist(), plain.tolist())


if __name__ == "__main__":
    unittest.main()
