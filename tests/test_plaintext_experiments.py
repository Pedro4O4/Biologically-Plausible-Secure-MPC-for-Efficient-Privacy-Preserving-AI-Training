"""
Tests for experiments/plaintext/fixedpoint.py (the plaintext emulation of 16-fractional-bit fixed point).
Small tensors, so they run in well under a second.
"""

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "plaintext"))
import fixedpoint as fx                               # noqa: E402
from ann_model import ANN                             # noqa: E402
from lif_model import LIFLayer                        # noqa: E402

F = fx.FRAC_BITS
STEP = 2.0 ** -F


class TestQuantiser(unittest.TestCase):
    def test_round_trip_raw_integers(self):
        g = torch.Generator().manual_seed(0)
        raw = torch.randint(-2 ** 40, 2 ** 40, (10_000,), generator=g)
        for mode in ("nearest", "floor"):
            self.assertTrue(torch.equal(fx.to_raw(fx.from_raw(raw), mode=mode), raw))

    def test_multiples_of_step_are_fixed_points(self):
        x = torch.arange(-1000, 1000, dtype=torch.float64) * STEP
        for mode in ("nearest", "floor"):
            self.assertTrue(torch.equal(fx.quantize(x, mode=mode), x))

    def test_nearest_error_bound_is_half_a_step(self):
        g = torch.Generator().manual_seed(1)
        x = (torch.rand(100_000, generator=g, dtype=torch.float64) - 0.5) * 200.0
        err = (fx.quantize(x) - x).abs()
        self.assertLessEqual(float(err.max()), STEP / 2)             # 2^-17
        # the bound is tight: a value exactly between two grid points is off by exactly 2^-17
        tie = torch.tensor([3.0 * STEP + STEP / 2], dtype=torch.float64)
        self.assertEqual(float((fx.quantize(tie) - tie).abs()), STEP / 2)

    def test_floor_error_is_below_one_step_and_never_above(self):
        g = torch.Generator().manual_seed(2)
        x = (torch.rand(100_000, generator=g, dtype=torch.float64) - 0.5) * 200.0
        diff = x - fx.quantize(x, mode="floor")
        self.assertGreaterEqual(float(diff.min()), 0.0)
        self.assertLess(float(diff.max()), STEP)

    def test_float32_input_is_converted_exactly(self):
        x = torch.tensor([0.9, 78.4, 0.5, -0.1], dtype=torch.float32)
        q = fx.quantize(x)
        self.assertLessEqual(float((q - x.to(torch.float64)).abs().max()), STEP / 2)
        self.assertEqual(int(fx.to_raw(0.5)), 2 ** 15)

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            fx.to_raw(1.0, mode="banana")
        with self.assertRaises(ValueError):
            fx.rescale(torch.tensor([1]), mode="banana")


class TestRescale(unittest.TestCase):
    def test_product_error_bounds(self):
        g = torch.Generator().manual_seed(3)
        a = torch.randint(-2 ** 20, 2 ** 20, (50_000,), generator=g)      # raw values up to +-16
        b = torch.randint(-2 ** 20, 2 ** 20, (50_000,), generator=g)
        exact = fx.from_raw(a) * fx.from_raw(b)
        near = fx.from_raw(fx.rescale(a * b, mode="nearest"))
        flo = fx.from_raw(fx.rescale(a * b, mode="floor"))
        self.assertLessEqual(float((near - exact).abs().max()), STEP / 2)
        self.assertGreaterEqual(float((exact - flo).min()), 0.0)
        self.assertLess(float((exact - flo).max()), STEP)

    def test_sign_conventions(self):
        half = torch.tensor([1 << (F - 1), -(1 << (F - 1))])             # +0.5 step, -0.5 step (as products)
        self.assertEqual(fx.rescale(half, mode="nearest").tolist(), [1, 0])    # ties round up
        self.assertEqual(fx.rescale(half, mode="floor").tolist(), [0, -1])    # floor goes to minus infinity

    def test_exact_matmul_matches_integer_sum(self):
        g = torch.Generator().manual_seed(4)
        a = torch.randint(0, 2, (5, 784), generator=g)                   # spikes
        b = torch.randint(-2 ** 17, 2 ** 17, (784, 7), generator=g)      # raw weights
        expected = torch.stack([(a[i][:, None] * b).sum(0) for i in range(5)])
        self.assertTrue(torch.equal(fx.exact_matmul(a, b), expected))


class TestForwardPasses(unittest.TestCase):
    def test_snn_fixed_equals_float_when_everything_is_on_the_grid(self):
        # beta = 0.5, weights multiples of 2^-8, T = 8: every float32 value is exactly representable, so the
        # fixed-point forward pass must give the same spike counts as LIFLayer.spike_counts.
        g = torch.Generator().manual_seed(5)
        layer = LIFLayer(30, 6, {"beta": 0.5, "threshold": 3.0, "reset": "subtract", "w_norm": 1.0}, seed=0)
        layer.W = torch.randint(0, 256, (30, 6), generator=g).float() / 256.0 * 0.8
        layer.theta = torch.tensor([0.0, 0.5, 1.0, 0.0, 2.5, 0.5])
        spikes = (torch.rand(8, 40, 30, generator=g) < 0.5).float()
        want = layer.spike_counts(spikes, threshold=1.5)
        for mode in ("nearest", "floor"):
            params = fx.snn_fixed_params(layer, 1.5, mode=mode)
            self.assertTrue(torch.equal(fx.snn_fixed_counts(spikes, params), want), mode)

    def test_snn_fixed_stays_close_to_float_with_beta_0_9(self):
        torch.manual_seed(0)
        layer = LIFLayer(784, 20, {"beta": 0.9, "threshold": 50.0, "reset": "subtract", "w_norm": 78.4}, seed=0)
        spikes = (torch.rand(25, 30, 784) < 0.1).float()
        want = layer.spike_counts(spikes, threshold=15.0)
        stats = {}
        got = fx.snn_fixed_counts(spikes, fx.snn_fixed_params(layer, 15.0), stats)
        # rounding can flip a rare tie, but the totals must agree almost everywhere
        self.assertGreater(float((got == want).all(1).float().mean()), 0.9)
        self.assertLess(stats["max_abs_u"], fx.MAX_ABS_VALUE)

    def test_ann_fixed_logits_are_close_to_float(self):
        torch.manual_seed(1)
        model = ANN(784, 100, 10)
        X = torch.rand(64, 784)
        want = model(X).detach()
        raw = fx.ann_fixed_logits(model, X)
        got = fx.from_raw(raw).to(torch.float32)
        self.assertLess(float((got - want).abs().max()), 1e-3)
        self.assertEqual(raw.dtype, torch.int64)

    def test_readout_fixed_scores_are_close_to_float(self):
        g = torch.Generator().manual_seed(6)
        f = torch.randint(0, 6, (50, 100), generator=g).float() / 25.0
        W = torch.randn(100, 10, generator=g)
        b = torch.randn(10, generator=g)
        got = fx.from_raw(fx.readout_fixed_scores(f, W, b)).to(torch.float32)
        self.assertLess(float((got - (f @ W + b)).abs().max()), 1e-3)


if __name__ == "__main__":
    unittest.main()
