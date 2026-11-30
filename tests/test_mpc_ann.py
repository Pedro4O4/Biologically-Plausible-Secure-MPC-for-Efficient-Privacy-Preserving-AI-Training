"""
Stage 2: the secure ANN must agree with the plaintext network.
The first group needs only PyTorch (the plaintext emulation of the secure arithmetic).
The integration group needs MP-SPDZ (replicated-ring-party.x) and is skipped without it.
"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpc_ann    # noqa: E402
import mpc_real   # noqa: E402
from ann_model import ANN   # noqa: E402

LSB = 2.0 ** -mpc_ann.FRAC_BITS
N, H, C, B = 16, 6, 3, 2          # tiny shape for the integration tests; lr = 1/8, so lr/B = 2^-4 and the shift is 20


def tiny(seed=0, steps=1):
    torch.manual_seed(seed)
    w1, w2 = mpc_ann.weights_from_ann(ANN(N, H, C))
    g = torch.Generator().manual_seed(seed + 1)
    x = torch.rand(steps * B, N, generator=g, dtype=torch.float64)
    labels = torch.randint(0, C, (steps * B,), generator=g)
    return w1, w2, x, labels


class TestEmulation(unittest.TestCase):
    def test_shift_folds_the_learning_rate_and_the_batch_size(self):
        self.assertEqual(mpc_ann.shift_for(0.125, 2), 16 + 4)
        self.assertEqual(mpc_ann.shift_for(0.25, 64), 16 + 8)
        with self.assertRaises(ValueError):
            mpc_ann.shift_for(0.1, 64)                     # not a power of two: it would need a second truncation

    def test_weights_from_ann_put_the_bias_in_the_last_row(self):
        torch.manual_seed(0)
        model = ANN(N, H, C)
        w1, w2 = mpc_ann.weights_from_ann(model)
        self.assertEqual(tuple(w1.shape), (N + 1, H))
        self.assertEqual(tuple(w2.shape), (H + 1, C))
        x = torch.rand(5, N)
        xa = torch.cat([x.double(), torch.ones(5, 1, dtype=torch.float64)], 1)
        h = torch.relu(xa @ w1)
        out = torch.cat([h, torch.ones(5, 1, dtype=torch.float64)], 1) @ w2
        self.assertTrue(torch.allclose(out.float(), model(x), atol=1e-5))

    def test_fixed_point_forward_is_close_to_the_plaintext_network(self):
        torch.manual_seed(0)
        model = ANN(N, H, C)
        w1, w2 = mpc_ann.weights_from_ann(model)
        x = torch.rand(8, N)
        sim = mpc_ann.FixedMLP(w1, w2, 8, 0.125)
        z2 = sim.forward(mpc_ann.augment(mpc_ann.to_raw(x)))["z2"] / mpc_ann.SCALE
        self.assertLess(float((z2.float() - model(x).detach()).abs().max()), 20 * LSB)

    def test_one_step_matches_float_to_a_few_lsb(self):
        w1, w2, x, labels = tiny()
        y1 = torch.nn.functional.one_hot(labels, C).double()
        xr = mpc_ann.to_raw(x)
        f1, f2, _, _ = mpc_ann.float_reference(mpc_ann.to_raw(w1) / mpc_ann.SCALE, mpc_ann.to_raw(w2) / mpc_ann.SCALE, xr / mpc_ann.SCALE, y1, 0.125, B, 1)
        sim = mpc_ann.FixedMLP(w1, w2, B, 0.125, "prob", seed=0)
        sim.step(mpc_ann.augment(xr), y1)
        self.assertLess(float((sim.W1 / mpc_ann.SCALE - f1).abs().max()), 5 * LSB)
        self.assertLess(float((sim.W2 / mpc_ann.SCALE - f2).abs().max()), 5 * LSB)
        self.assertGreater(float((sim.W2 - mpc_ann.to_raw(w2)).abs().max()), 0)          # the weights did move

    def test_truncation_modes(self):
        sim = mpc_ann.FixedMLP(torch.zeros(N + 1, H), torch.zeros(H + 1, C), B, 0.125)
        v = torch.full((200_000,), 5.0, dtype=torch.float64)            # 5 / 16 = 0.3125
        sim.mode = "prob"
        self.assertAlmostEqual(float(sim.trunc(v, 4).mean()), 0.3125, delta=0.01)    # unbiased on average
        sim.mode = "floor"
        self.assertEqual(float(sim.trunc(v, 4).mean()), 0.0)                          # always rounds down: biased
        sim.mode = "nearest"
        self.assertEqual(float(sim.trunc(v, 4).mean()), 0.0)
        self.assertEqual(float(sim.trunc(torch.tensor([8.0], dtype=torch.float64), 4)), 1.0)    # half rounds up
        self.assertEqual(float(sim.trunc(torch.tensor([-5.0], dtype=torch.float64), 4)), 0.0)    # -0.3125 -> 0

    def test_a_gradient_too_big_for_the_secure_program_is_refused_or_counted(self):
        w1, w2, x, labels = tiny()
        y1 = torch.nn.functional.one_hot(labels, C).double()
        big = mpc_ann.FixedMLP(w1 * 4000, w2 * 4000, B, 0.125)
        with self.assertRaises(RuntimeError):
            big.step(mpc_ann.augment(mpc_ann.to_raw(x)), y1)
        lax = mpc_ann.FixedMLP(w1 * 4000, w2 * 4000, B, 0.125, strict=False)
        lax.step(mpc_ann.augment(mpc_ann.to_raw(x)), y1)
        self.assertGreater(lax.overflows, 0)

    def test_loss_variants_only_change_the_output_error(self):
        w1, w2, x, labels = tiny()
        y1 = torch.nn.functional.one_hot(labels, C).double()
        xa = mpc_ann.augment(mpc_ann.to_raw(x))
        for loss in ("mse", "relunorm", "softmax"):
            sim = mpc_ann.FixedMLP(w1, w2, B, 0.125, "prob", loss, seed=0)
            f = sim.step(xa, y1)
            self.assertEqual(tuple(f["d2"].shape), (B, C))

    def test_parse_table_reads_signed_raw_integers_and_rejects_incomplete_output(self):
        text = f"W1 0: 65536 {2 ** 64 - 32768}\nW1 1: 1 2\nTime = 1 seconds\n"
        t = mpc_ann.parse_table(text, "W1", 2, 2)
        self.assertEqual(t.tolist(), [[65536.0, -32768.0], [1.0, 2.0]])
        with self.assertRaises(RuntimeError):
            mpc_ann.parse_table(text, "W1", 3, 2)
        with self.assertRaises(RuntimeError):
            mpc_ann.parse_table(text, "W1", 2, 3)

    def test_schedule_name_matches_what_mp_spdz_creates(self):
        self.assertEqual(mpc_ann.schedule_name("full", 64, 784, 100, 10, 24, 2), "secure_ann-full-64-784-100-10-24-2")
        self.assertEqual(mpc_ann.schedule_name("run", 64, 784, 100, 10, 24, 1, rn=True), "secure_ann-run-64-784-100-10-24-1-rn")

    def test_operation_counts_follow_the_shapes(self):
        c = mpc_ann.operation_counts(64, 784, 100, 10)
        self.assertEqual(c["comparisons"], 6400)
        self.assertEqual(c["truncations"]["update"], 785 * 100 + 101 * 10)
        self.assertEqual(c["matrix_product_outputs"]["bwd1"], 78500)
        self.assertEqual(c["truncations_total"], 6400 + 640 + 6400 + 78500 + 1010)

    def test_epoch_estimate_is_labelled_as_an_estimate(self):
        e = mpc_ann.epoch_estimate({"rounds": 10, "global_bytes": 1000}, 64, 5000)
        self.assertAlmostEqual(e["steps"], 5000 / 64)
        self.assertAlmostEqual(e["global_bytes"], 1000 * 5000 / 64)
        self.assertIn("estimate", e["label"])


@unittest.skipUnless(mpc_real.available()[0], "MP-SPDZ is not built")
class TestSecureEqualsPlaintext(unittest.TestCase):
    def test_two_training_steps_on_shares_equal_plaintext(self):
        w1, w2, x, labels = tiny(steps=2)
        with mpc_real.RUN_LOCK:
            r = mpc_ann.run_secure_ann(w1, w2, x, labels, 0.125, B, steps=2, n_classes=C, with_losses=False, with_rn=True)
        c = r["check"]
        for key in ("z2_vs_float", "w1_vs_float", "w2_vs_float", "z2_vs_fixed_emulation", "w1_vs_fixed_emulation", "w2_vs_fixed_emulation"):
            self.assertLess(c[key]["max"], 2e-3, key)               # a few LSB, ReLU flips excepted
        self.assertGreater(c["w2_moved"]["max"], 1e-3)               # training really changed the secret weights
        self.assertEqual(c["pred_agree_with_float"], 1.0)
        self.assertEqual(r["inference"]["agree"], r["inference"]["of"])
        parts = {p["mode"]: p["per_step"] for p in r["parts"]}
        self.assertEqual(parts["loss"]["global_bytes"], 0)                           # d2 = z2 - y is local
        self.assertEqual(parts["bwd2"]["global_bytes"], 24 * (H + 1) * C)            # one reshare (3 x 8 bytes) per output, nothing per product
        self.assertEqual(parts["bwd1"]["global_bytes"], 24 * (N + 1) * H)
        self.assertGreater(parts["relu"]["global_bytes"], parts["fwd1"]["global_bytes"] / 4)
        self.assertGreater(parts["update"]["global_bytes"], parts["bwd1"]["global_bytes"])    # a truncation per weight costs far more than the product
        total, summed = r["total_per_step"]["global_bytes"], r["sum_of_parts"]["global_bytes"]
        self.assertLess(abs(total - summed) / total, 0.05)                           # the parts add up to the whole step
        self.assertGreater(r["round_nearest_per_step"]["global_bytes"], 2 * total)   # exact rounding is dearer (docs/threat-model.md, L7)
        self.assertLessEqual(r["per_step_big_preprocessing_batch"]["rounds"], r["total_per_step"]["rounds"])   # equal here: too little preprocessing to batch

    def test_cost_does_not_depend_on_the_data_or_the_weights(self):
        with mpc_real.RUN_LOCK:
            a = mpc_ann.step_cost(B, N, H, C, 0.125)
            w1, w2, x, labels = tiny(seed=5)
            b = mpc_ann.step_cost(B, N, H, C, 0.125, w1=w1 * 5, w2=w2, x=torch.zeros(B, N, dtype=torch.float64), labels=labels)
        self.assertEqual(a["per_run"]["default"]["rounds"], b["per_run"]["default"]["rounds"])
        self.assertEqual(a["per_run"]["default"]["global_bytes"], b["per_run"]["default"]["global_bytes"])


if __name__ == "__main__":
    unittest.main()
