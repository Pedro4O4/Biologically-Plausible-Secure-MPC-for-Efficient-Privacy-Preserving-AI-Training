"""
The secure STDP CHAIN (several images in one run, W and theta staying secret-shared in between) must follow the
plaintext STDPTrainer applied image after image, and its cost must not depend on the input.
The integration tests need MP-SPDZ (replicated-ring-party.x) and are skipped without it.
Run them with their own copy of MP-SPDZ (MPSPDZ_ROOT=/tmp/spdz-<name>) when other jobs are running.
"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpc_real   # noqa: E402
import mpc_train  # noqa: E402
from lif_model import LIFLayer  # noqa: E402
from stdp import STDPTrainer    # noqa: E402

NEURON = {"beta": 0.9, "threshold": 3.0, "reset": "subtract", "w_norm": 4.0}
LEARN = {"threshold": 3.0, "lr": 0.05, "trace_decay": 0.8, "x_target": 2.0, "w_max": 1.0, "mu": 1.0, "theta_plus": 0.5}
T, N, H = 8, 16, 6


def layer(seed=1):
    return LIFLayer(N, H, NEURON, seed=seed)


def images(k, seed=5, p=0.6):
    return [(torch.rand(T, N, generator=torch.Generator().manual_seed(seed + i)) < p).float() for i in range(k)]


class TestPlainChain(unittest.TestCase):
    def test_the_chain_equals_the_real_trainer_applied_image_after_image(self):
        for seed in range(5):
            a, b = layer(seed), layer(seed)
            sl = images(4, seed + 20)
            out = mpc_train.plain_chain(a, LEARN, sl)
            tr = STDPTrainer(b, LEARN)
            for s in sl:
                tr.train_sample(s)
            self.assertTrue(torch.allclose(out["W"], b.W, atol=1e-5))
            self.assertTrue(torch.allclose(out["theta"], b.theta))

    def test_the_given_model_is_not_modified(self):
        a = layer()
        w, th = a.W.clone(), a.theta.clone()
        mpc_train.plain_chain(a, LEARN, images(3))
        self.assertTrue(torch.equal(a.W, w) and torch.equal(a.theta, th))

    def test_theta_is_carried_over_from_image_to_image(self):
        out = mpc_train.plain_chain(layer(), LEARN, images(3))
        wins = sum(1 for r in out["winners"] for x in r if x >= 0)
        self.assertGreater(wins, 0)
        self.assertAlmostEqual(float(out["theta"].sum()), wins * LEARN["theta_plus"], places=5)
        self.assertEqual(len(out["thetas"]), 3)

    def test_following_its_own_winners_changes_nothing(self):
        a = mpc_train.plain_chain(layer(), LEARN, images(3))
        b = mpc_train.plain_chain(layer(), LEARN, images(3), forced=a["winners"])
        self.assertTrue(torch.allclose(a["W"], b["W"]) and torch.equal(a["theta"], b["theta"]))

    def test_decision_gaps_are_recorded_for_every_step(self):
        out = mpc_train.plain_chain(layer(), LEARN, images(3))
        self.assertEqual(len(out["risks"]), 3 * T)
        self.assertTrue(all(r >= 0 for r in out["risks"]))


class TestParsingAndGuards(unittest.TestCase):
    def test_parse_full(self):
        text = ("WIN 0: 0 3\nTHETA 0: 0 0 32768\nWIN 1: 1 0\nTHETA 1: 32768 0 32768\nNWIN 2\n"
                "W 0: 65536 0 32768\nW 1: 1 2 3\n")
        winners, thetas, W = mpc_train.parse_full(text, NI=2, T=2, N=2, H=3)
        self.assertEqual(winners, [[-1, 2], [0, -1]])
        self.assertEqual(thetas[1].tolist(), [0.5, 0.0, 0.5])
        self.assertEqual(W[0].tolist(), [1.0, 0.0, 0.5])

    def test_parse_rejects_incomplete_or_malformed_output(self):
        good = "WIN 0: 0 3\nTHETA 0: 0 0 0\nNWIN 1\nW 0: 0 0 0\n"
        mpc_train.parse_full(good, NI=1, T=2, N=1, H=3)
        for bad in (good.replace("NWIN 1\n", ""), good.replace("THETA 0: 0 0 0\n", ""), good.replace("W 0: 0 0 0\n", ""),
                    good.replace("WIN 0: 0 3", "WIN 0: 0 9"),             # winner code beyond H
                    good.replace("WIN 0: 0 3", "WIN 0: 0")):              # too few steps
            with self.assertRaises(RuntimeError):
                mpc_train.parse_full(bad, NI=1, T=2, N=1, H=3)

    def test_compare_counts_wrong_winners_and_separates_free_from_forced(self):
        plain = {"winners": [[-1, 2], [1, -1]], "W": torch.zeros(2, 3), "theta": torch.zeros(3), "thetas": [torch.zeros(3)] * 2,
                 "risks": [0.5, 0.0001, 0.2, 0.3]}
        forced = {"W": torch.full((2, 3), 0.001), "theta": torch.zeros(3)}
        c = mpc_train.compare(plain, forced, [[-1, 2], [0, -1]], [torch.zeros(3)] * 2, torch.full((2, 3), 0.25))
        self.assertEqual((c["winner_mismatches"], c["first_mismatch"], c["images_all_winners_equal"]), (1, [1, 0], 1))
        self.assertAlmostEqual(c["free"]["max_weight_error"], 0.25, places=6)
        self.assertAlmostEqual(c["forced"]["max_weight_error"], 0.249, places=6)
        self.assertEqual(c["decision_gap"]["steps_below_1e-3"], 1)
        self.assertEqual(c["mismatch_risks"][0]["plain_margin_gap"], 0.2)

    def test_guards(self):
        a, sl = layer(), images(2)
        with self.assertRaises(RuntimeError):
            mpc_train.train_secure_stdp(a, {**LEARN, "mu": 2.0}, sl)
        with self.assertRaises(RuntimeError):
            mpc_train.train_secure_stdp(a, LEARN, [])
        with self.assertRaises(RuntimeError):
            mpc_train.train_secure_stdp(a, LEARN, [sl[0], sl[1][:4]])             # different T
        b = layer()
        b.theta = b.theta + 40000.0
        with self.assertRaises(RuntimeError):
            mpc_train.train_secure_stdp(b, LEARN, sl)                              # does not fit the fixed-point range

    def test_schedule_name_separates_the_options(self):
        args = [0.9, 3.0, 0.8, 0.05, 2.0, 1.0, 0.5, 4.0]
        names = {mpc_train.schedule_name("run", 5, T, N, H, args), mpc_train.schedule_name("run", 6, T, N, H, args),
                 mpc_train.schedule_name("run", 5, T, N, H, args, rn=True), mpc_train.schedule_name("full", 5, T, N, H, args)}
        self.assertEqual(len(names), 4)


@unittest.skipUnless(mpc_real.available()[0], "MP-SPDZ is not built")
class TestSecureChainFollowsPlaintext(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not mpc_real.RUN_LOCK.acquire(timeout=600):
            raise unittest.SkipTest("another MP-SPDZ job holds the lock")

    @classmethod
    def tearDownClass(cls):
        mpc_real.RUN_LOCK.release()

    def test_three_images_end_to_end(self):
        a, sl = layer(), images(3)
        before = a.W.clone()
        res = mpc_train.train_secure_stdp(a, LEARN, sl)
        c = res["check"]
        self.assertEqual(c["winner_mismatches"], 0)
        self.assertGreater(c["winning_steps_plain"], 0)
        self.assertLess(c["free"]["max_weight_error"], 1e-3)
        self.assertEqual(c["free"]["max_theta_error"], 0.0)
        self.assertTrue(torch.equal(a.W, before), "the model that was passed in must not be modified")

    def test_theta_and_weights_really_stay_shared_between_images(self):
        """Theta after the chain counts the wins of ALL images, so the state was carried from one image to the next."""
        res = mpc_train.train_secure_stdp(layer(), LEARN, images(3), measure_cost=False)
        wins = sum(1 for r in res["secure"]["winners"] for x in r if x >= 0)
        self.assertAlmostEqual(sum(res["secure"]["theta"]), wins * LEARN["theta_plus"], places=4)
        w0 = res["secure"]["W"]
        self.assertAlmostEqual(float(w0.sum(0).mean()), 4.0, places=2)             # normalised after the last image

    def test_cost_does_not_depend_on_the_spikes_and_grows_linearly(self):
        def cost(k, p, seed):
            return mpc_train.train_secure_stdp(layer(), LEARN, images(k, seed, p), validate=False)["total"]
        sparse, dense = cost(2, 0.05, 31), cost(2, 0.95, 77)
        self.assertEqual((sparse["rounds"], sparse["global_bytes"]), (dense["rounds"], dense["global_bytes"]))
        one, three = cost(1, 0.5, 5), cost(3, 0.5, 5)
        # Rounds are exactly linear. Bytes wobble on this tiny model (measured: per image 1.55 MB at N=1,2 but 1.62 MB at N=3,
        # +4.5%, deterministic and unexplained; on the real 784-100 model all N from 1 to 100 are within 0.06%), hence the margin.
        self.assertAlmostEqual(three["rounds"] / one["rounds"], 3.0, delta=0.02)
        self.assertAlmostEqual(three["global_bytes"] / one["global_bytes"], 3.0, delta=0.25)

    def test_round_to_nearest_variant_runs_and_costs_more(self):
        a, sl = layer(), images(2)
        default = mpc_train.train_secure_stdp(a, LEARN, sl)
        nearest = mpc_train.train_secure_stdp(a, LEARN, sl, rn=True)
        self.assertEqual(nearest["check"]["winner_mismatches"], 0)
        self.assertGreater(nearest["total"]["global_bytes"], default["total"]["global_bytes"])


if __name__ == "__main__":
    unittest.main()
