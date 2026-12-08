"""
Secure SNN pipeline after STDP (src/mpc_pipeline.py, mpc/secure_pipeline.mpc).

Part 1 needs no MP-SPDZ: parsing, the input file layout, the plaintext reference.
Part 2 (skipped without MP-SPDZ) puts a tiny model (8 inputs, 4 neurons, 5 steps) into the persistence files as shares, then
computes the hidden counts, trains the readout and predicts on shares. Counts must equal the plaintext layer exactly; the readout
weights must stay within a few LSB of the emulation of the same integer arithmetic; predictions must agree.
Use a private copy of MP-SPDZ when other jobs run (MPSPDZ_ROOT=/home/pedro/spdz-copies/<name>).
"""

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import mpc_pipeline as P   # noqa: E402
import mpc_readout         # noqa: E402
import mpc_real            # noqa: E402
from lif_model import LIFLayer  # noqa: E402

NEURON = {"beta": 0.9, "threshold": 3.0, "reset": "subtract", "w_norm": 4.0}
T, N, H, THR, B, LR = 5, 8, 4, 1.5, 2, 0.05


class TestPlain(unittest.TestCase):
    def test_parse_table_reads_signed_values(self):
        text = "noise\nWT 0: 1 18446744073709551615\nWT 1: 3 4\n"
        got = P.parse_table(text, "WT", 2, 2)
        self.assertEqual(got.tolist(), [[1, -1], [3, 4]])

    def test_parse_table_refuses_missing_rows(self):
        with self.assertRaises(RuntimeError):
            P.parse_table("WT 0: 1 2\n", "WT", 2, 2)

    def test_predict_raw_breaks_ties_to_the_lower_class(self):
        Wt = torch.zeros(10, 3, dtype=torch.int64)
        self.assertEqual(P.predict_raw(Wt, torch.ones(2, 2, dtype=torch.int64)).tolist(), [0, 0])

    def test_order_file_is_stable(self):
        a = P.order_file([[0, 1], [1, 0]])
        b = P.order_file([[0, 1], [1, 0]])
        self.assertEqual(a, b)


def tiny_model(seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.round(torch.rand(N, H, generator=g) * 2 ** 10) / 2 ** 10     # exact in 16 fractional bits
    theta = torch.tensor([0.0, 0.5, 1.0, 0.25])
    return W, theta


def tiny_data(n, seed):
    g = torch.Generator().manual_seed(seed)
    spikes = [(torch.rand(T, N, generator=g) < 0.5).float() for _ in range(n)]
    labels = torch.randint(0, 10, (n,), generator=g).tolist()
    return spikes, labels


@unittest.skipUnless(mpc_real.available()[0], "MP-SPDZ is not built")
class TestSecure(unittest.TestCase):
    def test_counts_readout_and_predictions_match_plaintext(self):
        ntr, nte = 6, 4
        W, theta = tiny_model()
        order = mpc_readout.make_order(ntr, B, 2, seed=0).tolist()
        P.init_model(W, theta, T, N, H, NEURON["beta"], THR, B, LR, order)
        tr, ytr = tiny_data(ntr, 1)
        te, _ = tiny_data(nte, 2)
        P.write_inputs(tr, ytr, te)
        text, costs, _ = P.run("full", ntr, nte, T, N, H, NEURON["beta"], THR, B, LR, order)
        self.assertIsNotNone(costs)

        layer = LIFLayer(N, H, NEURON)
        layer.W, layer.theta = W.clone(), theta.clone()
        ctr, cte = P.plain_counts(layer, tr, THR), P.plain_counts(layer, te, THR)
        self.assertTrue(torch.equal(P.parse_table(text, "CNTR", ntr, H), ctr))
        self.assertTrue(torch.equal(P.parse_table(text, "CNTE", nte, H), cte))

        Wsec = P.parse_table(text, "WT", 10, H + 1)
        Wemu = P.plain_readout(ctr, ytr, order, LR, mode="nearest")
        self.assertLessEqual(int((Wsec - Wemu).abs().max()), 8)
        pred = P.parse_table(text, "PRED", 1, nte)[0]
        self.assertTrue(torch.equal(pred, P.predict_raw(Wsec, cte)))


if __name__ == "__main__":
    unittest.main()
