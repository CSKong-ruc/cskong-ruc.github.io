import unittest

import numpy as np

import rnn


class TestRNN(unittest.TestCase):
    def test_data_split(self):
        labels, train, test = rnn.split_data()
        self.assertEqual((len(labels), len(train), len(test)), (18, 216, 72))
        self.assertEqual(len({word for word, _ in train + test}), 288)
        self.assertEqual(rnn.split_data(), (labels, train, test))

    def test_encoding(self):
        x = rnn.encode(["Lí", "O'Neil"])
        self.assertEqual(x.shape, (5, 2, 26))
        np.testing.assert_array_equal(x[:, 0].sum(axis=1), [1, 1, 0, 0, 0])
        self.assertEqual(x[0, 0, 11], 1.0)
        with self.assertRaises(ValueError):
            rnn.encode(["123"])

    def test_batch_matches_unpadded(self):
        p = rnn.init()
        names = ["Li", "Martins", "Novak"]
        batched, _, _ = rnn.forward(p, rnn.encode(names), 0.01)
        for i, name in enumerate(names):
            single, _, _ = rnn.forward(p, rnn.encode([name]), 0.01)
            np.testing.assert_allclose(batched[i], single[0], atol=1e-12)
        np.testing.assert_allclose(np.exp(batched).sum(axis=1), 1)

    def test_bptt_finite_differences(self):
        # Check every parameter of a small network, including the padded path.
        p = rnn.init(seed=5, hidden=3)
        x, y = rnn.encode(["Li", "Silva"]), np.array([1, 13])
        eps = 1e-6

        def loss():
            scores, _, _ = rnn.forward(p, x, slope)
            return -scores[np.arange(len(y)), y].mean()

        for slope in rnn.SLOPES.values():
            _, analytic = rnn.loss_grad(p, x, y, slope)
            for key, weights in p.items():
                numerical = np.zeros_like(weights)
                for index in np.ndindex(weights.shape):
                    old = weights[index]
                    weights[index] = old + eps
                    hi = loss()
                    weights[index] = old - eps
                    lo = loss()
                    weights[index] = old
                    numerical[index] = (hi - lo) / (2 * eps)
                np.testing.assert_allclose(analytic[key], numerical, atol=1e-8, rtol=1e-5)

    def test_clip_global_direction_and_large_norm(self):
        grad = {"a": np.array([3e200]), "b": np.array([4e200])}
        self.assertAlmostEqual(rnn.clip_grad(grad, None) / 1e200, 5)
        rnn.clip_grad(grad, 1.0)
        np.testing.assert_allclose([grad["a"][0], grad["b"][0]], [0.6, 0.8])
        rnn.clip_grad(grad, 2.0)
        self.assertAlmostEqual(rnn.norm(grad), 1)

    def test_probe(self):
        measurements = list(rnn.probe())
        self.assertEqual(len(measurements), 32)
        for gain, length, _, raw, clipped in measurements:
            self.assertTrue(np.isfinite(raw))
            self.assertAlmostEqual(clipped, min(raw, 1.0))
            if length == 1024:
                self.assertTrue(raw > 1e100 if gain == 1.55 else raw < 10)

    def test_sgd_comparison(self):
        for slope in rnn.SLOPES.values():
            free = list(rnn.trajectory(0.1, slope, None))
            clipped = list(rnn.trajectory(0.1, slope, 1.0))
            self.assertEqual(free[0][1:3], clipped[0][1:3])
            self.assertGreater(free[0][-1], clipped[0][-1])
            self.assertNotEqual(free[1][1], clipped[1][1])
            self.assertIsNone(free[-1][1])
            self.assertEqual(len(clipped), 21)
            self.assertTrue(all(r[-1] <= 0.1 + 1e-12 for r in clipped[:-1]))


if __name__ == "__main__":
    unittest.main()
