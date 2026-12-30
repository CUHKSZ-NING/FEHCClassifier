import unittest

import numpy as np

from Tools import StratifiedScore
from Individual import Individual


class FitnessTests(unittest.TestCase):
    def test_all_rows_contribute_regardless_of_order(self):
        y = np.array([-1] * 4 + [2] * 4)
        scores = np.array([.01, .99, .99, .99, .01, .99, .01, .01])
        for order in (np.arange(8), [1, 0, 2, 3, 5, 4, 6, 7]):
            fitness, validation = StratifiedScore(y[order], scores[order], np.ones(2))
            np.testing.assert_allclose(validation, [.255, .255])
            self.assertAlmostEqual(fitness, .255)

    def test_invalid_split_cannot_beat_negative_fitness(self):
        candidate = Individual(num_base_estimators=1)
        candidate.chromosome['feature'] = np.array([1])
        candidate.chromosome['label'] = np.array([0, 0])
        candidate.get_fitness(np.zeros((4, 1)), np.array([0, 0, 1, 1]), {}, np.ones(2))
        self.assertEqual(candidate.fitness, -np.inf)

    def test_singleton_and_unequal_class_sizes(self):
        fitness, validation = StratifiedScore(
            np.array([-1, -1, 2]), np.array([.1, .3, .6]), np.ones(2))
        np.testing.assert_allclose(validation, [.8, .6])
        self.assertAlmostEqual(fitness, .7)
