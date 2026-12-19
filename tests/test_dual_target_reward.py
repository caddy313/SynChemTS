import unittest
import numpy as np

from reward.nampt_irak4_reward import NAMPTIRAK4Reward


class DualRewardTest(unittest.TestCase):
    def test_both_objectives_retained(self):
        reward = NAMPTIRAK4Reward.calc_reward_from_objective_values
        conf = {'pareto_search': True, '_pareto_vector_tree': True}
        a = reward([9, 4, 3, 2, 2], conf)
        b = reward([4, 9, 3, 2, 2], conf)
        np.testing.assert_allclose(a.objectives[:2], b.objectives[:2][::-1])
        self.assertGreater(a.objectives[0], a.objectives[1])
        with self.assertRaises(ValueError):
            reward([7, 7, 3, 2, 2], {})
        with self.assertRaises(ValueError):
            reward([7, 7, 3, 2, 2], {'pareto_search': True})

    def test_invalid_prediction_rejected(self):
        reward = NAMPTIRAK4Reward.calc_reward_from_objective_values
        for values in [[None, 7, 3, 2, 2], [float('nan'), 7, 3, 2, 2], [7, float('inf'), 3, 2, 2], [7]]:
            self.assertEqual(reward(values, {}), -1.0)

    def test_separate_predictor_columns(self):
        objectives = NAMPTIRAK4Reward.get_batch_objective_functions()
        self.assertEqual([f.__name__ for f in objectives],
                         ['predicted_NAMPT_pIC50', 'predicted_IRAK4_pIC50', 'SA_score',
                          'predicted_rat_oral_acute_toxicity_score', 'calculated_logP'])


if __name__ == '__main__':
    unittest.main()
