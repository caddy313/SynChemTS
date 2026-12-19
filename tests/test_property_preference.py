import unittest

import pandas as pd

from chemtsv2.property_preference import joint_property_pass, rank_mothers


class ParentPreferenceTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            'canonical_smiles': ['Cc1ccccc1', 'CCc1ccccc1', 'C1CCCCC1'],
            'predicted_NAMPT_pIC50': [6., 6., 6.],
            'predicted_IRAK4_pIC50': [6., 6., 6.],
            'SA_score': [3., 3., 3.],
            'predicted_rat_oral_acute_toxicity_score': [3., 3., 3.],
            'calculated_logP': [1., 3., 2.],
            'pareto_rank': [0, 1, 2],
            'crowding_distance': [1., 1., 1.],
        })

    def test_inclusive_property_bounds(self):
        self.assertTrue(joint_property_pass(self.frame).all())
        self.frame.loc[0, 'predicted_IRAK4_pIC50'] = 5.99
        self.frame.loc[1, 'calculated_logP'] = 3.01
        self.frame.loc[2, 'SA_score'] = 3.01
        self.assertFalse(joint_property_pass(self.frame).any())

    def test_scaffolds_rotate_within_tier(self):
        ranked = rank_mothers(self.frame)
        self.assertEqual(ranked.index.tolist(), [0, 2, 1])
        self.assertEqual(ranked.scaffold_round.tolist(), [0, 0, 1])

    def test_property_tier_precedes_pareto_rank(self):
        self.frame.loc[0, 'predicted_NAMPT_pIC50'] = 5.99
        ranked = rank_mothers(self.frame)
        self.assertEqual(ranked.index.tolist(), [1, 2, 0])
        self.assertEqual(ranked.property_tier.tolist(), [1, 1, 2])
