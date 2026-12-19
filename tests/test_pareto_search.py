import logging
import pickle
import unittest
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np

from chemtsv2.mcts import State
from chemtsv2.pareto import ParetoFeedback, front_indices, hypervolume_2d, hypervolume_estimate, normalize_pic50, ranks_and_crowding
from chemtsv2.pareto_objectives import normalize_objectives
from chemtsv2.pareto_mcts import ParetoNode, ParetoMCTS
from reward.nampt_irak4_reward import NAMPTIRAK4Reward
from chemtsv2.utils import back_propagation


class ParetoSearchTest(unittest.TestCase):
    def test_front_tradeoffs_duplicates_and_dominance(self):
        points = [[9,4], [4,9], [7,7], [6,6], [7,7], [3,3]]
        self.assertEqual(front_indices(points).tolist(), [0,1,2,4])
        self.assertEqual(front_indices([[1,1],[2,1],[2,1],[1,0]]).tolist(), [1,2])

    def test_front_matches_independent_bruteforce(self):
        points = np.random.default_rng(42).integers(0, 15, size=(200, 2))
        expected = [i for i, row in enumerate(points)
                    if not any(np.all(other >= row) and np.any(other > row) for other in points)]
        self.assertEqual(front_indices(points).tolist(), expected)

    def test_normalization_preserves_dominance(self):
        points = np.array([[9,4],[4,9],[7,7],[6,6]])
        self.assertEqual(front_indices(points).tolist(), front_indices(normalize_pic50(points)).tolist())

    def test_hypervolume_known_union(self):
        self.assertAlmostEqual(hypervolume_2d([[.8,.4],[.4,.8],[.1,.1]]), .48)
        self.assertEqual(hypervolume_2d([]), 0)

    def test_ranks_crowding_zero_range(self):
        ranks, distance = ranks_and_crowding([[9,4],[4,9],[7,7],[6,6]])
        self.assertEqual(ranks.tolist(), [0,0,0,1])
        self.assertTrue(np.isinf(distance[:2]).all())
        ranks, distance = ranks_and_crowding([[7,7],[7,7]])
        self.assertEqual(ranks.tolist(), [0,0])
        np.testing.assert_array_equal(distance, [0,0])

    def test_vector_backprop_clone_and_penalty(self):
        conf = dict(c_val=0, random_generator=np.random.default_rng(4))
        root = ParetoNode(state=State(), conf=conf)
        child = root.add_node('C', root.state.clone(include_visit=True, include_total_reward=True))
        feedback = ParetoFeedback([.8,.2])
        back_propagation(child, feedback)
        np.testing.assert_allclose(root.state.pareto_reward_sum, [.8,.2])
        np.testing.assert_allclose(child.state.pareto_reward_sum, [.8,.2])
        second = root.add_node('N', root.state.clone(include_visit=True, include_total_reward=True))
        self.assertEqual(second.state.visits, 0)
        np.testing.assert_allclose(second.state.pareto_reward_sum, [0,0])
        back_propagation(second, -1)
        np.testing.assert_allclose(root.state.pareto_reward_sum, [-.2,-.8])
        saved = pickle.loads(pickle.dumps(root))
        np.testing.assert_allclose(saved.state.pareto_reward_sum, root.state.pareto_reward_sum)

    def test_selection_never_uses_scalar_diagnostic(self):
        conf = dict(c_val=0, random_generator=np.random.default_rng(123))
        root = ParetoNode(state=State(), conf=conf)
        for label, values in [('C',[.9,.3]),('N',[.3,.9]),('O',[.7,.7]),('S',[.2,.2])]:
            child = root.add_node(label, State())
            child.update(ParetoFeedback(values))
            child.state.total_reward = 1000000 if label == 'S' else -1000000
        choices = {root.select_node(None, logging.getLogger()).position for _ in range(300)}
        self.assertEqual(choices, {'C','N','O'})

    def test_unvisited_and_feedback_scaling(self):
        self.assertEqual(front_indices([[np.inf,np.inf],[.9,.9]]).tolist(), [0])
        feedback = pickle.loads(pickle.dumps(ParetoFeedback([.8,.2]) * 0))
        np.testing.assert_allclose(feedback.objectives, [0,0])

    def test_five_dimensional_directions_and_interval(self):
        values = [[7,7,2,2,2], [7,7,5,2,2], [7,7,2,5,2], [7,7,2,2,6]]
        scores = normalize_objectives(values, {})
        self.assertEqual(scores.shape, (4,5))
        self.assertGreater(scores[0,2], scores[1,2])
        self.assertGreater(scores[0,3], scores[2,3])
        self.assertGreater(scores[0,4], scores[3,4])
        self.assertEqual(front_indices(scores).tolist(), [0])
        plateau = normalize_objectives([[7,7,2,2,1],[7,7,2,2,3]], {})
        np.testing.assert_allclose(plateau[:,4], [1,1])

    def test_multidimensional_front_against_bruteforce(self):
        points = np.random.default_rng(12).integers(0, 5, size=(120,5))
        expected = [i for i, row in enumerate(points)
                    if not any(np.all(other >= row) and np.any(other > row) for other in points)]
        self.assertEqual(front_indices(points).tolist(), expected)

    def test_five_dimensional_backprop_and_hv(self):
        root = ParetoNode(state=State(), conf=dict(pareto_dimensions=5, c_val=1))
        child = root.add_node('C', State())
        feedback = ParetoFeedback([.8,.7,.6,.5,.4])
        back_propagation(child, feedback)
        np.testing.assert_allclose(root.state.pareto_reward_sum, feedback.objectives)
        estimate = hypervolume_estimate([[.5]*5])
        self.assertAlmostEqual(estimate, .5**5, delta=.005)
        self.assertEqual(estimate, hypervolume_estimate([[.5]*5]))

    def test_real_framework_flush_and_checkpoint_preserve_vectors(self):
        # A committed-state unit fixture, not an RNN generation/smoke experiment.
        with tempfile.TemporaryDirectory() as folder:
            conf = dict(pareto_search=True, batch_reward_calculation=True, c_val=1.0,
                output_dir=folder, restart=False, threshold_type='generation_num',generation_num=10000,
                unique_valid_only=True, checkpoint_file='state.pkl',random_generator=np.random.default_rng(24),
                record_generation_phase=True)
            def build(config):
                return ParetoMCTS(root_state=State(),conf=config,tokens=[],model=None,syn_tokens=[],syn_model=None,
                    reward_calculator=NAMPTIRAK4Reward,policy_evaluator=None,logger=logging.getLogger())
            tree = build(conf)
            raw = [[7,8,2,2,2],[8,7,3,2,2]]
            for gid, (smiles, values) in enumerate(zip(['CCO','CCN'],raw)):
                feedback = NAMPTIRAK4Reward.calc_reward_from_objective_values(values, conf)
                tree.acceptance.commit(smiles,gid,None,dict(geometry_passed=False))
                tree.valid_smiles_list.append(smiles)
                tree.objective_values_list.append(values)
                tree.reward_values_list.append(feedback)
                tree.generated_id_list.append(gid)
                tree.depth_list.append(1)
                tree.elapsed_time_list.append(1.)
                tree.filter_check_list.append(1)
                tree.generation_phase_list.append('round_1')
                tree.source_model_list.append('default')
                tree.provenance_list.append(tree.acceptance.records[gid])
                tree.rootnode.update(feedback)
            tree.total_valid_num=2
            tree.gid=2
            tree.flush()
            table = pd.read_csv(tree.output_path)
            self.assertEqual(len(table),2)
            self.assertTrue(np.isfinite(table.iloc[:, :2].select_dtypes(include='number')).all().all())
            self.assertTrue((Path(folder)/'pareto_front.csv').is_file())
            expected = tree.rootnode.state.pareto_reward_sum.copy()
            tree.save_checkpoint()
            restored = build(dict(conf,restart=True))
            restored.load_checkpoint()
            np.testing.assert_allclose(restored.rootnode.state.pareto_reward_sum,expected)
            self.assertEqual(restored.acceptance.seen,{'CCO','CCN'})
            self.assertEqual(restored.total_valid_num,2)


if __name__ == '__main__':
    unittest.main()
