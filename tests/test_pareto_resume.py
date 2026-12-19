"""Selection trajectory continuity across the actual framework's checkpoint API."""
import logging
import tempfile
import unittest

import numpy as np

from chemtsv2.mcts import State
from chemtsv2.pareto import ParetoFeedback
from chemtsv2.pareto_mcts import ParetoMCTS
from chemtsv2.utils import back_propagation
from reward.nampt_irak4_reward import NAMPTIRAK4Reward


class ParetoResumeTests(unittest.TestCase):
    def test_rng_and_vector_selection_trajectory_resume_exactly(self):
        with tempfile.TemporaryDirectory() as folder:
            conf=dict(pareto_search=True,batch_reward_calculation=True,c_val=1.0,
                output_dir=folder,restart=False,threshold_type='generation_num',generation_num=10000,
                unique_valid_only=True,checkpoint_file='state.pkl',random_generator=np.random.default_rng(42))
            def build(config):
                return ParetoMCTS(root_state=State(),conf=config,tokens=[],model=None,syn_tokens=[],syn_model=None,
                    reward_calculator=NAMPTIRAK4Reward,policy_evaluator=None,logger=logging.getLogger())
            tree=build(conf)
            scores={'C':[.9,.4,.7,.6,.8],'N':[.4,.9,.6,.8,.7],'O':[.7,.7,.8,.7,.6]}
            for token,score in scores.items():
                child=tree.rootnode.add_node(token,State())
                back_propagation(child,ParetoFeedback(score))
            for _ in range(17):
                child=tree.rootnode.select_node(None,logging.getLogger())
                back_propagation(child,ParetoFeedback(scores[child.position]))
            tree.save_checkpoint()
            expected=[]
            for _ in range(100):
                child=tree.rootnode.select_node(None,logging.getLogger())
                expected.append(child.position)
                back_propagation(child,ParetoFeedback(scores[child.position]))
            restored=build(dict(conf,restart=True))
            restored.load_checkpoint()
            observed=[]
            for _ in range(100):
                child=restored.rootnode.select_node(None,logging.getLogger())
                self.assertIs(child.conf,restored.conf)
                observed.append(child.position)
                back_propagation(child,ParetoFeedback(scores[child.position]))
            self.assertEqual(observed,expected)
            np.testing.assert_allclose(restored.rootnode.state.pareto_reward_sum,tree.rootnode.state.pareto_reward_sum)
            self.assertEqual(restored.rootnode.state.visits,tree.rootnode.state.visits)


if __name__=='__main__':unittest.main()
