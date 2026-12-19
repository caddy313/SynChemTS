"""Independent pIC50 objectives for vector-reward Pareto MCTS."""
import numpy as np

from chemtsv2.abc import BatchReward
from reward.lbdd_reward import predict_molecules
from chemtsv2.pareto import ParetoFeedback
from chemtsv2.pareto_objectives import OBJECTIVE_NAMES, normalize_objectives


def predict_target(mols, conf, target):
    settings = dict(conf, lbdd_target=target,
                    lbdd_model_path=conf['lbdd_dual_models'][target],
                    lbdd_model_format='lightgbm_native', lbdd_standardize_parent=True)
    return predict_molecules(mols, settings)


class NAMPTIRAK4Reward(BatchReward):
    @staticmethod
    def get_batch_objective_functions():
        def predicted_NAMPT_pIC50(mols, confs):
            return predict_target(mols, confs[0], 'NAMPT').tolist()

        def predicted_IRAK4_pIC50(mols, confs):
            return predict_target(mols, confs[0], 'IRAK4').tolist()

        def SA_score(mols, confs):
            from data import sascorer
            return [sascorer.calculateScore(m) for m in mols]

        def predicted_rat_oral_acute_toxicity_score(mols, confs):
            conf = dict(confs[0], lbdd_target='Tox', lbdd_model_format='pickle',
                        lbdd_model_path=confs[0].get('toxicity_model_path', 'data/model/lgb_models.pickle'),
                        lbdd_standardize_parent=True)
            return predict_molecules(mols, conf).tolist()

        def calculated_logP(mols, confs):
            from rdkit.Chem import Crippen
            return [Crippen.MolLogP(m) for m in mols]

        return [predicted_NAMPT_pIC50, predicted_IRAK4_pIC50, SA_score,
                predicted_rat_oral_acute_toxicity_score, calculated_logP]

    @staticmethod
    def calc_reward_from_objective_values(values, conf, smiles=None):
        names = conf.get('pareto_objective_names', OBJECTIVE_NAMES)
        if len(values) != len(names) or any(v is None for v in values):
            return -1.0
        values = np.asarray(values, dtype=float)
        if not np.isfinite(values).all():
            return -1.0
        if not conf.get('pareto_search') or not conf.get('_pareto_vector_tree'):
            raise ValueError('Dual reward requires the Pareto search runner; scalar UCB is forbidden')
        return ParetoFeedback(normalize_objectives(values, conf))
