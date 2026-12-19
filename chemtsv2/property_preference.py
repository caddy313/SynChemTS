"""Prespecified mother selection and common evaluation for the isolated V1."""
import numpy as np
from rdkit import Chem
from rdkit.Chem import QED
from rdkit.Chem.Scaffolds import MurckoScaffold


def joint_property_pass(frame):
    return (frame.predicted_NAMPT_pIC50.ge(6)
            & frame.predicted_IRAK4_pIC50.ge(6)
            & frame.SA_score.le(3)
            & frame.predicted_rat_oral_acute_toxicity_score.le(3)
            & frame.calculated_logP.between(1, 3))


def annotate(frame):
    frame = frame.copy()
    mols = [Chem.MolFromSmiles(s) for s in frame.canonical_smiles]
    if any(m is None for m in mols):
        raise ValueError('Cannot annotate an invalid accepted molecule')
    frame['QED'] = [QED.qed(m) for m in mols]
    frame['murcko_scaffold'] = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) or '<acyclic>' for m in mols]
    frame['joint_property_pass'] = joint_property_pass(frame)
    return frame


def rank_mothers(frame):
    """Within each property tier, try one molecule per scaffold before repeats."""
    frame = annotate(frame)
    frame['property_tier'] = np.select(
        [frame.joint_property_pass & frame.QED.ge(.6), frame.joint_property_pass],
        [0, 1], default=2)
    frame = frame.sort_values(['property_tier', 'pareto_rank', 'crowding_distance', 'canonical_smiles'],
                              ascending=[True, True, False, True], kind='stable')
    frame['scaffold_round'] = frame.groupby(['property_tier', 'murcko_scaffold'], sort=False).cumcount()
    return frame.sort_values(
        ['property_tier', 'scaffold_round', 'pareto_rank', 'crowding_distance', 'canonical_smiles'],
        ascending=[True, True, True, False, True], kind='stable')
