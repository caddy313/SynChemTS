"""Batch ligand-based predictions from the user-supplied LightGBM models."""
import pickle
from functools import lru_cache

import numpy as np
from rdkit.Chem import AllChem
from chemtsv2.abc import BatchReward


@lru_cache(maxsize=4)
def load_predictor(path, target, model_format='pickle'):
    if model_format == 'lightgbm_native':
        import lightgbm
        return lightgbm.Booster(model_file=path)
    if model_format == 'xgboost_native':
        import xgboost
        model = xgboost.XGBRegressor(n_jobs=1)
        model.load_model(path)
        model.set_params(n_jobs=1)
        return model
    if model_format != 'pickle':
        raise ValueError(f'Unsupported LBDD model format: {model_format}')
    with open(path, 'rb') as handle:
        models = pickle.load(handle)
    # Use the saved native Booster to avoid sklearn-wrapper version drift.
    return models[target]._Booster


def predict_molecules(mols, conf):
    target = conf['lbdd_target']
    booster = load_predictor(conf.get('lbdd_model_path', 'data/model/lgb_models.pickle'), target,
                             conf.get('lbdd_model_format', 'pickle'))
    if conf.get('lbdd_standardize_parent', False):
        from rdkit.Chem.MolStandardize import rdMolStandardize
        mols = [rdMolStandardize.Uncharger().uncharge(
            rdMolStandardize.FragmentParent(rdMolStandardize.Cleanup(m))) for m in mols]
    features = np.asarray([AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) for m in mols], dtype=np.float32)
    xgboost_model = conf.get('lbdd_model_format') == 'xgboost_native'
    n_features = booster.n_features_in_ if xgboost_model else booster.num_feature()
    if n_features != 2048:
        raise ValueError('Expected a 2048-bit Morgan fingerprint predictor')
    values = np.asarray(booster.predict(features) if xgboost_model else
                        booster.predict(features, num_threads=1), dtype=float)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite LBDD prediction')
    return values


class LBDDReward(BatchReward):
    @staticmethod
    def get_batch_objective_functions():
        def predicted_activity(mols, confs):
            return predict_molecules(mols, confs[0]).tolist()
        return [predicted_activity]

    @staticmethod
    def calc_reward_from_objective_values(values, conf, smiles=None):
        if values[0] is None or not np.isfinite(values[0]):
            return -1.0
        return float(np.tanh(values[0] / 10.0))
