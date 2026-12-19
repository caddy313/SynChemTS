"""Fixed preference transforms; all search coordinates are maximized."""
import numpy as np
from chemtsv2.pareto import normalize_pic50

OBJECTIVE_NAMES = ['predicted_NAMPT_pIC50', 'predicted_IRAK4_pIC50', 'SA_score',
                   'predicted_rat_oral_acute_toxicity_score', 'calculated_logP']


def normalize_objectives(values, conf):
    values = np.asarray(values, dtype=float)
    names = conf.get('pareto_objective_names', OBJECTIVE_NAMES)
    if values.shape[-1] != len(names) or not np.isfinite(values).all():
        raise ValueError('Objective dimension mismatch or nonfinite values')
    columns = []
    for i, name in enumerate(names):
        raw = values[..., i]
        if name in OBJECTIVE_NAMES[:2]:
            score = normalize_pic50(raw)
        elif name == 'SA_score':
            if np.any((raw < 1) | (raw > 10)):
                raise ValueError('SA score outside documented 1..10 scale')
            score = (10.0 - raw) / 9.0
        elif name == 'predicted_rat_oral_acute_toxicity_score':
            # Lower score is preferred, as in the bundled Dscore configuration.
            # This is the upstream score scale, not a probability or clinical risk.
            center = conf.get('toxicity_preference_center', 3.0)
            score = normalize_pic50(center - raw + 6.0)
        elif name == 'calculated_logP':
            lower, upper = conf.get('logp_preferred_range', [1.0, 3.0])
            sigma = conf.get('logp_preference_sigma', 1.0)
            if lower >= upper or sigma <= 0:
                raise ValueError('Invalid logP preference interval')
            distance = np.maximum(lower - raw, 0) + np.maximum(raw - upper, 0)
            score = np.exp(-.5 * (distance / sigma)**2)
        else:
            raise ValueError(f'Unknown objective: {name}')
        columns.append(score)
    return np.stack(columns, axis=-1)
