"""Opt-in vector MCTS. Imported/installed only by the dedicated Pareto CLI.

Scalar total_reward is retained for legacy CSV diagnostics, never arm selection.
Inspired by PMMG vector rewards/UCB and random non-dominated-node selection;
fixed logistic normalization and hierarchical mother scheduling are adaptations.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from chemtsv2.mcts import MCTS, Node
from chemtsv2.pareto import ParetoFeedback, front_indices, hypervolume_2d, hypervolume_estimate, ranks_and_crowding
from chemtsv2.pareto_objectives import OBJECTIVE_NAMES, normalize_objectives


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


class ParetoNode(Node):
    @property
    def dimensions(self):
        return self.conf.get('pareto_dimensions', 2)

    def add_node(self, token, state):
        # Parent clone history is not evidence collected by a new arm.
        state.visits = 0
        state.total_reward = 0.0
        state.pareto_reward_sum = np.zeros(self.dimensions)
        state.parent_node = self
        node = ParetoNode(position=token, state=state, conf=self.conf)
        self.state.child_nodes.append(node)
        return node

    def update(self, reward):
        vector = reward.objectives if isinstance(reward, ParetoFeedback) else np.full(self.dimensions, float(reward))
        if vector.shape != (self.dimensions,) or not np.isfinite(vector).all():
            raise ValueError('Expected finite reward with configured objective dimensions')
        self.state.pareto_reward_sum = getattr(self.state, 'pareto_reward_sum', np.zeros(self.dimensions)) + vector
        self.state.visits += 1
        self.state.total_reward += float(reward)  # diagnostic only

    def ucb(self, total=None):
        if self.state.visits == 0:
            return np.full(self.dimensions, np.inf)
        if total is None:
            total = self.state.parent_node.state.visits
        bonus = self.conf['c_val'] * math.sqrt(2 * math.log(max(1, total)) / self.state.visits)
        return self.state.pareto_reward_sum / self.state.visits + bonus

    def choose(self, nodes):
        values = np.asarray([n.ucb() for n in nodes])
        pool = front_indices(values)
        return nodes[int(self.conf['random_generator'].choice(pool))]

    def select_node(self, policy_evaluator, logger):
        candidates = self.state.child_nodes
        if self.state.parent_node is None and self.conf.get('syn_only_mode'):
            candidates = [n for n in candidates if n.state.source_model == 'syn']
            if not candidates:
                raise RuntimeError('No licensed synonymous nodes; fallback forbidden')
            if self.conf.get('parent_direction_selection'):
                return self.select_parent_direction(candidates, logger)
        return self.choose(candidates)

    def select_parent_direction(self, candidates, logger):
        from chemtsv2.structure_aware import append_csv
        groups = {}
        for child in candidates:
            groups.setdefault(child.state.syn_parent_key, []).append(child)
        epoch = int(self.conf['active_synonymous_generation'])
        rollout_counts = self.conf.setdefault('syn_epoch_rollout_counts', {})
        fresh = [key for key, nodes in groups.items()
                 if any(epoch in n.state.syn_available_epochs for n in nodes)
                 and rollout_counts.get(f'{epoch}:{key}', 0) == 0]
        rng = self.conf['random_generator']
        if fresh:
            key = fresh[int(rng.choice(len(fresh)))]
            options = [n for n in groups[key] if epoch in n.state.syn_available_epochs]
            reason = 'first_mother_sampling_this_event'
        else:
            keys = list(groups)
            total = sum(n.state.visits for nodes in groups.values() for n in nodes)
            vectors = []
            for key in keys:
                visits = sum(n.state.visits for n in groups[key])
                reward = sum((getattr(n.state, 'pareto_reward_sum', np.zeros(self.dimensions)) for n in groups[key]), np.zeros(self.dimensions))
                vectors.append(np.full(self.dimensions, np.inf) if not visits else reward / visits
                    + self.conf['c_val'] * math.sqrt(2 * math.log(max(1, total)) / visits))
            pool = front_indices(vectors)
            key = keys[int(rng.choice(pool))]
            options = groups[key]
            reason = 'parent_pareto_ucb'
        selected = self.choose(options)
        counts = self.conf.setdefault('syn_epoch_selection_counts', {})
        counts[f'{epoch}:{key}'] = counts.get(f'{epoch}:{key}', 0) + 1
        append_csv(Path(self.conf['output_dir']) / 'direction_selections.csv', [dict(
            active_trigger_generation=epoch, parent_key=key, growth_context_id=selected.state.growth_context_id,
            visits_before_selection=selected.state.visits, reason=reason)])
        return selected


class ParetoMCTS(MCTS):
    def __init__(self, *args, **kwargs):
        conf = kwargs['conf']
        if not conf.get('pareto_search'):
            raise ValueError('Pareto search must be explicitly enabled')
        dual_geometry = bool(conf.get('structure_aware_synonymous'))
        if dual_geometry and not conf.get('dual_structure_aware_settings'):
            raise ValueError('Dual-receptor geometry settings are required; single-target substitution forbidden')
        conf['_pareto_vector_tree'] = True
        conf['pareto_objective_names'] = conf.get('pareto_objective_names', OBJECTIVE_NAMES)
        conf['pareto_dimensions'] = len(conf['pareto_objective_names'])
        # StrictAcceptance is constructed without a single-receptor gate, then receives
        # the joint gate before any search/evaluation can occur. This is process-local.
        if dual_geometry:
            conf['structure_aware_synonymous'] = False
        try:
            super().__init__(*args, **kwargs)
        finally:
            conf['structure_aware_synonymous'] = dual_geometry
        if dual_geometry:
            from chemtsv2.dual_geometry import DualGeometryGate
            if self.acceptance is None:
                raise ValueError('Dual geometry requires strict unique-valid acceptance')
            self.acceptance.gate = DualGeometryGate(conf)
        self.rootnode = ParetoNode(state=self.rootnode.state, conf=conf)

    def load_checkpoint(self):
        super().load_checkpoint()
        if not isinstance(self.rootnode, ParetoNode):
            raise ValueError('Scalar checkpoints cannot be resumed by vector MCTS')
        self.conf['_pareto_vector_tree'] = True

    def flush(self):
        # The original flush writes separate raw objective columns and checkpoints.
        # Its scalar reward column is explicitly a diagnostic mean, not selection.
        super().flush()
        if not os.path.exists(self.output_path):
            return
        frame = pd.read_csv(self.output_path)
        columns = self.conf['pareto_objective_names']
        raw = frame[columns].to_numpy()
        values = normalize_objectives(raw, self.conf)
        indices = front_indices(values)
        archive = frame.iloc[indices].copy()
        for dimension, name in enumerate(columns):
            archive[f'normalized_{name}'] = values[indices, dimension]
        archive.to_csv(Path(self.conf['output_dir']) / 'pareto_front.csv', index=False)
        write_json(Path(self.conf['output_dir']) / 'pareto_metrics.json', dict(
            generated_unique=len(frame), pareto_front_size=len(archive),
            hypervolume=hypervolume_2d(values) if len(columns) == 2 else hypervolume_estimate(values[indices]),
            hypervolume_method='exact_2d' if len(columns) == 2 else 'Sobol_unit_cube_estimate_8192_samples_seed20260826',
            reference=[0.0] * len(columns), objectives=columns,
            normalization='Fixed per-objective preference transforms; see frozen configuration',
            predicted_dual_hits=int(np.all(raw[:, :2] >= 6.0, axis=1).sum()),
            predicted_dual_hit_rate=float(np.all(raw[:, :2] >= 6.0, axis=1).mean()),
            reward_csv_column='diagnostic mean only; not used in tree selection'))

    def structure_aware_trigger(self):
        # Rank mother candidates by Pareto layer/crowding, not scalar activity.
        # The standard insertion helper sees only directions licensed by the joint gate.
        actual = self.output_path
        frame = pd.read_csv(actual)
        values = normalize_objectives(frame[self.conf['pareto_objective_names']].to_numpy(), self.conf)
        ranks, distance = ranks_and_crowding(values)
        frame['pareto_rank'], frame['crowding_distance'] = ranks, distance
        if self.conf.get('property_preference_mothers_v1'):
            from chemtsv2.property_preference import rank_mothers
            frame = rank_mothers(frame)
        else:
            frame = frame.sort_values(['pareto_rank', 'crowding_distance', 'canonical_smiles'],
                                      ascending=[True, False, True], kind='stable')
        frame['reward'] = -np.arange(len(frame), dtype=float)  # ordering adapter only
        ranking = Path(self.conf['output_dir']) / f'mother_pareto_ranking_{self.next_synonymous_trigger}.csv'
        frame.to_csv(ranking, index=False)
        try:
            self.output_path = str(ranking)
            return super().structure_aware_trigger()
        finally:
            self.output_path = actual
