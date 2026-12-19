import logging
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from chemtsv2.structure_aware import GeometryGate, StrictAcceptance, normalize, sha


class CheckpointReward:
    @staticmethod
    def get_batch_objective_functions():
        return [lambda mols, confs: [7.0] * len(mols)]


def fixture():
    core = Chem.AddHs(Chem.MolFromSmiles('CC'))
    assert AllChem.EmbedMolecule(core, randomSeed=17) == 0
    xyz = core.GetConformer().GetPositions()
    hydrogen = next(a.GetIdx() for a in core.GetAtomWithIdx(1).GetNeighbors() if a.GetAtomicNum() == 1)
    direction = xyz[hydrogen] - xyz[1]
    direction /= np.linalg.norm(direction)
    return dict(synonymous_smiles='CC', licensed_prefix='CCN', first_atom='N', anchor_atom=1,
        core_xyz=xyz[:2].tolist(), first_xyz=(xyz[1] + 1.47 * direction).tolist(), direction=direction.tolist())


class AdmissionTests(unittest.TestCase):
    def test_disconnected_radical_and_invalid_rejected(self):
        for raw in ['CC.C', '[CH3]', 'C(C)(C)(C)(C)C']:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                normalize(raw)

    def test_normalized_unique_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            admission = StrictAcceptance({'output_dir': folder})
            _, canonical, metrics = admission.prepare('OCC', None, 0, lambda s: True)
            admission.commit(canonical, 0, None, metrics)
            restored = pickle.loads(pickle.dumps(admission))
            with self.assertRaisesRegex(ValueError, 'duplicate_structure'):
                restored.prepare('CCO', None, 1, lambda s: True)
            with self.assertRaisesRegex(ValueError, 'unlicensed_source'):
                restored.prepare('CCN', None, 2, lambda s: True, requires_context=True)

    def test_graph_change_and_second_attachment_rejected(self):
        context = fixture()
        self.assertTrue(GeometryGate.graph_ok(Chem.MolFromSmiles('CCN'), context))
        self.assertFalse(GeometryGate.graph_ok(Chem.MolFromSmiles('C=CN'), context))
        self.assertFalse(GeometryGate.graph_ok(Chem.MolFromSmiles('CCO'), context))
        cycle = Chem.RWMol(Chem.MolFromSmiles('CCN'))
        cycle.AddBond(0, 2, Chem.BondType.SINGLE)
        self.assertFalse(GeometryGate.graph_ok(cycle.GetMol(), context))

    def test_real_noncarbon_geometry_and_collision(self):
        gate = object.__new__(GeometryGate)
        gate.setting = {'max_conformers': 2}
        gate.protein = np.array([[100., 100., 100.]])
        context = fixture()
        pose, metrics = gate.geometry(Chem.MolFromSmiles('CCN'), context, 'nitrogen-test')
        self.assertIsNotNone(pose)
        self.assertLess(metrics['parent_drift'], 1e-6)
        self.assertLessEqual(metrics['direction_deviation_deg'], 20)
        gate.protein = np.array([context['first_xyz']])
        pose, _ = gate.geometry(Chem.MolFromSmiles('CCN'), context, 'nitrogen-test')
        self.assertIsNone(pose)

    def test_context_cache_cannot_bypass_source_check(self):
        gate = object.__new__(GeometryGate)
        gate.contexts = {'a': fixture()}
        gate.cache = {('a', 'CCN'): {'geometry_passed': True}}
        with self.assertRaisesRegex(ValueError, 'unlicensed_source'):
            gate.check('CCN', 'different_context', 0)

    def test_node_only_mode_checks_lineage_without_child_geometry(self):
        with tempfile.TemporaryDirectory() as folder:
            pose = Path(folder) / 'parent.pdbqt'
            pose.write_text('Frozen parent pose test')
            context = dict(fixture(), parent_pose=str(pose), parent_pose_sha256=sha(pose.read_bytes()),
                parent_id=1, parent_smiles='CC', trigger_generation=10, parent_docking_affinity=-7.,
                node_geometry=dict(optimization_converged=True, parent_drift=0.,
                    direction_deviation_deg=0., protein_clearance=3., internal_clearance=3.))
            gate = object.__new__(GeometryGate)
            gate.check_complete_children = False
            gate.contexts = {'licensed': context}
            with patch.object(gate, 'geometry', side_effect=AssertionError('Child geometry must not run')):
                result = gate.check('CCN(C)CCC', 'licensed', 2)
                self.assertTrue(result['node_geometry_passed'])
                self.assertFalse(result['geometry_passed'])
                self.assertFalse(result['complete_child_geometry_checked'])
                with self.assertRaisesRegex(ValueError, 'unlicensed_source'):
                    gate.check('CCO', 'licensed', 3)
                context['node_geometry']['protein_clearance'] = 1.
                with self.assertRaisesRegex(ValueError, 'node_geometry_not_verified'):
                    gate.check('CCN', 'licensed', 4)

    def test_first_step_cache_reuses_failure_but_separates_pose_and_direction(self):
        from collections import Counter
        gate = object.__new__(GeometryGate)
        gate.first_step_cache = {}
        gate.node_counts = Counter()
        ctx = dict(fixture(), parent_pose_sha256='pose1', parent_smiles='CC', context_id='a')
        with patch.object(gate, 'geometry', return_value=(None, {})) as geometry:
            self.assertEqual(gate.first_step_geometry(Chem.MolFromSmiles('CCN'), ctx, 1), {})
            self.assertEqual(gate.first_step_geometry(Chem.MolFromSmiles('CCN'), dict(ctx, context_id='b'), 1), {})
            self.assertEqual(geometry.call_count, 1)
            gate.first_step_geometry(Chem.MolFromSmiles('CCN'), dict(ctx, parent_pose_sha256='pose2'), 1)
            self.assertEqual(geometry.call_count, 2)
            changed = dict(ctx, direction=[1., 0., 0.])
            gate.first_step_geometry(Chem.MolFromSmiles('CCN'), changed, 1)
            self.assertEqual(geometry.call_count, 3)

    def test_batch_unique_finite_predictions_and_alignment(self):
        from chemtsv2.utils import evaluate_node
        class Reward:
            @staticmethod
            def get_batch_objective_functions():
                return [lambda mols, confs: [float('nan') if m.GetNumAtoms() == 4 else 7.0 for m in mols]]
        with tempfile.TemporaryDirectory() as folder:
            admission = StrictAcceptance({'output_dir': folder})
            conf = dict(filter_list=[], batch_reward_calculation=True)
            result = evaluate_node(['OCC', 'CCO', 'CCCC', 'CCN'], {}, Reward, conf,
                logging.getLogger('test'), [0, 1, 2, 3], acceptance=admission)
            self.assertEqual(result[0], [0, 3])
            self.assertEqual(result[3], [0, 3])
            self.assertEqual(len(admission.seen), 2)
            self.assertEqual(admission.counts['duplicate_structure'], 1)
            self.assertEqual(admission.counts['nonfinite_prediction'], 1)
            evaluate_node(['CCF', 'invalid'], {}, Reward, conf, logging.getLogger('test'),
                [4, 5], acceptance=admission)
            self.assertEqual(admission.consecutive_rejected, 1)

    def test_tree_context_inheritance_and_fail_closed_selection(self):
        from chemtsv2.mcts import Node, State
        state = State()
        state.growth_context_id = 'licensed'
        self.assertEqual(state.clone().growth_context_id, 'licensed')
        node = Node(state=State(), conf={'syn_only_mode': True, 'structure_aware_synonymous': True})
        with self.assertRaisesRegex(RuntimeError, 'fallback forbidden'):
            node.select_node(None, logging.getLogger('test'))

    def test_mcts_checkpoint_restores_unique_prefix_and_discards_uncommitted_tail(self):
        import pandas as pd
        from chemtsv2.mcts import MCTS, State
        with tempfile.TemporaryDirectory() as folder:
            conf = dict(output_dir=folder, unique_valid_only=True, batch_reward_calculation=True,
                c_val=1.0, threshold_type='generation_num', generation_num=20,
                checkpoint_file='checkpoint.pkl', restart=False)
            def build(configuration):
                return MCTS(State(), configuration, [], None, [], None, CheckpointReward,
                            None, logging.getLogger('checkpoint'))
            mcts = build(conf)
            _, canonical, metrics = mcts.acceptance.prepare('CCO', None, 0, lambda s: True)
            mcts.acceptance.commit(canonical, 0, None, metrics)
            mcts.total_valid_num = 1
            mcts.gid = 1
            path = Path(folder) / 'result_C1.0.csv'
            pd.DataFrame([dict(smiles='CCO', generated_id=0)]).to_csv(path, index=False)
            mcts.save_checkpoint()
            pd.DataFrame([dict(smiles='CCO', generated_id=0), dict(smiles='CCN', generated_id=1)]).to_csv(path, index=False)
            restored = build(dict(conf, restart=True))
            restored.load_checkpoint()
            self.assertEqual(restored.total_valid_num, 1)
            self.assertEqual(restored.acceptance.seen, {'CCO'})
            self.assertEqual(len(pd.read_csv(path)), 1)


if __name__ == '__main__':
    unittest.main()
