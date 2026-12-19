"""Logic-only regression tests. No trained-generator or docking run."""
import logging
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
from rdkit import Chem

from chemtsv2.mcts import MCTS, Node, State
from chemtsv2.chemistry_synonyms import systematic_attachment_prefixes
from policy.ucb1 import Ucb1


class DirectionExplorationTests(unittest.TestCase):
    def tree(self, folder):
        instance = object.__new__(MCTS)
        instance.conf = dict(output_dir=folder, c_val=1., parent_direction_selection=True,
            syn_only_mode=True, structure_aware_synonymous=True,
            active_synonymous_generation=5000, random_generator=np.random.default_rng(20260826))
        state = State(position=['&'])
        state.visits, state.total_reward = 10000, 5000.
        instance.rootnode = Node(state=state, conf=instance.conf)
        instance.acceptance = SimpleNamespace(gate=SimpleNamespace(contexts={}))
        return instance

    def add(self, instance, mother, direction, epoch=5000, prefix=None):
        context_id = f'{mother}:{direction}:{epoch}'
        instance.acceptance.gate.contexts[context_id] = dict(direction_key=f'{mother}:{direction}',
            parent_key=mother, parent_smiles=mother, trigger_generation=epoch)
        return instance.insert_smiles_to_tree(prefix or f'{mother}_{direction}', .9, context_id)

    def test_inserted_nodes_do_not_inherit_or_update_root_statistics(self):
        with tempfile.TemporaryDirectory() as folder:
            mcts = self.tree(folder)
            node = self.add(mcts, 'mother', 'direction')
            self.assertEqual(node.state.visits, 0)
            self.assertEqual(node.state.total_reward, 0)
            self.assertEqual(node.state.mother_reward_prior, .9)
            self.assertEqual(mcts.rootnode.state.visits, 10000)
            self.assertEqual(mcts.rootnode.state.total_reward, 5000.)
            self.assertEqual(Ucb1.evaluate(node.state, mcts.conf), float('inf'))

    def test_every_one_of_twenty_mothers_gets_first_sampling(self):
        with tempfile.TemporaryDirectory() as folder:
            mcts = self.tree(folder)
            for i in range(20):
                # Different numbers of directions must not determine first
                # mother coverage: one parent has 1 node, another has 20.
                for j in range(i + 1):
                    self.add(mcts, f'mother{i}', str(j))
            chosen = []
            for _ in range(20):
                node = mcts.rootnode.select_node(Ucb1, logging.getLogger('test'))
                chosen.append(node.state.syn_parent_key)
                mcts.record_direction_rollout(node.state.growth_context_id, 1)
                node.update(.2)
            self.assertEqual(len(set(chosen)), 20)

    def test_late_mothers_get_first_sampling_despite_strong_old_arms(self):
        with tempfile.TemporaryDirectory() as folder:
            mcts = self.tree(folder)
            old = self.add(mcts, 'old', 'old')
            old.state.visits, old.state.total_reward = 10000, 9000.
            mcts.conf['active_synonymous_generation'] = 9000
            for i in range(10):
                self.add(mcts, f'new{i}', 'direction', epoch=9000)
            chosen = []
            for _ in range(10):
                node = mcts.rootnode.select_node(Ucb1, logging.getLogger('test'))
                chosen.append(node.state.syn_parent_key)
                mcts.record_direction_rollout(node.state.growth_context_id, 1)
                node.update(-1.)  # Even unsuccessful attempts cannot starve others.
            self.assertEqual(set(chosen), {f'new{i}' for i in range(10)})

    def test_physical_directions_survive_smiles_dedup_and_reentry_preserves_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            mcts = self.tree(folder)
            one = self.add(mcts, 'mother', 'axis1', prefix='CCN')
            two = self.add(mcts, 'mother', 'axis2', prefix='CCN')
            self.assertIsNot(one, two)
            one.update(.5)
            again = self.add(mcts, 'mother', 'axis1', epoch=6000, prefix='NCC')
            self.assertIs(again, one)
            self.assertEqual(one.state.visits, 1)
            self.assertEqual(one.state.total_reward, .5)
            self.assertIn(6000, one.state.syn_available_epochs)

    def test_terminal_direction_can_be_resampled_without_wrong_sibling_backpropagation(self):
        root = Node(state=State(position=['&']), conf={})
        terminal = root.add_node('\n', State())
        self.assertTrue(root.has_only_terminal_children())
        carbon = root.expansion_child('C', State())
        self.assertIsNot(carbon, terminal)
        self.assertIs(root.expansion_child('C', State()), carbon)
        self.assertFalse(root.has_only_terminal_children())
        self.assertEqual(len(root.state.child_nodes), 2)

    def test_systematic_prefixes_cover_all_eligible_sites_with_exact_atom_mapping(self):
        for smiles in ['CC(C)C', 'c1ccccc1', 'CC1CCCCC1', 'N[C@@H](C)O', 'CC(=O)Nc1ccccc1']:
            with self.subTest(smiles=smiles):
                mol = Chem.MolFromSmiles(smiles)
                sites, excluded = systematic_attachment_prefixes(smiles)
                from chemtsv2.structure_aware import normalize
                original, canonical = normalize(smiles)
                expected = {a.GetIdx() for a in original.GetAtoms() if a.GetAtomicNum() == 6
                    and a.GetTotalNumHs() and a.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED}
                self.assertEqual({s['anchor_atom'] for s in sites}, expected)
                for site in sites:
                    parsed = Chem.MolFromSmiles(site['prefix'])
                    self.assertEqual(Chem.MolToSmiles(parsed), canonical)
                    order = site['source_atom_order']
                    self.assertEqual(order[0], site['anchor_atom'])
                    self.assertEqual(sorted(order), list(range(original.GetNumAtoms())))
                    for bond in parsed.GetBonds():
                        source = original.GetBondBetweenAtoms(order[bond.GetBeginAtomIdx()], order[bond.GetEndAtomIdx()])
                        self.assertIsNotNone(source)
                        self.assertEqual(source.GetBondType(), bond.GetBondType())
                    first = Chem.MolFromSmiles(site['prefix'] + 'N')
                    self.assertIsNotNone(first)
                    self.assertEqual(first.GetAtomWithIdx(original.GetNumAtoms()).GetNeighbors()[0].GetIdx(), 0)


if __name__ == '__main__':
    unittest.main()
