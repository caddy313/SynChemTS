from collections import Counter
import unittest
from unittest.mock import patch

from chemtsv2.dual_geometry import DualGeometryGate


class FakeDock:
    def __init__(self, key):
        self.protocol_key = key
    def get(self, smiles):
        return dict(status='success',affinity=-8,pose='pose',pose_sha256=self.protocol_key)


class FakeGate:
    def __init__(self, conf):
        self.target = conf['structure_aware_setting']['target']
        self.docking = FakeDock(self.target)
        self.check_complete_children = False
        self.contexts = {}
        self.anchor = 0
        self.pass_node = True
        self.checks = 0
    def license_prefix(self, prefix, parent, parent_id, trigger, atoms, **kwargs):
        if not self.pass_node:
            return []
        key = self.target + str(trigger)
        self.contexts[key] = dict(source_anchor_atom=self.anchor,first_atom='N',source_atom_order=[0,1],
            parent_pose_sha256=self.target,parent_smiles='CC',direction_key=self.target+'direction',
            node_geometry={'frame':self.target},licensed_prefix=prefix+'N',context_id=key)
        return [(prefix+'N',key,'CCN')]
    def check(self, raw, key, gid):
        self.checks += 1
        if raw != 'CCN':
            raise ValueError('parent_or_attachment_changed')
        return dict(growth_context_id=key,parent_key='p',direction_key='d',node_geometry_passed=True,
                    complete_child_geometry_checked=False,geometry_passed=False)


class DualGeometryTests(unittest.TestCase):
    def fixture(self):
        conf = dict(dual_structure_aware_settings={t: {'target':t} for t in ['NAMPT','IRAK4']})
        with patch('chemtsv2.dual_geometry.GeometryGate',FakeGate):
            return DualGeometryGate(conf)

    def test_independent_frames_both_checked(self):
        gate = self.fixture()
        options = gate.license_prefix('CC','CC',1,5000,['N'],source_atom_order=[0,1])
        self.assertEqual(len(options),1)
        self.assertEqual(gate.docking.get('CC')['parent_key'],gate.contexts[options[0][1]]['parent_key'])
        record = gate.check('CCN',options[0][1],20)
        self.assertTrue(record['dual_geometry_verified'])
        self.assertEqual([g.checks for g in gate.gates.values()],[1,1])

    def test_one_failed_target_forbids_insertion(self):
        gate = self.fixture()
        gate.gates['IRAK4'].pass_node = False
        self.assertEqual(gate.license_prefix('CC','CC',1,5000,['N'],source_atom_order=[0,1]),[])

    def test_wrong_physical_site_not_merged(self):
        gate = self.fixture()
        gate.gates['IRAK4'].anchor = 1
        self.assertEqual(gate.license_prefix('CC','CC',1,5000,['N'],source_atom_order=[0,1]),[])

    def test_secondary_pose_and_protocol_cannot_be_bypassed(self):
        for field in ['pose','protocol']:
            gate = self.fixture()
            key = gate.license_prefix('CC','CC',1,5000,['N'],source_atom_order=[0,1])[0][1]
            secondary = gate.gates['IRAK4']
            if field == 'pose':
                secondary.contexts['IRAK45000']['parent_pose_sha256'] = 'changed'
            else:
                secondary.docking.protocol_key = 'changed'
            with self.assertRaisesRegex(ValueError,'changed'):
                gate.check('CCN',key,20)

    def test_missing_mapping_forbidden(self):
        with self.assertRaisesRegex(ValueError,'mapping'):
            self.fixture().license_prefix('CC','CC',1,5000,['N'])


if __name__ == '__main__':
    unittest.main()
