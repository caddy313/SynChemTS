"""Require a chemical attachment to pass independently in both receptor frames."""
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path

from chemtsv2.structure_aware import DockingCache, GeometryGate, sha


class CalibratedDockingCache(DockingCache):
    """Explicit search effort for a new receptor protocol; keeps cache identity exact."""
    def __init__(self, conf):
        super().__init__(conf)
        setting = conf['structure_aware_setting']
        self.reference_cache = setting.get('read_only_reference_cache')
        effort = int(setting.get('qvina2_exhaustiveness', 8))
        if effort < 1:
            raise ValueError('Invalid exhaustiveness')
        if effort != 8:
            self.protocol['qvina2_exhaustiveness'] = effort
            identity = dict(**self.protocol,
                receptor_sha256=sha(Path(setting['receptor']).read_bytes()),
                binary_sha256=sha(Path(self.protocol['qvina2_bin_path']).read_bytes()),version=1)
            self.protocol_key = sha(json.dumps(identity, sort_keys=True).encode())

    def get(self, smiles):
        # Reuse verified successful poses only. Never write into the reference cache.
        if self.reference_cache:
            key = sha((self.protocol_key + smiles).encode())
            meta = Path(self.reference_cache) / key / 'docking.json'
            if meta.is_file():
                record = json.loads(meta.read_text())
                if record.get('status') == 'success':
                    pose = Path(record['pose']).resolve()
                    if (record.get('protocol_key') != self.protocol_key
                            or record.get('canonical_smiles') != smiles
                            or not math.isfinite(record['affinity'])
                            or not pose.is_relative_to(meta.parent.resolve())
                            or sha(pose.read_bytes()) != record['pose_sha256']):
                        raise ValueError('Read-only reference docking identity mismatch')
                    return record
        return super().get(smiles)


class DualDockingCache:
    def __init__(self, gates):
        self.gates = gates
        self.targets = tuple(gates)
        identity = {name: gate.docking.protocol_key for name, gate in gates.items()}
        self.protocol_key = sha(json.dumps(identity, sort_keys=True).encode())

    def get(self, smiles):
        results = {target: gate.docking.get(smiles) for target, gate in self.gates.items()}
        primary = dict(results[self.targets[0]])
        primary['dual_docking'] = results
        primary['status'] = 'success' if all(r['status'] == 'success' for r in results.values()) else 'failed'
        primary['dual_protocol_key'] = self.protocol_key
        primary['parent_key'] = sha(json.dumps(dict(parent=smiles,
            poses={name: record['pose_sha256'] for name, record in results.items()}),sort_keys=True).encode())[:24]
        return primary


class DualGeometryGate:
    def __init__(self, conf):
        from chemtsv2.structure_aware import PROVENANCE_COLUMNS
        # Set the schema before the first warmup record is committed.
        for name in ['dual_geometry_verified','dual_target_provenance','raw_growth_smiles']:
            if name not in PROVENANCE_COLUMNS:
                PROVENANCE_COLUMNS.append(name)
        settings = conf['dual_structure_aware_settings']
        if set(settings) != {'NAMPT', 'IRAK4'}:
            raise ValueError('Both NAMPT and IRAK4 receptor settings are required')
        self.gates = {target: GeometryGate(dict(conf, structure_aware_setting=settings[target]))
                      for target in ['NAMPT','IRAK4']}
        for target, gate in self.gates.items():
            if int(settings[target].get('qvina2_exhaustiveness', 8)) != 8:
                gate.docking = CalibratedDockingCache(dict(conf, structure_aware_setting=settings[target]))
        if any(g.check_complete_children for g in self.gates.values()):
            raise ValueError('This experiment licenses first-step nodes; complete-child geometry is disabled')
        self.docking = DualDockingCache(self.gates)
        self.check_complete_children = False
        self.contexts = {}
        self.node_counts = Counter()

    def license_prefix(self, prefix, parent, parent_id, trigger, atoms,
                       source_atom_order=None, all_hydrogen_directions=False, first_step_filter=None):
        if source_atom_order is None:
            raise ValueError('Exact mother atom mapping is required for dual-target licensing')
        pools = {}
        for target, gate in self.gates.items():
            options = gate.license_prefix(prefix, parent, parent_id, trigger, atoms,
                source_atom_order=source_atom_order, all_hydrogen_directions=True,
                first_step_filter=first_step_filter)
            pools[target] = options
        licensed = []
        if not all(pools.values()):
            self.node_counts['no_joint_licensed_direction'] += 1
            return licensed
        targets = list(self.gates)
        for left, right in product(pools[targets[0]], pools[targets[1]]):
            first = self.gates[targets[0]].contexts[left[1]]
            second = self.gates[targets[1]].contexts[right[1]]
            # Chemical identity and mother atom mapping must agree. Cartesian vectors
            # need not agree: each is defined in its own receptor coordinate frame.
            if not (left[0] == right[0] and left[2] == right[2]
                    and first['source_anchor_atom'] == second['source_anchor_atom']
                    and first['first_atom'] == second['first_atom']
                    and first['source_atom_order'] == second['source_atom_order']):
                continue
            references = {targets[0]: left[1], targets[1]: right[1]}
            members = {targets[0]: first, targets[1]: second}
            context = dict(first)
            context['dual_target_contexts'] = references
            context['dual_target_pose_sha256'] = {name: item['parent_pose_sha256'] for name, item in members.items()}
            context['dual_target_protocols'] = {name: self.gates[name].docking.protocol_key for name in targets}
            context['parent_key'] = sha(json.dumps(dict(parent=first['parent_smiles'],
                poses=context['dual_target_pose_sha256']), sort_keys=True).encode())[:24]
            context['direction_key'] = sha(json.dumps({name: item['direction_key'] for name, item in members.items()}, sort_keys=True).encode())[:24]
            context['context_id'] = sha(json.dumps(dict(references=references, trigger=trigger), sort_keys=True).encode())[:24]
            context['dual_node_geometry'] = {name: item['node_geometry'] for name, item in members.items()}
            self.contexts[context['context_id']] = context
            licensed.append((left[0], context['context_id'], left[2]))
        self.node_counts['joint_directions_licensed'] += len(licensed)
        return licensed

    def check(self, raw, context_id, gid):
        context = self.contexts.get(context_id)
        if context is None or set(context.get('dual_target_contexts', {})) != set(self.gates):
            raise ValueError('unlicensed_dual_source')
        result = None
        metrics = {}
        for target, gate in self.gates.items():
            reference = context['dual_target_contexts'][target]
            member = gate.contexts.get(reference)
            if member is None or member['parent_pose_sha256'] != context['dual_target_pose_sha256'][target]:
                raise ValueError('dual_parent_pose_changed')
            if gate.docking.protocol_key != context['dual_target_protocols'][target]:
                raise ValueError('dual_docking_protocol_changed')
            checked = gate.check(raw, reference, gid)
            metrics[target] = dict(context_id=reference, pose_sha256=member['parent_pose_sha256'],
                                   node_geometry=member['node_geometry'])
            if result is None:
                result = checked
        return dict(result, growth_context_id=context_id, parent_key=context['parent_key'],
            direction_key=context['direction_key'], dual_geometry_verified=True,
            dual_target_provenance=json.dumps(metrics, sort_keys=True),raw_growth_smiles=raw)
