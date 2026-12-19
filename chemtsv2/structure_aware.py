"""Auditable, fail-closed admission for structure-aware synonymous growth.

Geometry uses its own content-derived seeds, never the generator RNG. Objects
contain no open handles and are deliberately checkpoint/pickle compatible.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Geometry import Point3D

PROVENANCE_COLUMNS = ['canonical_smiles', 'geometry_passed', 'growth_context_id', 'parent_id',
    'parent_smiles', 'trigger_generation', 'first_atom', 'anchor_atom', 'parent_pose_sha256',
    'parent_docking_affinity', 'parent_drift', 'direction_deviation_deg', 'protein_clearance',
    'internal_clearance', 'optimization_converged', 'geometry_conformer', 'geometry_pose',
    'node_geometry_passed', 'complete_child_geometry_checked', 'active_synonymous_generation',
    'parent_key', 'direction_key', 'source_anchor_atom']


def sha(value):
    return hashlib.sha256(value).hexdigest()


def stable_seed(value):
    return int(sha(value.encode())[:8], 16) % 1000000000


def append_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def normalize(raw):
    mol = Chem.MolFromSmiles(raw)
    if mol is None or Chem.SanitizeMol(mol, catchErrors=True) != Chem.SanitizeFlags.SANITIZE_NONE:
        raise ValueError('chemical_invalid')
    if len(Chem.GetMolFrags(mol)) != 1 or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        raise ValueError('disconnected_or_radical')
    clean = rdMolStandardize.Uncharger().uncharge(rdMolStandardize.Cleanup(mol))
    Chem.SanitizeMol(clean)
    if len(Chem.GetMolFrags(clean)) != 1 or any(a.GetNumRadicalElectrons() for a in clean.GetAtoms()):
        raise ValueError('normalization_invalid')
    return clean, Chem.MolToSmiles(clean, isomericSmiles=True)


class DockingCache:
    """Protocol-keyed docking, shared only when molecule/site/binary agree."""
    def __init__(self, conf):
        setting = conf['structure_aware_setting']
        self.folder = Path(setting['docking_cache_dir'])
        self.folder.mkdir(parents=True, exist_ok=True)
        receptor = Path(setting['receptor'])
        site = json.loads(Path(setting['site']).read_text())
        if sha(receptor.read_bytes()) != site['receptor_sha256']:
            raise ValueError('Frozen receptor checksum mismatch')
        import os
        executable = os.environ.get('QVINA2_BIN', setting['qvina2_bin'])
        self.protocol = dict(qvina2_bin_path=executable, qvina2_receptor=str(receptor.resolve()),
            qvina2_center=site['center'], qvina2_box_size=site['size'], qvina2_cpus=1,
            qvina2_exhaustiveness=8, qvina2_num_modes=9, qvina2_energy_range=3,
            qvina2_seed=20260826, ligand_embed_seed=61453, qvina2_timeout_seconds=1800)
        identity = dict(**self.protocol, receptor_sha256=site['receptor_sha256'],
                        binary_sha256=sha(Path(executable).read_bytes()), version=1)
        self.protocol_key = sha(json.dumps(identity, sort_keys=True).encode())

    def get(self, smiles):
        from reward.QVina2_binary_reward_addper import _prepare_qvina2_job, _run_qvina2_job
        key = sha((self.protocol_key + smiles).encode())
        folder = self.folder / key
        folder.mkdir(exist_ok=True)
        meta = folder / 'docking.json'
        if meta.exists():
            record = json.loads(meta.read_text())
            pose = Path(record['pose'])
            if record['status'] != 'success' or (pose.exists() and sha(pose.read_bytes()) == record['pose_sha256']):
                return record
            raise ValueError('Docking cache pose checksum mismatch')
        gid = stable_seed(key)
        job = None
        error = ''
        try:
            job = _prepare_qvina2_job(Chem.MolFromSmiles(smiles),
                dict(self.protocol, gid=gid, output_dir=str(folder)))
            affinity = _run_qvina2_job(job)
        except Exception as exc:
            affinity, error = None, str(exc)
        finally:
            if job is not None:
                job['temp_dir'].cleanup()
        pose = folder / '3D_pose' / f'mol_{gid}_qvina2_out.pdbqt'
        record = dict(canonical_smiles=smiles, protocol_key=self.protocol_key,
                      status='success' if affinity is not None else 'failed', affinity=affinity,
                      pose=str(pose.resolve()), pose_sha256=sha(pose.read_bytes()) if affinity is not None else '',
                      error=error)
        tmp = meta.with_suffix('.tmp')
        tmp.write_text(json.dumps(record, indent=2))
        tmp.replace(meta)
        return record


class GeometryGate:
    def __init__(self, conf):
        self.setting = conf['structure_aware_setting']
        self.check_complete_children = bool(self.setting.get('check_complete_children', True))
        self.output = Path(conf['output_dir'])
        self.contexts = {}
        self.cache = {}
        self.first_step_cache = {}
        self.node_counts = Counter()
        self.docking = DockingCache(conf)
        lines = Path(self.setting['receptor']).read_text().splitlines()
        self.protein = np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])]
            for l in lines if l.startswith(('ATOM', 'HETATM')) and l.split()[-1] not in ('H', 'HD', 'HS')])
        if len(self.protein) < 100:
            raise ValueError('Invalid receptor coordinates')

    @staticmethod
    def core(context):
        core = Chem.MolFromSmiles(context['synonymous_smiles'])
        conf = Chem.Conformer(core.GetNumAtoms())
        for i, xyz in enumerate(context['core_xyz']):
            conf.SetAtomPosition(i, xyz)
        core.AddConformer(conf, assignId=True)
        return core

    @staticmethod
    def graph_ok(mol, context):
        core = GeometryGate.core(context)
        n = core.GetNumAtoms()
        if mol.GetNumAtoms() <= n:
            return False
        for i in range(n):
            a, b = core.GetAtomWithIdx(i), mol.GetAtomWithIdx(i)
            if (a.GetAtomicNum(), a.GetFormalCharge(), a.GetIsAromatic(), a.GetIsotope(), a.GetChiralTag()) != (
                    b.GetAtomicNum(), b.GetFormalCharge(), b.GetIsAromatic(), b.GetIsotope(), b.GetChiralTag()):
                return False
        old = {(min(b.GetBeginAtomIdx(), b.GetEndAtomIdx()), max(b.GetBeginAtomIdx(), b.GetEndAtomIdx())):
               (b.GetBondType(), b.GetStereo()) for b in core.GetBonds()}
        present = {}
        crossings = []
        for bond in mol.GetBonds():
            i, j = sorted([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
            if j < n:
                present[(i, j)] = (bond.GetBondType(), bond.GetStereo())
            elif i < n:
                crossings.append((i, j, bond.GetBondType()))
        return (old == present and crossings == [(context['anchor_atom'], n, Chem.BondType.SINGLE)]
                and mol.GetAtomWithIdx(n).GetSymbol() == context['first_atom'])

    def geometry(self, mol, context, seed_key):
        core = self.core(context)
        n = core.GetNumAtoms()
        core_xyz = np.array(context['core_xyz'])
        first_xyz = np.array(context['first_xyz'])
        expected = np.array(context['direction'])
        count = int(self.setting.get('max_conformers', 10))
        if mol.GetNumAtoms() == n + 1:
            count = 1  # A one-atom graft has one prescribed initial placement.
        for attempt in range(count):
            try:
                if mol.GetNumAtoms() == n + 1:
                    candidate = Chem.Mol(mol)
                    prescribed = Chem.Conformer(n + 1)
                    for i, xyz in enumerate(core_xyz):
                        prescribed.SetAtomPosition(i, xyz)
                    prescribed.SetAtomPosition(n, first_xyz)
                    candidate.AddConformer(prescribed, assignId=True)
                    candidate = Chem.AddHs(candidate, addCoords=True)
                else:
                    candidate = Chem.AddHs(mol)
                    params = AllChem.ETKDGv3()
                    params.randomSeed = stable_seed(seed_key + ':' + str(attempt))
                    params.useRandomCoords = True
                    coords = {i: Point3D(*map(float, xyz)) for i, xyz in enumerate(core_xyz)}
                    coords[n] = Point3D(*map(float, first_xyz))
                    params.SetCoordMap(coords)
                    if AllChem.EmbedMolecule(candidate, params) != 0:
                        continue
                    rdMolAlign.AlignMol(candidate, core, atomMap=[(i, i) for i in range(n)])
                conformer = candidate.GetConformer()
                for i, xyz in enumerate(core_xyz):
                    conformer.SetAtomPosition(i, xyz)
                conformer.SetAtomPosition(n, first_xyz)
                props = AllChem.MMFFGetMoleculeProperties(candidate, mmffVariant='MMFF94s')
                ff = (AllChem.MMFFGetMoleculeForceField(candidate, props) if props is not None
                      else AllChem.UFFGetMoleculeForceField(candidate))
                if ff is None:
                    continue
                for i in range(n):
                    ff.AddFixedPoint(i)
                if props is not None:
                    ff.MMFFAddPositionConstraint(n, .25, 100.)
                else:
                    ff.UFFAddPositionConstraint(n, .25, 100.)
                ff.Initialize()
                if ff.Minimize(maxIts=300) != 0:
                    continue
                xyz = conformer.GetPositions()
                drift = float(np.linalg.norm(xyz[:n] - core_xyz, axis=1).max())
                direction = xyz[n] - xyz[context['anchor_atom']]
                norm = np.linalg.norm(direction)
                if norm < 1e-8:
                    continue
                angle = float(np.degrees(np.arccos(np.clip(np.dot(direction / norm, expected), -1, 1))))
                heavy = mol.GetNumAtoms()
                clearance = float(np.linalg.norm(xyz[n:heavy, None, :] - self.protein[None, :, :], axis=2).min())
                distances = Chem.GetDistanceMatrix(candidate)
                # Check all nonlocal pairs involving a new heavy atom, including
                # contacts within the newly generated fragment.
                internal = [float(np.linalg.norm(xyz[i] - xyz[j]))
                    for i in range(n, heavy) for j in range(i) if distances[i, j] > 3]
                internal_min = min(internal) if internal else 999.0
                metrics = dict(parent_drift=drift, direction_deviation_deg=angle,
                    protein_clearance=clearance, internal_clearance=internal_min,
                    optimization_converged=True, geometry_conformer=attempt)
                if drift < 1e-6 and angle <= 20 and clearance >= 2.6 and internal_min >= 2.0:
                    return candidate, metrics
            except (ValueError, RuntimeError):
                continue
        return None, {}

    def first_step_geometry(self, mol, context, source_anchor):
        # A different SMILES enumeration is not a new physical direction.
        # First steps use the deterministic one-atom graft, so both positive
        # and negative results can be reused for the exact same placement.
        key = (context['parent_pose_sha256'], context['parent_smiles'], source_anchor,
               context['first_atom'], Chem.MolToSmiles(mol),
               tuple(round(float(x), 6) for x in context['direction']))
        if key not in self.first_step_cache:
            self.node_counts['unique_geometry_evaluations'] += 1
            _, metrics = self.geometry(mol, context, context['context_id'])
            self.first_step_cache[key] = metrics
        else:
            self.node_counts['geometry_cache_hits'] += 1
        return self.first_step_cache[key]

    def license_prefix(self, prefix, parent, parent_id, trigger, atoms,
                       source_atom_order=None, all_hydrogen_directions=False, first_step_filter=None):
        from meeko import PDBQTMolecule, RDKitMolCreate
        parent_mol, parent_canonical = normalize(parent)
        parsed = Chem.MolFromSmiles(prefix)
        if parsed is None or Chem.MolToSmiles(parsed) != Chem.MolToSmiles(parent_mol):
            return []
        docked = self.docking.get(parent_canonical)
        if docked['status'] != 'success':
            return []
        recovered = Chem.RemoveHs(RDKitMolCreate.from_pdbqt_mol(PDBQTMolecule.from_file(
            docked['pose'], poses_to_read=1, skip_typing=True))[0])
        if Chem.MolToSmiles(recovered) != parent_canonical:
            return []
        if source_atom_order is not None:
            canonical_match = recovered.GetSubstructMatch(parent_mol, useChirality=True)
            if len(canonical_match) != parent_mol.GetNumAtoms():
                return []
            match = tuple(canonical_match[i] for i in source_atom_order)
        else:
            match = recovered.GetSubstructMatch(parsed, useChirality=True)
        if len(match) != parsed.GetNumAtoms():
            return []
        conf = Chem.Conformer(parsed.GetNumAtoms())
        for i, j in enumerate(match):
            conf.SetAtomPosition(i, recovered.GetConformer().GetAtomPosition(j))
        parsed.AddConformer(conf, assignId=True)
        hmol = Chem.AddHs(parsed, addCoords=True)
        xyz = hmol.GetConformer().GetPositions()
        n = parsed.GetNumAtoms()
        licensed = []
        for element in atoms:
            self.node_counts['first_step_attempts'] += 1
            full_prefix = prefix + element
            first = Chem.MolFromSmiles(full_prefix)
            if first is None or first.GetNumAtoms() != n + 1:
                self.node_counts['chemical_invalid'] += 1
                continue
            if first_step_filter is not None and not first_step_filter(Chem.MolToSmiles(first)):
                self.node_counts['first_step_chemical_filter_failed'] += 1
                continue
            neighbors = list(first.GetAtomWithIdx(n).GetNeighbors())
            if len(neighbors) != 1:
                continue
            anchor = neighbors[0].GetIdx()
            if parsed.GetAtomWithIdx(anchor).GetAtomicNum() != 6:
                self.node_counts['not_carbon_H_site'] += 1
                continue
            for neighbor in hmol.GetAtomWithIdx(anchor).GetNeighbors():
                if neighbor.GetAtomicNum() != 1:
                    continue
                direction = xyz[neighbor.GetIdx()] - xyz[anchor]
                direction /= np.linalg.norm(direction)
                radius = Chem.GetPeriodicTable().GetRcovalent
                distance = radius(6) + radius(first.GetAtomWithIdx(n).GetAtomicNum())
                context = dict(parent_id=int(parent_id), parent_smiles=parent_canonical,
                    trigger_generation=int(trigger), synonymous_smiles=prefix, licensed_prefix=full_prefix,
                    first_atom=element, anchor_atom=anchor, hydrogen_index=neighbor.GetIdx(),
                    parent_pose=docked['pose'], parent_pose_sha256=docked['pose_sha256'],
                    parent_docking_affinity=docked['affinity'], core_block=Chem.MolToMolBlock(parsed),
                    core_xyz=xyz[:n].tolist(), first_xyz=(xyz[anchor] + distance * direction).tolist(),
                    direction=direction.tolist(), protocol_key=self.docking.protocol_key)
                context_id = sha(json.dumps(context, sort_keys=True).encode())[:24]
                context['context_id'] = context_id
                context['source_anchor_atom'] = int(match[anchor])
                context['source_atom_order'] = list(source_atom_order) if source_atom_order is not None else []
                context['parent_key'] = sha((parent_canonical + docked['pose_sha256']).encode())[:24]
                context['direction_key'] = sha(json.dumps(dict(parent=context['parent_key'],
                    anchor=int(match[anchor]), first_atom=element,
                    direction=[round(float(x), 6) for x in direction]), sort_keys=True).encode())[:24]
                if not self.graph_ok(first, context):
                    continue
                metrics = self.first_step_geometry(first, context, int(match[anchor]))
                if metrics:
                    self.node_counts['geometry_passed'] += 1
                    context['node_geometry'] = metrics
                    self.contexts[context_id] = context
                    licensed.append((full_prefix, context_id, Chem.MolToSmiles(first)))
                    if not all_hydrogen_directions:
                        break
                self.node_counts['geometry_failed'] += 1
        return licensed

    def check(self, raw, context_id, gid):
        context = self.contexts.get(context_id)
        if context is None or not raw.startswith(context['licensed_prefix']):
            raise ValueError('unlicensed_source')
        if sha(Path(context['parent_pose']).read_bytes()) != context['parent_pose_sha256']:
            raise ValueError('parent_pose_changed')
        mol = Chem.MolFromSmiles(raw)
        if mol is None or not self.graph_ok(mol, context):
            raise ValueError('parent_or_attachment_changed')
        canonical = Chem.MolToSmiles(mol)
        _, clean = normalize(raw)
        if clean != canonical:
            raise ValueError('normalization_changed_growth_graph')
        provenance = dict(growth_context_id=context_id,
            parent_id=context['parent_id'], parent_smiles=context['parent_smiles'],
            trigger_generation=context['trigger_generation'], first_atom=context['first_atom'],
            anchor_atom=context['anchor_atom'], parent_pose_sha256=context['parent_pose_sha256'],
            parent_docking_affinity=context['parent_docking_affinity'],
            parent_key=context.get('parent_key', ''), direction_key=context.get('direction_key', ''),
            source_anchor_atom=context.get('source_anchor_atom', ''))
        if not self.check_complete_children:
            node = context.get('node_geometry', {})
            if not (node.get('optimization_converged') and node.get('parent_drift', 1) < 1e-6
                    and node.get('direction_deviation_deg', 999) <= 20
                    and node.get('protein_clearance', 0) >= 2.6 and node.get('internal_clearance', 0) >= 2.0):
                raise ValueError('node_geometry_not_verified')
            return dict(provenance, node_geometry_passed=True,
                        complete_child_geometry_checked=False, geometry_passed=False)
        key = (context_id, canonical)
        if key not in self.cache:
            pose, metrics = self.geometry(mol, context, context_id + canonical)
            self.cache[key] = metrics
            if pose is not None:
                folder = self.output / 'geometry_poses'
                folder.mkdir(exist_ok=True)
                path = folder / f'{sha((context_id + canonical).encode())[:24]}.mol'
                Chem.MolToMolFile(pose, str(path))
                self.cache[key] = dict(metrics, geometry_pose=str(path))
        metrics = self.cache[key]
        if not metrics:
            raise ValueError('geometry_failed')
        return dict(**metrics, **provenance, geometry_passed=True, node_geometry_passed=True,
                    complete_child_geometry_checked=True)


class StrictAcceptance:
    def __init__(self, conf):
        self.output = Path(conf['output_dir'])
        self.gate = GeometryGate(conf) if conf.get('structure_aware_synonymous') else None
        self.seen = set()
        self.records = {}
        self.counts = Counter()
        self.consecutive_rejected = 0

    def audit(self, gid, context, reason):
        self.counts[reason] += 1
        append_csv(self.output / 'candidate_audit.csv', [dict(generated_id=gid,
            growth_context_id=context or '', outcome=reason)])

    def prepare(self, raw, context, gid, filter_fn, requires_context=False):
        self.counts['attempts'] += 1
        mol, canonical = normalize(raw)
        self.counts['chemical_valid'] += 1
        if not filter_fn(canonical):
            raise ValueError('chemical_filter_failed')
        self.counts['filter_passed'] += 1
        if requires_context and not context:
            raise ValueError('unlicensed_source')
        if context and self.gate.check_complete_children:
            self.counts['geometry_attempted'] += 1
        if context:
            self.counts['lineage_attempted'] += 1
        metrics = self.gate.check(raw, context, gid) if context else dict(geometry_passed=False)
        if context and self.gate.check_complete_children:
            self.counts['geometry_passed'] += 1
        if context:
            self.counts['lineage_passed'] += 1
        if canonical in self.seen:
            raise ValueError('duplicate_structure')
        return mol, canonical, metrics

    def commit(self, canonical, gid, context, metrics):
        self.seen.add(canonical)
        self.records[gid] = dict.fromkeys(PROVENANCE_COLUMNS, '')
        self.records[gid].update(canonical_smiles=canonical, **metrics)
        self.audit(gid, context, 'accepted')
        self.consecutive_rejected = 0

    def reject(self, gid, context, reason):
        self.audit(gid, context, reason)
        self.consecutive_rejected += 1

    def save_statistics(self):
        counts = dict(self.counts)
        attempts = counts.get('attempts', 0)
        counts.update(unique_accepted=len(self.seen), chemical_valid_rate=counts.get('chemical_valid', 0) / max(1, attempts),
                      unique_valid_yield=len(self.seen) / max(1, attempts), consecutive_rejected=self.consecutive_rejected,
                      geometry_pass_rate=counts.get('geometry_passed', 0) / max(1, counts.get('geometry_attempted', 0)))
        counts['complete_child_geometry_enabled'] = bool(self.gate and self.gate.check_complete_children)
        counts['lineage_pass_rate'] = counts.get('lineage_passed', 0) / max(1, counts.get('lineage_attempted', 0))
        (self.output / 'acceptance_statistics.json').write_text(json.dumps(counts, indent=2))
