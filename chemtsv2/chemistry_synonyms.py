"""Generate and insert only geometry-licensed synonymous prefixes."""
import json
import ast
from pathlib import Path
import pandas as pd

from rdkit import Chem

from chemtsv2.SmilesEnumerator import SmilesEnumerator
from chemtsv2.Synonymous_processing import smi_tokenizer
from chemtsv2.structure_aware import append_csv


def systematic_attachment_prefixes(parent):
    """Enumerate each eligible physical carbon-H site exactly, not randomly.

    Root the SMILES at the selected carbon and bracket its main continuation,
    leaving the root as the attachment atom for the next appended token.
    Defined stereogenic carbons are protected; they are not growth anchors.
    The original RDKit output atom order is captured BEFORE other SMILES calls.
    """
    from chemtsv2.structure_aware import normalize
    mol, canonical = normalize(parent)
    result, excluded = [], []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6 or atom.GetTotalNumHs() == 0:
            continue
        if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            excluded.append(dict(anchor_atom=atom.GetIdx(), reason='protected_stereogenic_carbon'))
            continue
        rooted = Chem.MolToSmiles(mol, rootedAtAtom=atom.GetIdx(), canonical=False, isomericSmiles=True)
        order = list(ast.literal_eval(mol.GetProp('_smilesAtomOutputOrder')))
        tokens = smi_tokenizer(rooted)[1:]
        def ring(token):
            return token.isdigit() or (token.startswith('%') and token[1:].isdigit())
        i = 1
        while i < len(tokens):
            if ring(tokens[i]):
                i += 1
            elif tokens[i] in ['-', '=', '#', ':', '/', '\\'] and i + 1 < len(tokens) and ring(tokens[i + 1]):
                i += 2
            else:
                break
        j = i
        while j < len(tokens) and tokens[j] == '(':
            depth = 1
            j += 1
            while depth:
                depth += (tokens[j] == '(') - (tokens[j] == ')')
                j += 1
        tail = ''.join(tokens[j:])
        prefix = ''.join(tokens[:j]) + ('(' + tail + ')' if tail else '')
        parsed = Chem.MolFromSmiles(prefix)
        if parsed is None or Chem.MolToSmiles(parsed) != canonical or order[0] != atom.GetIdx():
            raise ValueError('Systematic prefix changed parent graph or atom order')
        result.append(dict(prefix=prefix, source_atom_order=order, anchor_atom=atom.GetIdx()))
    return result, excluded


def systematic_mother_nodes(mcts):
    """Select 10-20 licensed mothers and insert all admissible directions."""
    from chemtsv2.utils import has_passed_through_filters
    from chemtsv2.structure_aware import sha
    gate = mcts.acceptance.gate
    trigger = int(mcts.next_synonymous_trigger)
    goal = int(mcts.conf.get('select_num', 20))
    minimum = int(mcts.conf.get('minimum_licensed_mothers', 10))
    if not 10 <= minimum <= goal <= 20:
        raise ValueError('Expected 10-20 licensed mothers per event')
    frame = pd.read_csv(mcts.output_path).sort_values(
        ['reward', 'smiles'], ascending=[False, True], kind='stable').drop_duplicates('smiles')
    frame = frame[frame.smiles.str.len() > mcts.syn_length_filter].head(goal * 10)
    atoms = [a for a in ['C', 'N', 'O', 'S', 'F', 'Cl'] if a in mcts.syn_tokens and a in mcts.tokens]
    events, selected, candidates, sites = [], [], [], []
    for mother in frame.itertuples():
        if len(selected) == goal:
            break
        docked = gate.docking.get(mother.smiles)
        physical_nodes = set()
        this_mother = []
        excluded = []
        prefixes = []
        if docked['status'] == 'success':
            prefixes, excluded = systematic_attachment_prefixes(mother.smiles)
            for site in prefixes:
                prefix = site['prefix']
                if any(token not in mcts.syn_tokens for token in smi_tokenizer(prefix)):
                    sites.append(dict(trigger_generation=trigger, parent_id=int(mother.generated_id),
                        anchor_atom=site['anchor_atom'], status='unsupported_generator_token', licensed_directions=0))
                    continue
                licensed = gate.license_prefix(prefix, mother.smiles, mother.generated_id, trigger, atoms,
                    source_atom_order=site['source_atom_order'], all_hydrogen_directions=True,
                    first_step_filter=lambda s: has_passed_through_filters(s, mcts.conf))
                added = 0
                for full, context_id, canonical in licensed:
                    context = gate.contexts[context_id]
                    if context['direction_key'] in physical_nodes:
                        continue
                    physical_nodes.add(context['direction_key'])
                    existed = any(getattr(n.state, 'direction_key', None) == context['direction_key']
                                  for n in mcts.rootnode.state.child_nodes)
                    node = mcts.insert_smiles_to_tree(full, mother.reward, growth_context_id=context_id)
                    actual_id = node.state.growth_context_id
                    actual = gate.contexts[actual_id]
                    this_mother.append(dict(trigger_generation=trigger, parent_id=int(mother.generated_id),
                        source_smiles=mother.smiles, synonymous_smiles=actual['synonymous_smiles'],
                        licensed_prefix=node.position, growth_context_id=actual_id,
                        parent_key=node.state.syn_parent_key, direction_key=node.state.direction_key,
                        first_atom=actual['first_atom'], anchor_atom=actual['anchor_atom'],
                        source_anchor_atom=actual['source_anchor_atom'], hydrogen_index=actual['hydrogen_index'],
                        parent_pose_sha256=actual['parent_pose_sha256'], first_step_canonical=canonical,
                        inserted_new=not existed))
                    added += 1
                sites.append(dict(trigger_generation=trigger, parent_id=int(mother.generated_id),
                    anchor_atom=site['anchor_atom'], status='licensed' if added else 'no_passing_direction',
                    licensed_directions=added))
        for item in excluded:
            sites.append(dict(trigger_generation=trigger, parent_id=int(mother.generated_id),
                anchor_atom=item['anchor_atom'], status=item['reason'], licensed_directions=0))
        record = dict(trigger_generation=trigger, parent_id=int(mother.generated_id), parent_smiles=mother.smiles,
            parent_key=docked.get('parent_key', sha((mother.smiles + docked['pose_sha256']).encode())[:24]),
            docking_status=docked['status'], affinity=docked['affinity'], pose=docked['pose'],
            pose_sha256=docked['pose_sha256'], enumerated_sites=len(prefixes),
            licensed_directions=len(this_mother), selected=bool(this_mother))
        candidates.append(record)
        if this_mother:
            selected.append(record)
            events.extend(this_mother)
    out = Path(mcts.conf['output_dir'])
    append_csv(out / 'mother_candidates.csv', candidates)
    append_csv(out / 'selected_mothers.csv', selected)
    append_csv(out / 'direction_site_audit.csv', sites)
    append_csv(out / 'synonymous_events.csv', events)
    contexts = out / 'licensed_contexts'
    contexts.mkdir(exist_ok=True)
    for event in events:
        context = gate.contexts[event['growth_context_id']]
        (contexts / f"{context['context_id']}.json").write_text(json.dumps(context, indent=2))
    (out / 'node_statistics.json').write_text(json.dumps(dict(gate.node_counts), indent=2))
    mcts.conf['syn_only_mode'] = True
    mcts.logger.info('Systematic event %s: %s licensed mothers, %s directions', trigger, len(selected), len(events))
    if len(selected) < minimum:
        raise RuntimeError(f'Only {len(selected)} licensed mothers at event {trigger}; minimum is {minimum}')


def licensed_synonyms(mcts, row):
    gate = mcts.acceptance.gate
    trigger = int(mcts.next_synonymous_trigger)
    docked = gate.docking.get(row.smiles)
    append_csv(Path(mcts.conf['output_dir']) / 'selected_mothers.csv', [dict(
        trigger_generation=trigger, parent_id=int(row.generated_id), parent_smiles=row.smiles,
        docking_status=docked['status'], affinity=docked['affinity'],
        pose=docked['pose'], pose_sha256=docked['pose_sha256'])])
    if docked['status'] != 'success':
        return []
    enumerator = SmilesEnumerator()
    seen_prefixes, seen_children, events = set(), set(), []
    atoms = [a for a in ['C', 'N', 'O', 'S', 'F', 'Cl'] if a in mcts.syn_tokens and a in mcts.tokens]
    for _ in range(int(mcts.conf.get('synonymous_transform_times', 5000))):
        prefix = enumerator.randomize_smiles(row.smiles, rng=mcts.conf['random_generator'])
        if not prefix or prefix in seen_prefixes or '[CH]' in prefix:
            continue
        seen_prefixes.add(prefix)
        if any(t not in mcts.syn_tokens for t in smi_tokenizer(prefix)):
            continue
        # Reject duplicate chemical first steps before costly geometry checks.
        remaining = []
        for atom in atoms:
            first = Chem.MolFromSmiles(prefix + atom)
            if first is not None and Chem.MolToSmiles(first) not in seen_children:
                remaining.append(atom)
        if not remaining:
            continue
        for full, context_id, canonical in gate.license_prefix(prefix, row.smiles,
                row.generated_id, trigger, remaining):
            if canonical in seen_children:
                continue
            seen_children.add(canonical)
            existing = next((n for n in mcts.rootnode.state.child_nodes if n.position == full), None)
            if existing is not None:
                continue
            mcts.insert_smiles_to_tree(full, row.reward, growth_context_id=context_id)
            context = gate.contexts[context_id]
            events.append(dict(trigger_generation=trigger, parent_id=int(row.generated_id),
                source_smiles=row.smiles, synonymous_smiles=prefix, licensed_prefix=full,
                growth_context_id=context_id, first_atom=context['first_atom'],
                anchor_atom=context['anchor_atom'], parent_pose_sha256=context['parent_pose_sha256'],
                first_step_canonical=canonical))
    folder = Path(mcts.conf['output_dir']) / 'licensed_contexts'
    folder.mkdir(exist_ok=True)
    for event in events:
        context = gate.contexts[event['growth_context_id']]
        (folder / (context['context_id'] + '.json')).write_text(json.dumps(context, indent=2))
    (Path(mcts.conf['output_dir']) / 'node_statistics.json').write_text(json.dumps(dict(gate.node_counts), indent=2))
    return events
