import os
import sys
import time

import numpy as np
import pandas as pd
import pickle
from rdkit import Chem

from chemtsv2.utils import (
    generate_smiles_as_token_index,
    build_smiles_from_token_index,
    evaluate_node,
    get_token_to_add,
    get_expanded_node_index,
    back_propagation,
)

from chemtsv2.SmilesEnumerator import SmilesEnumerator
from chemtsv2.Synonymous_processing  import  standardize_smiles,smi_tokenizer


class State:
    def __init__(self, position=["&"], parent=None, source_model="default"):
        self.position = position
        self.visits = 0
        self.total_reward = 0
        self.parent_node = parent
        self.child_nodes = []
        self.source_model = source_model  # 👈 加上这一行
        self.growth_context_id = None
        self.syn_parent_key = None
        self.syn_available_epochs = set()
        self.direction_key = None
    def clone(
        self,
        include_visit=False,
        include_total_reward=False,
        include_parent_node=False,
        include_child_node=False,

    ):
        st = State()
        st.position = self.position[:]
        st.visits = self.visits if include_visit else 0
        st.total_reward = self.total_reward if include_total_reward else 0
        st.parent_node = self.parent_node if include_parent_node else None
        st.child_nodes = self.child_nodes if include_child_node else []
        st.source_model = self.source_model  # 👈 克隆时保留 source_model
        st.growth_context_id = getattr(self, 'growth_context_id', None)
        st.syn_parent_key = getattr(self, 'syn_parent_key', None)
        st.syn_available_epochs = set(getattr(self, 'syn_available_epochs', set()))
        st.direction_key = getattr(self, 'direction_key', None)
        return st

    def add_position(self, m):
        self.position.append(m)


class Node:
    def __init__(self, position=None, state=None, conf=None):
        self.position = position
        self.state = state
        self.conf = conf

    def select_node(self, policy_evaluator, logger):
        candidates = self.state.child_nodes
        # After the first synonymous transform, start each new traversal from
        # one of the complete synonymous-SMILES nodes.  The large node itself
        # remains unexpanded until it is selected and read by the model.
        if self.conf.get("syn_only_mode") and self.state.parent_node is None:
            synonymous_candidates = [
                child for child in candidates if child.state.source_model == "syn"
            ]
            if synonymous_candidates:
                candidates = synonymous_candidates
            elif self.conf.get('structure_aware_synonymous'):
                raise RuntimeError('No licensed synonymous nodes; ordinary-generation fallback forbidden')

        score_list = []
        if (self.state.parent_node is None and self.conf.get('parent_direction_selection')
                and self.conf.get('syn_only_mode')):
            return self.select_parent_direction(candidates, logger)
        logger.debug("UCB:")
        for child in candidates:
            score = policy_evaluator.evaluate(child.state, self.conf)
            score_list.append(score)
            logger.debug(f"{child.position} {score}")
        m = np.amax(score_list)
        indices = np.nonzero(score_list == m)[0]
        ind = int(self.conf["random_generator"].choice(indices))
        s = candidates[ind]
        logger.debug(f"\nindex {ind} {self.position} {m}")
        return s

    def select_parent_direction(self, candidates, logger):
        """A real first sampling opportunity per mother/event, then UCB.

        This imposes no quota on successful children. Arm statistics are sums
        of real updates on the licensed direction nodes, never root history.
        """
        from math import log, sqrt
        from chemtsv2.structure_aware import append_csv
        groups = {}
        for child in candidates:
            groups.setdefault(child.state.syn_parent_key, []).append(child)
        epoch = int(self.conf['active_synonymous_generation'])
        counts = self.conf.setdefault('syn_epoch_selection_counts', {})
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
            scores = []
            for key in keys:
                visits = sum(n.state.visits for n in groups[key])
                reward = sum(n.state.total_reward for n in groups[key])
                scores.append(float('inf') if visits == 0 else reward / visits + self.conf['c_val'] * sqrt(2 * log(max(1, total)) / visits))
            maximum = max(scores)
            ties = [i for i, score in enumerate(scores) if score == maximum]
            key = keys[int(rng.choice(ties))]
            options = groups[key]
            reason = 'parent_ucb'
        from policy.ucb1 import Ucb1
        scores = [Ucb1.evaluate(n.state, self.conf) for n in options]
        maximum = max(scores)
        ties = [i for i, score in enumerate(scores) if score == maximum]
        selected = options[int(rng.choice(ties))]
        counts[f'{epoch}:{key}'] = counts.get(f'{epoch}:{key}', 0) + 1
        append_csv(os.path.join(self.conf['output_dir'], 'direction_selections.csv'), [dict(
            active_trigger_generation=epoch, parent_key=key,
            growth_context_id=selected.state.growth_context_id,
            visits_before_selection=selected.state.visits, reason=reason)])
        return selected

    def add_node(self, m, state):
        state.parent_node = self
        node = Node(position=m, state=state, conf=self.conf)
        self.state.child_nodes.append(node)
        return node

    def has_only_terminal_children(self):
        return bool(self.state.child_nodes) and all(child.position == '\n' for child in self.state.child_nodes)

    def expansion_child(self, token, state):
        # A direction can be sampled again after its previous accepted branch
        # terminated. Reuse its actual child, never index an unrelated sibling.
        for child in self.state.child_nodes:
            if child.position == token:
                return child
        return self.add_node(token, state)

    def update(self, reward):
        self.state.visits += 1
        self.state.total_reward += reward




class MCTS:
    def __init__(
        self,
        root_state,
        conf,
        tokens,
        model,
        syn_tokens,
        syn_model,
        reward_calculator,
        policy_evaluator,
        logger,
            ):
        self.start_time = time.time()
        self.rootnode = Node(state=root_state, conf=conf)
        self.conf = conf
        self.tokens = tokens
        self.model = model
        self.syn_tokens = syn_tokens
        self.syn_model = syn_model
        self.reward_calculator = reward_calculator
        self.policy_evaluator = policy_evaluator
        self.logger = logger
        self.syn_length_filter = self.conf.get("syn_length_filter", 15)


        self.valid_smiles_list = []
        self.depth_list = []
        self.objective_values_list = []
        self.reward_values_list = []
        self.elapsed_time_list = []
        self.generated_dict = {}  # dictionary of generated compounds
        self.generated_id_list = []
        self.filter_check_list = []
        self.heavy_atom_count_list=[]
        self.generation_phase_list = []
        self.source_model_list = []
        self.total_valid_num = 0
        self.acceptance = None
        self.provenance_list = []
        if conf.get('unique_valid_only'):
            from chemtsv2.structure_aware import StrictAcceptance
            self.acceptance = StrictAcceptance(conf)



        if conf["batch_reward_calculation"]:
            self.obj_column_names = [
                f.__name__ for f in self.reward_calculator.get_batch_objective_functions()
            ]
        else:
            self.obj_column_names = [
                f.__name__ for f in self.reward_calculator.get_objective_functions(self.conf)
            ]
        self.output_path = os.path.join(conf["output_dir"], f"result_C{conf['c_val']}.csv")
        if os.path.exists(self.output_path) and not conf["restart"]:
            sys.exit(
                f"[ERROR] {self.output_path} already exists. Please specify a different file name."
            )

        self.gid = 0
        self.loop_counter_for_selection = 0
        self.loop_counter_for_expansion = 0
        self.expanded_before = {}

        if conf["threshold_type"] == "time":
            self.threshold = time.time() + 3600 * conf["hours"]
        elif conf["threshold_type"] == "generation_num":
            self.threshold = conf["generation_num"]
        else:
            sys.exit("[ERROR] Specify 'threshold_type': [time, generation_num]")

        self.synonymous_interval = conf.get(
            "synonymous_interval", conf.get("synonymous_threshold_num")
        )
        self.synonymous_start_generation = conf.get("synonymous_start_generation")
        if self.synonymous_start_generation is not None:
            self.next_synonymous_trigger = int(self.synonymous_start_generation)
        elif self.synonymous_interval is not None:
            self.next_synonymous_trigger = int(self.synonymous_interval)
        else:
            self.next_synonymous_trigger = None

        if self.synonymous_interval is not None:
            self.synonymous_interval = int(self.synonymous_interval)
            if self.synonymous_interval <= 0:
                raise ValueError("synonymous_interval must be greater than zero")

        self.checkpoint_interval = conf.get("checkpoint_interval")
        self.next_checkpoint_generation = None
        if self.checkpoint_interval is not None:
            self.checkpoint_interval = int(self.checkpoint_interval)
            if self.checkpoint_interval <= 0:
                raise ValueError("checkpoint_interval must be greater than zero")
            self.next_checkpoint_generation = self.checkpoint_interval

    def flush(self):
        result_data = {
            "generated_id": self.generated_id_list,
            "smiles": self.valid_smiles_list,
            "reward": self.reward_values_list,
            "depth": self.depth_list,
            "elapsed_time": self.elapsed_time_list,
            "is_through_filter": self.filter_check_list,
        }
        if self.conf.get("record_generation_phase", False):
            result_data["generation_phase"] = self.generation_phase_list
            result_data["source_model"] = self.source_model_list
        df = pd.DataFrame(result_data)
        # 强制 reward 列为数值类型
        df["reward"] = pd.to_numeric(df["reward"], errors="coerce")
        df_obj = pd.DataFrame(self.objective_values_list, columns=self.obj_column_names)
        df = pd.concat([df, df_obj], axis=1)
        if self.acceptance is not None:
            df = pd.concat([df, pd.DataFrame(self.provenance_list)], axis=1)
            self.acceptance.save_statistics()
        if os.path.exists(self.output_path):
            df.to_csv(self.output_path, mode="a", index=False, header=False)
        else:
            df.to_csv(self.output_path, mode="w", index=False)
        self.logger.info(f"save results at {self.output_path}")


        self.generated_id_list.clear()
        self.valid_smiles_list.clear()
        self.reward_values_list.clear()
        self.depth_list.clear()
        self.elapsed_time_list.clear()
        self.filter_check_list.clear()
        self.objective_values_list.clear()
        self.generation_phase_list.clear()
        self.source_model_list.clear()
        self.provenance_list.clear()
        self._trigger_due_synonymous_events()








    def search(self):
        """initialization of search tree"""
        ckpt_path = os.path.join(self.conf["output_dir"], self.conf["checkpoint_file"])
        if self.conf["restart"] and os.path.exists(ckpt_path):
            self.logger.info(f"Load the checkpoint file from {ckpt_path}")
            self.load_checkpoint()

        while (
            time.time() if self.conf["threshold_type"] == "time" else self.total_valid_num
        ) < self.threshold:
            node = self.rootnode
            state = node.state.clone()

            """selection step"""
            node_pool = []
            while node.state.child_nodes != []:
                if (self.conf.get('parent_direction_selection') and node.state.source_model == 'syn'
                        and node.has_only_terminal_children()):
                    self.logger.debug('Resampling a direction/prefix whose accepted branches terminated')
                    break
                node = node.select_node(self.policy_evaluator, self.logger)
                state.add_position(node.position)
                state.source_model = node.state.source_model
                state.growth_context_id = getattr(node.state, 'growth_context_id', None)
                state.syn_parent_key = getattr(node.state, 'syn_parent_key', None)
            self.logger.info(f"state position: {state.position}")
            if self.conf.get('parent_direction_selection'):
                self.logger.info('Growth context: %s', state.growth_context_id)

            self.logger.debug(
                f"infinite loop counter (selection): {self.loop_counter_for_selection}"
            )
            if node.position == "\n":
                back_propagation(node, reward=-1.0)
                self.loop_counter_for_selection += 1
                if (
                    self.loop_counter_for_selection
                    > self.conf["infinite_loop_threshold_for_selection"]
                ):
                    self.flush()
                    sys.exit(
                        "[WARN] Infinite loop is detected in the selection step. Change hyperparameters or RNN model."
                    )
                continue
            else:
                self.loop_counter_for_selection = 0

            """expansion step"""
            model, tokens = self.get_model_and_tokens(state)
            expanded = get_expanded_node_index(
                model,
                state.position,
                tokens,
                self.logger,
                threshold=self.conf["expansion_threshold"],
            )
            self.logger.debug(
                f"infinite loop counter (expansion): {self.loop_counter_for_expansion}"
            )
            if set(expanded) == self.expanded_before:
                self.loop_counter_for_expansion += 1
                if (
                    self.loop_counter_for_expansion
                    > self.conf["infinite_loop_threshold_for_expansion"]
                ):
                    self.flush()
                    sys.exit(
                        "[WARN] Infinite loop is detected in the expansion step. Change hyperparameters or RNN model."
                    )
            else:
                self.loop_counter_for_expansion = 0
            self.expanded_before = set(expanded)

            """simulation step"""
            new_compound = []
            nodeadded = []
            evaluation_batch_size = self.conf.get("evaluation_batch_size")
            if evaluation_batch_size is not None:
                evaluation_batch_size = int(evaluation_batch_size)
                if evaluation_batch_size <= 0:
                    raise ValueError("evaluation_batch_size must be greater than zero")

            simulation_counter = 0
            while (
                simulation_counter < self.conf["simulation_num"]
                if evaluation_batch_size is None
                else len(new_compound) < evaluation_batch_size
            ):
                simulation_counter += 1
                _, tokens = self.get_model_and_tokens(state)
                nodeadded_tmp = get_token_to_add(expanded, tokens, self.logger)
                if not nodeadded_tmp:
                    break
                nodeadded.extend(nodeadded_tmp)
                for n in nodeadded_tmp:



                    position_tmp = state.position + [n]
                    model, tokens = self.get_model_and_tokens(state)

                    generated_token_indexes = generate_smiles_as_token_index(
                        model, position_tmp, tokens, self.conf
                    )

                    new_compound.append(
                        build_smiles_from_token_index(
                            generated_token_indexes,
                            tokens,
                            use_selfies=self.conf["use_selfies"],
                        )
                    )
                    if (
                        evaluation_batch_size is not None
                        and len(new_compound) >= evaluation_batch_size
                    ):
                        break

            if evaluation_batch_size is not None:
                new_compound = new_compound[:evaluation_batch_size]
                nodeadded = nodeadded[:evaluation_batch_size]

            # Stop exactly at the next phase/transform boundary.  Without this
            # cap a multi-proposal cycle can overshoot 5,000 or a 1,000-step
            # interval, making the two experimental rounds ambiguous.
            if self.conf["threshold_type"] == "generation_num":
                next_boundary = self.threshold
                common_phase_boundary = self.conf.get('generation_phase_boundary')
                if common_phase_boundary is not None and self.total_valid_num < common_phase_boundary:
                    next_boundary = min(next_boundary, common_phase_boundary)
                if self.next_synonymous_trigger is not None:
                    next_boundary = min(next_boundary, self.next_synonymous_trigger)
                remaining = int(next_boundary - self.total_valid_num)
                new_compound = new_compound[:remaining]
                nodeadded = nodeadded[:remaining]

            _gids = list(range(self.gid, self.gid + len(new_compound)))
            self.gid += len(new_compound)
            if self.conf.get('parent_direction_selection') and state.growth_context_id and new_compound:
                self.record_direction_rollout(state.growth_context_id, len(new_compound), _gids[0])

            self.logger.debug(f"Added nodes: {nodeadded}")
            self.logger.debug(f"Generated molecules dictionary: {self.generated_dict}")
            self.logger.info(f"New compounds: {new_compound}")
            self.logger.debug(
                "\n"
                + "\n".join([
                    f"Index {i}: {c} (last character {c[-1]}, line break: "
                    + str(c[-1] == "\n")
                    + ")"
                    for i, c in enumerate(new_compound)
                ])
            )
            (
                node_index,
                objective_values,
                valid_smiles,
                generated_id_list,
                filter_check_list,
            ) = evaluate_node(
                new_compound,
                self.generated_dict,
                self.reward_calculator,
                self.conf,
                self.logger,
                _gids,
                acceptance=self.acceptance,
                candidate_contexts=[state.growth_context_id] * len(new_compound),
                requires_context=bool(self.conf.get('structure_aware_synonymous') and
                    self.total_valid_num >= self.synonymous_start_generation),
            )

            if self.acceptance is not None:
                self.acceptance.save_statistics()
                if self.acceptance.consecutive_rejected >= self.conf.get('max_consecutive_rejected', 10000):
                    self.save_checkpoint()
                    raise RuntimeError('10,000 consecutive rejected candidates; saved incomplete checkpoint')

            if len(valid_smiles) == 0:
                back_propagation(node, reward=-1.0)
                continue

            valid_num = len(valid_smiles)
            previous_valid_num = self.total_valid_num
            self.total_valid_num += valid_num


            self.valid_smiles_list.extend(valid_smiles)
            depth = len(state.position)
            self.depth_list.extend([depth for _ in range(valid_num)])
            elapsed_time = round(time.time() - self.start_time, 1)
            self.elapsed_time_list.extend([elapsed_time for _ in range(valid_num)])
            self.objective_values_list.extend(objective_values)
            self.generated_id_list.extend(generated_id_list)
            self.filter_check_list.extend(filter_check_list)
            if self.acceptance is not None:
                for g in generated_id_list:
                    self.acceptance.records[g]['active_synonymous_generation'] = (
                        self.conf.get('active_synonymous_generation', '') if state.growth_context_id else '')
                self.provenance_list.extend([self.acceptance.records[g] for g in generated_id_list])
            phase_boundary = self.conf.get('generation_phase_boundary', self.synonymous_start_generation)
            self.generation_phase_list.extend(
                [
                    "round_1"
                    if phase_boundary is not None and index <= phase_boundary
                    else "round_2"
                    if phase_boundary is not None
                    else "generation"
                    for index in range(previous_valid_num + 1, self.total_valid_num + 1)
                ]
            )
            self.source_model_list.extend([state.source_model] * valid_num)




            self.logger.info(f"Number of valid SMILES in this cycle: {self.total_valid_num}")
            self.logger.debug(
                f"\nNode index: {node_index} \nObjective_values: {objective_values} \nValid smiles: {valid_smiles} \nTime {elapsed_time}"
            )

            re_list = []
            for i in range(len(node_index)):
                m = node_index[i]
                atom = nodeadded[m]
                state_clone = state.clone(include_visit=True, include_total_reward=True)

                node_pool.append(node.expansion_child(atom, state_clone))

                self.logger.debug(
                    "\n"
                    + "\n".join([
                        f"Child node position: {c.position}" for c in node.state.child_nodes
                    ])
                )

                re = (
                    -1
                    if atom == "\n" and self.acceptance is None
                    else self.reward_calculator.calc_reward_from_objective_values(
                        values=objective_values[i], conf=self.conf,smiles=valid_smiles[i]
                    )
                )
                if self.conf["include_filter_result_in_reward"]:
                    re *= filter_check_list[i]

                re_list.append(re)
                self.logger.debug(f"\nAdded atom: {atom} \nReward list: {re_list}")
            self.reward_values_list.extend(re_list)

            """backpropation step"""
            for i in range(len(node_pool)):
                node = node_pool[i]
                back_propagation(node, reward=re_list[i])

            self.logger.debug(
                "\n"
                + "\n".join([
                    f"Child node position: {c.position} Total reward: {c.state.total_reward} Visit count: {c.state.visits}"
                    for c in node_pool
                ])
            )

            if self._synonymous_trigger_due():
                self.flush()
            elif (
                len(self.valid_smiles_list) > self.conf["flush_threshold"]
                and self.conf["flush_threshold"] != -1
            ):
                self.flush()

            """save checkpoint file"""
            if self.conf["save_checkpoint"]:
                if self.next_checkpoint_generation is None:
                    self.save_checkpoint()
                elif self.total_valid_num >= self.next_checkpoint_generation:
                    while self.next_checkpoint_generation <= self.total_valid_num:
                        self.next_checkpoint_generation += self.checkpoint_interval
                    self.save_checkpoint()

        if len(self.valid_smiles_list) > 0:
            self.flush()



    def record_direction_rollout(self, context_id, proposals, start_gid=0):
        from chemtsv2.structure_aware import append_csv
        context = self.acceptance.gate.contexts[context_id]
        epoch = int(self.conf['active_synonymous_generation'])
        key = context.get('parent_key', context['parent_smiles'])
        counts = self.conf.setdefault('syn_epoch_rollout_counts', {})
        counts[f'{epoch}:{key}'] = counts.get(f'{epoch}:{key}', 0) + proposals
        append_csv(os.path.join(self.conf['output_dir'], 'direction_rollouts.csv'), [dict(
            active_trigger_generation=epoch, parent_key=key, growth_context_id=context_id,
            proposal_count=proposals, start_gid=start_gid)])

    def insert_smiles_to_tree(self, full_smiles: str, reward: float, growth_context_id=None) -> Node:
        """Insert the complete SMILES as one node for lazy tokenization."""
        current_node = self.rootnode

        context = (self.acceptance.gate.contexts[growth_context_id]
                   if growth_context_id and self.acceptance is not None else None)
        direction_key = context.get('direction_key', growth_context_id) if context else None
        epoch = int(context['trigger_generation']) if context else None
        for child in current_node.state.child_nodes:
            if ((direction_key is not None and getattr(child.state, 'direction_key', None) == direction_key)
                    or (direction_key is None and child.position == full_smiles)):
                current_node = child
                if epoch is not None:
                    child.state.syn_available_epochs.add(epoch)
                break
        else:
            new_state = State(position=current_node.state.position[:], source_model='syn')
            # 这里把完整字符串当一个 token 加入 position
            new_state.add_position(full_smiles)
            new_state.source_model = "syn"
            new_state.growth_context_id = growth_context_id
            new_state.direction_key = direction_key
            new_state.mother_reward_prior = float(reward)
            if context:
                new_state.syn_parent_key = context.get('parent_key', context['parent_smiles'])
                new_state.syn_available_epochs.add(epoch)

            # m=full_smiles，状态里 position 也有 full_smiles
            new_node = current_node.add_node(full_smiles, new_state)
            current_node = new_node
            if self.conf.get('parent_direction_selection'):
                from chemtsv2.structure_aware import append_csv
                append_csv(os.path.join(self.conf['output_dir'], 'direction_initialization.csv'), [dict(
                    trigger_generation=epoch, parent_key=new_state.syn_parent_key,
                    growth_context_id=growth_context_id, visits=new_state.visits,
                    total_reward=new_state.total_reward, mother_reward_prior=float(reward))])
        return current_node

    def structure_aware_trigger(self):
        from chemtsv2.structure_aware import append_csv
        from chemtsv2.chemistry_synonyms import licensed_synonyms
        if self.conf.get('systematic_directions'):
            from chemtsv2.chemistry_synonyms import systematic_mother_nodes
            self.conf['active_synonymous_generation'] = int(self.next_synonymous_trigger)
            return systematic_mother_nodes(self)
        frame = pd.read_csv(self.output_path).sort_values(
            ['reward', 'smiles'], ascending=[False, True], kind='stable')
        count = int(self.conf.get('select_num', 10))
        frame = frame.head(count * 10).drop_duplicates('smiles')
        parents = frame[frame.smiles.str.len() > self.syn_length_filter].head(count)
        events = []
        for row in parents.itertuples():
            try:
                events.extend(licensed_synonyms(self, row))
            except (ValueError, RuntimeError) as error:
                self.logger.warning('Mother %s unavailable: %s', row.generated_id, error)
        append_csv(os.path.join(self.conf['output_dir'], 'synonymous_events.csv'), events)
        self.conf['syn_only_mode'] = True
        if not any(n.state.growth_context_id for n in self.rootnode.state.child_nodes):
            # Save the accepted warm-up and make the failure explicit.
            raise RuntimeError('No structure-approved nodes; ordinary-generation fallback forbidden')

    def _synonymous_trigger_due(self):
        if self.next_synonymous_trigger is None:
            return False
        if self.conf["threshold_type"] != "generation_num":
            return self.total_valid_num >= self.next_synonymous_trigger
        # A transform at the final molecule cannot influence later generation.
        return (
            self.next_synonymous_trigger < self.threshold
            and self.total_valid_num >= self.next_synonymous_trigger
        )

    def _trigger_due_synonymous_events(self):
        while self._synonymous_trigger_due():
            trigger_generation = self.next_synonymous_trigger
            self.logger.info(
                "Synonymous-SMILES transform at valid generation %s",
                trigger_generation,
            )
            try:
                self.synonymous_trigger()
            except Exception:
                if self.acceptance is not None:
                    # Advance the failed event before snapshotting to avoid
                    # recursively retriggering it while saving the checkpoint.
                    self.next_synonymous_trigger += self.synonymous_interval
                    self.save_checkpoint()
                raise
            self.next_synonymous_trigger += self.synonymous_interval


    def synonymous_trigger(self):
        if self.conf.get('structure_aware_synonymous'):
            return self.structure_aware_trigger()
        # === 用户配置 ===
        # 输入文件名
        print("strigeer start!!!!!")
        # === 读取数据 ===
        df=pd.read_csv(self.output_path)
        select_num= self.conf.get("select_num", 10)
        synonymous_transform_times= self.conf.get("synonymous_transform_times", 5000)


        # === 1. 按 reward 降序排序 ===
        df_sorted = df.sort_values(by="reward", ascending=False)

        # === 2. 取前 200 行 ===
        df_top_200 = df_sorted.head(select_num*10)


        # === 3. 去除重复 SMILES，只保留第一个，并进行长度筛选 ===
        df_unique = df_top_200.drop_duplicates(subset="smiles", keep="first")
        df_length_filtered = df_unique[df_unique["smiles"].str.len() > self.syn_length_filter]

        # === 4. 取前 select_num 个或仍然剩下的个数 ===
        df_top = df_length_filtered.head(min(select_num, len(df_length_filtered)))

        df_top.to_csv(self.conf['output_dir']+"/synonymous_added_smiles.csv", index=False, encoding='utf-8-sig', mode='a', header=False)

        smiles_list=df_top["smiles"]
        reward_list=df_top["reward"]


        sme = SmilesEnumerator()
        synonym_event_rows = []
        trigger_generation = int(self.next_synonymous_trigger)
        for wait_smiles,reward in zip(smiles_list,reward_list):
                synonymous_mol_list=[]
                print("wait_smiles:",wait_smiles)
                for i in range(synonymous_transform_times):

                    synonymous_mol = sme.randomize_smiles(
                        wait_smiles, rng=self.conf["random_generator"]
                    )
                    synonymous_mol_list.append(synonymous_mol)



                # Filter [CH] and de-duplicate while retaining RNG generation order.
                # A set would make insertion order depend on Python's hash seed and
                # break reproducibility even when random_seed is fixed.
                unique_lst_nonstandard = list(
                    dict.fromkeys(
                        smi for smi in synonymous_mol_list if "[CH]" not in smi
                    )
                )


                test_list_addC=[]
                for smi in unique_lst_nonstandard:
                    appended_connected = smi + "C"   # 直接连起来（通常改变连接性）
                    try:
                        mol_addC = Chem.MolFromSmiles(appended_connected)
                        canonical_smiles = Chem.MolToSmiles(mol_addC) if mol_addC else None
                    except Exception: # 👈 加上 Exception
                        canonical_smiles = None
                    test_list_addC.append(canonical_smiles)

                df = pd.DataFrame({
                    'unique_lst_nonstandard': unique_lst_nonstandard,
                    'test': test_list_addC
                })
                df_unique = df.dropna().copy() #去除none
                df_unique = df_unique.drop_duplicates(subset=['test'], keep='first') #去除重复


                df_unique_lst = df_unique['unique_lst_nonstandard']
                df_unique_lst.to_csv(self.conf['output_dir']+"/synonymous_added_smiles.csv", index=False, encoding='utf-8-sig', mode='a', header=False)


                for wait_add in list(df_unique_lst):
                    # '''取决于加入分词后的tokens，还是整个分子当做一个token'''
                    # wait_add_tokens=smi_tokenizer(wait_add)
                    '''将其放入列表'''

                    try:
                        wait_add_tokens = smi_tokenizer(wait_add)
                    except (AssertionError, TypeError):
                        continue
                    if any(token not in self.syn_tokens for token in wait_add_tokens):
                        continue
                    self.insert_smiles_to_tree(wait_add,reward)
                    synonym_event_rows.append(
                        {
                            "trigger_generation": trigger_generation,
                            "source_smiles": wait_smiles,
                            "synonymous_smiles": wait_add,
                            "source_reward": reward,
                        }
                    )

                # with open(self.output_path, "a", newline="") as f:
                #     writer = csv.writer(f)
                #     writer.writerow([wait_smiles, reward,synonymous_mol_list])
                # 👇 建议补上这两行，确保触发后火力集中
        if synonym_event_rows:
            event_path = os.path.join(
                self.conf["output_dir"], "synonymous_events.csv"
            )
            pd.DataFrame(synonym_event_rows).to_csv(
                event_path,
                mode="a",
                index=False,
                header=not os.path.exists(event_path),
            )

        self.conf["syn_only_mode"] = True

        print("trigger finish")



    def get_model_and_tokens(self, state):
        if state.source_model == "syn":
            print("use syn model !!!!!")
            return self.syn_model, self.syn_tokens
        return self.model, self.tokens



    def load_checkpoint(self):
        strict_requested = bool(self.conf.get('unique_valid_only'))
        ckpt_path = os.path.join(self.conf["output_dir"], self.conf["checkpoint_file"])
        with open(ckpt_path, mode="rb") as f:
            cp_obj = pickle.load(f)
        self.gid = cp_obj["gid"]
        self.loop_counter_for_selection = cp_obj["loop_counter_for_selection"]
        self.loop_counter_for_expansion = cp_obj["loop_counter_for_expansion"]
        self.expanded_before = cp_obj["expanded_before"]
        self.start_time = cp_obj["start_time"]
        self.rootnode = cp_obj["rootnode"]
        self.conf = cp_obj["conf"]
        self.generated_dict = cp_obj["generated_dict"]
        restored = cp_obj.get('acceptance')
        if (restored is not None and restored.gate is not None and self.acceptance is not None
                and self.acceptance.gate.docking.protocol_key != restored.gate.docking.protocol_key):
            raise ValueError('Checkpoint docking protocol changed')
        self.acceptance = restored
        if strict_requested and self.acceptance is None:
            raise ValueError('Legacy checkpoint lacks strict-admission provenance')
        self.total_valid_num = cp_obj["total_valid_num"]
        self.next_synonymous_trigger = cp_obj.get(
            "next_synonymous_trigger", self.next_synonymous_trigger
        )
        self.next_checkpoint_generation = cp_obj.get(
            "next_checkpoint_generation", self.next_checkpoint_generation
        )
        if self.acceptance is not None and os.path.exists(self.output_path):
            # A crash can leave flushed CSV rows newer than the last checkpoint.
            # Restore the checkpoint's committed prefix, never count them twice.
            frame = pd.read_csv(self.output_path)
            prefix = frame.head(self.total_valid_num)
            if len(prefix) != self.total_valid_num or set(prefix.smiles) != self.acceptance.seen:
                raise ValueError('Checkpoint/result prefix mismatch')
            if len(frame) > len(prefix):
                temporary = self.output_path + '.restore.tmp'
                prefix.to_csv(temporary, index=False)
                os.replace(temporary, self.output_path)
            for filename, column, boundary in [('candidate_audit.csv', 'generated_id', self.gid),
                    ('selected_mothers.csv', 'trigger_generation', self.next_synonymous_trigger),
                    ('synonymous_events.csv', 'trigger_generation', self.next_synonymous_trigger)]:
                path = os.path.join(self.conf['output_dir'], filename)
                if os.path.exists(path) and boundary is not None:
                    table = pd.read_csv(path)
                    table[table[column] < boundary].to_csv(path, index=False)

    def save_checkpoint(self):
        # Persist buffers and due trigger effects before serializing counters.
        # The checkpoint and CSV then describe the same committed prefix.
        if self.valid_smiles_list:
            self.flush()
        ckpt_fname = self.conf["checkpoint_file"]
        ckpt_path = os.path.join(self.conf["output_dir"], ckpt_fname)
        stem, ext = ckpt_fname.rsplit(".", 1)
        # To keep the three most recent checkpoint files.
        ckpt1_path = os.path.join(self.conf["output_dir"], f"{stem}2.{ext}")
        ckpt2_path = os.path.join(self.conf["output_dir"], f"{stem}3.{ext}")
        if os.path.exists(ckpt1_path):
            # Unlike POSIX rename, os.rename() cannot replace an existing file
            # on Windows.  Checkpoint 3 normally already exists from the third
            # rotation, so use the cross-platform replacing operation.
            os.replace(ckpt1_path, ckpt2_path)
        if os.path.exists(ckpt_path):
            os.replace(ckpt_path, ckpt1_path)

        cp_obj = {
            "gid": self.gid,
            "loop_counter_for_selection": self.loop_counter_for_selection,
            "loop_counter_for_expansion": self.loop_counter_for_expansion,
            "expanded_before": self.expanded_before,
            "start_time": self.start_time,
            "conf": self.conf,
            "rootnode": self.rootnode,
            "generated_dict": self.generated_dict,
            "acceptance": self.acceptance,
            "total_valid_num": self.total_valid_num,
            "next_synonymous_trigger": self.next_synonymous_trigger,
            "next_checkpoint_generation": self.next_checkpoint_generation,
        }

        with open(ckpt_path, mode="wb") as f:
            pickle.dump(cp_obj, f)
