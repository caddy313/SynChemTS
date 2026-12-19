from math import log, sqrt

from chemtsv2.abc import Policy


class Ucb1(Policy):
    def evaluate(child_state, conf):
        if child_state.visits == 0:
            return float('inf')
        ucb1 = (child_state.total_reward / child_state.visits) + conf["c_val"] * sqrt(
            2 * log(max(1, child_state.parent_node.state.visits)) / child_state.visits
        )
        return ucb1
