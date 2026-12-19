"""Dedicated process entry point: no modifications to active scalar experiments."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    from chemtsv2 import mcts as scalar
    from chemtsv2 import structure_aware
    from chemtsv2.pareto_mcts import ParetoMCTS, ParetoNode
    # Only this interpreter sees the opt-in classes. Existing workers are unaffected.
    scalar.Node = ParetoNode
    # Include dual fields even in warmup records so CSV columns cannot change at 5000.
    for column in ['dual_geometry_verified', 'dual_target_provenance']:
        if column not in structure_aware.PROVENANCE_COLUMNS:
            structure_aware.PROVENANCE_COLUMNS.append(column)
    from chemtsv2.cli import run
    run.MCTS = ParetoMCTS
    run.main()


if __name__ == '__main__':
    main()
