"""QuickVina 2 docking reward with ligand-efficiency compensation.

QuickVina 2 is based on the AutoDock Vina 1.1.2 command-line interface.  In
particular, it does not accept newer Vina options such as ``--spacing``,
``--max_evals``, ``--min_rmsd`` or ``--verbosity``.  Keeping its command
construction separate from the Vina 1.2.x reward prevents accidental use of
unsupported options during long generation runs.
"""

import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from meeko import MoleculePreparation  # pyright: ignore[reportMissingImports]
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolTransforms
from rdkit.Geometry import Point3D

from chemtsv2.abc import Reward


_VINA_RESULT_RE = re.compile(
    r"^REMARK\s+VINA\s+RESULT:\s+(-?\d+(?:\.\d+)?)", re.MULTILINE
)


def build_qvina2_command(conf, ligand_path, output_path):
    """Build a QuickVina 2 command using only options supported upstream."""
    executable = os.environ.get("QVINA2_BIN", conf["qvina2_bin_path"])
    command = [
        executable,
        "--receptor",
        conf["qvina2_receptor"],
        "--ligand",
        ligand_path,
        "--center_x",
        str(conf["qvina2_center"][0]),
        "--center_y",
        str(conf["qvina2_center"][1]),
        "--center_z",
        str(conf["qvina2_center"][2]),
        "--size_x",
        str(conf["qvina2_box_size"][0]),
        "--size_y",
        str(conf["qvina2_box_size"][1]),
        "--size_z",
        str(conf["qvina2_box_size"][2]),
        "--cpu",
        str(conf["qvina2_cpus"]),
        "--exhaustiveness",
        str(conf["qvina2_exhaustiveness"]),
        "--num_modes",
        str(conf["qvina2_num_modes"]),
        "--energy_range",
        str(conf["qvina2_energy_range"]),
        "--out",
        output_path,
    ]

    if conf.get("qvina2_seed") is not None:
        # Give every generated molecule a reproducible but distinct search.
        command.extend(["--seed", str(int(conf["qvina2_seed"]) + int(conf["gid"]))])
    return command


def read_best_affinity(output_path):
    """Read the first (best-ranked) affinity from a Vina-format PDBQT file."""
    with open(output_path, "r", encoding="utf-8", errors="replace") as handle:
        match = _VINA_RESULT_RE.search(handle.read())
    if match is None:
        raise ValueError(f"No 'REMARK VINA RESULT' score found in {output_path}")
    return float(match.group(1))


def _prepare_qvina2_job(mol, conf):
    """Prepare one ligand serially; return a job for the docking-only pool."""
    pose_dir = os.path.join(conf["output_dir"], "3D_pose")
    os.makedirs(pose_dir, exist_ok=True)
    output_ligand_path = os.path.join(
        pose_dir, f"mol_{conf['gid']}_qvina2_out.pdbqt"
    )
    temp_dir = tempfile.TemporaryDirectory(prefix="chemts_qvina2_")
    try:
        ligand_path = os.path.join(temp_dir.name, "ligand.pdbqt")
        ligand = Chem.AddHs(mol)
        embed_seed = int(conf.get("ligand_embed_seed", 61453)) + int(conf["gid"])
        embed_status = AllChem.EmbedMolecule(ligand, randomSeed=embed_seed)
        if embed_status != 0:
            print(f"QVina2 ligand embedding failed: {Chem.MolToSmiles(mol)}")
            temp_dir.cleanup()
            return None

        ligand_conf = ligand.GetConformer(-1)
        centroid = list(rdMolTransforms.ComputeCentroid(ligand_conf))
        translation = [conf["qvina2_center"][i] - centroid[i] for i in range(3)]
        for atom_index, position in enumerate(ligand_conf.GetPositions()):
            ligand_conf.SetAtomPosition(
                atom_index,
                Point3D(
                    position[0] + translation[0],
                    position[1] + translation[1],
                    position[2] + translation[2],
                ),
            )

        preparation = MoleculePreparation()
        preparation.prepare(ligand)
        preparation.write_pdbqt_file(ligand_path)
        return {
            "command": build_qvina2_command(conf, ligand_path, output_ligand_path),
            "conf": conf,
            "output_path": output_ligand_path,
            "smiles": Chem.MolToSmiles(mol),
            "temp_dir": temp_dir,
        }
    except Exception:
        temp_dir.cleanup()
        raise


def _run_qvina2_job(job):
    """Run only the external QVina2 process; safe for the 12-thread pool."""
    if job is None:
        return None
    conf = job["conf"]
    try:
        completed = subprocess.run(
            job["command"],
            check=True,
            capture_output=not conf.get("debug", False),
            text=True,
            timeout=conf.get("qvina2_timeout_seconds"),
        )
        if conf.get("debug", False) and completed.stdout:
            print(completed.stdout)
        return read_best_affinity(job["output_path"])
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        print(f"QVina2 failed for SMILES: {job['smiles']}")
        print(error)
        return None


class QVina2Reward(Reward):
    @staticmethod
    def get_objective_functions(conf):
        def QVina2Score(mol):
            job = _prepare_qvina2_job(mol, conf)
            try:
                return _run_qvina2_job(job)
            finally:
                if job is not None:
                    job["temp_dir"].cleanup()

        return [QVina2Score]

    @staticmethod
    def get_batch_objective_functions():
        def QVina2Score(mols, confs):
            # Preparation is intentionally serial.  Only calls to the external
            # QVina2 executable are submitted to the docking thread pool.
            jobs = [_prepare_qvina2_job(mol, conf) for mol, conf in zip(mols, confs)]
            max_workers = int(confs[0].get("qvina2_parallel_jobs", 12)) if confs else 1
            try:
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    return list(executor.map(_run_qvina2_job, jobs))
            finally:
                for job in jobs:
                    if job is not None:
                        job["temp_dir"].cleanup()

        return [QVina2Score]

    @staticmethod
    def calc_reward_from_objective_values(values, conf, smiles=""):
        affinity = values[0]
        if affinity is None:
            return -1

        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumHeavyAtoms() == 0:
            return -1

        heavy_atom_count = mol.GetNumHeavyAtoms()
        score_difference = affinity - conf["qvina2_base_score"]
        ligand_efficiency = affinity / heavy_atom_count
        size_compensation = 1 / (1 + np.exp(-(heavy_atom_count - 20) / 3))
        compensated_le = (
            ligand_efficiency * (1 + size_compensation) - conf["qvina2_base_per"]
        )

        docking_reward = (
            -score_difference * 0.1 / (1 + abs(score_difference) * 0.1)
        )
        le_reward = -compensated_le / (0.3 + abs(compensated_le))
        docking_weight = conf["reward_harmonic_parameter"]
        return docking_reward * docking_weight + le_reward * (1 - docking_weight)
