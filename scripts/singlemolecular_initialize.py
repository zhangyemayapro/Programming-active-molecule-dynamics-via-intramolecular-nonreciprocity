"""Create signac jobs and initial.gsd files for four-particle molecules.

This is the script version of ``重构-singlemolecular-初始化.ipynb``. All scan
parameters are written directly below so the file can be edited like a notebook.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import psutil
import signac


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
PROJECT = signac.get_project(str(REPO_ROOT))


# ===== Directly edit parameters here =====
CELLNAME = "line"
SIMULATIONTYPE = "测试四粒子单分子jba"

# Four-particle binary codes after removing left-right reversal duplicates.
# 0001 and 1000 are the same chain read in opposite directions.
# 0000 and 1111 are both homogeneous molecules, so only 0000 is kept.
OK_LIST = [
    [0,0],
    [0,1]
    # [0, 0, 0, 0],  # 1111 is equivalent for a homogeneous molecule.
    # [0, 0, 0, 1],  # reverse duplicate: 1000
    # [0, 0, 1, 0],  # reverse duplicate: 0100
    # [0, 0, 1, 1],  # reverse duplicate: 1100
    # [0, 1, 0, 1],  # reverse duplicate: 1010
    # [0, 1, 1, 0],
    # [0, 1, 1, 1],  # reverse duplicate: 1110
    # [1, 0, 0, 1],
    # [1, 0, 1, 1],  # reverse duplicate: 1101
]

PHI_E = 0.01
RCUT = 0.042
KT = 1e-3
D_ROTATION_LIST = [0,1e-3]
F0_LIST = [1.0]
JBA_LIST = [-1.0]
RANDOM_SEED = 1

delta_t = 1e-4
FORCE_PERIOD = 1
HARMONIC_K = 20
SLJ_EPSILON = 0.3
SQUARE_N = 10
LOG_PERIOD = int(0.1 / delta_t)

# "random" follows the notebook's default random orientations.
# "seed_first_three" keeps the notebook's manual perturbations for the first
# three molecular copies and leaves the rest random.
THETA_MODE = "random"

# Set this True to regenerate initial.gsd for existing statepoints.
OVERWRITE_EXISTING = False
# Set this True to print statepoints without creating/running jobs.
DRY_RUN = False


def make_line_snapshot(sequence: list[int], bonded: bool = True):
    import gsd.hoomd

    snap = gsd.hoomd.Frame()
    snap.particles.N = len(sequence)
    snap.particles.typeid = np.array(sequence, dtype="uint32")
    position = np.zeros((snap.particles.N, 3))
    position[:, 0] = np.arange(snap.particles.N)
    snap.particles.position = position

    snap.bonds.group = [[i, i + 1] for i in range(snap.particles.N - 1)] if bonded else []
    snap.bonds.N = len(snap.bonds.group)
    snap.bonds.types = ["bond"]
    snap.bonds.typeid = [0] * snap.bonds.N

    snap.particles.types = ["red", "blue", "yellow", "black"]
    snap.particles.type_shapes = [
        {"type": "Disc", "diameter": 1},
        {"type": "Disc", "diameter": 1},
        {"type": "Disc", "diameter": 1},
        {"type": "Disc", "diameter": 1},
    ]
    return snap


def make_cell_snapshot(sequence: list[int], cellname: str):
    if cellname == "line":
        cellsnap, returned_name = make_line_snapshot(sequence, bonded=True), "line"
    elif cellname == "3single":
        cellsnap, returned_name = make_line_snapshot(sequence, bonded=False), "3single"
    else:
        raise ValueError(f"Unsupported cellname: {cellname}")

    if returned_name != cellname:
        raise ValueError(f"Requested cellname={cellname}, got {returned_name}.")
    if len(cellsnap.particles.typeid) != len(sequence):
        raise ValueError(f"Snapshot length does not match sequence: {sequence}.")
    return cellsnap


def build_lattice_snapshot(cellsnap, phi_e: float, square_n: int):
    from utils import combine_snapshots

    cell_n = cellsnap.particles.N
    total_n = square_n * square_n * cell_n
    final_l = round((total_n / phi_e) ** 0.5, 1)

    x_grid = np.linspace(-final_l / 2 + 3, final_l / 2 - 3, square_n)
    y_grid = np.linspace(-final_l / 2 + 3, final_l / 2 - 3, square_n)
    snapshot_shift_list = [[cellsnap, [x, y, 0]] for x in x_grid for y in y_grid]

    ini_snapshot = combine_snapshots.combine_snapshots_func(snapshot_shift_list)
    ini_snapshot.configuration.box = [final_l, final_l, 0, 0, 0, 0]
    return ini_snapshot, final_l


def make_statepoint(
    *,
    cellsnap,
    ini_snapshot,
    final_l: float,
    f0: float,
    d_rotation: float,
    jba: float,
) -> dict:
    return {
        "cellname": CELLNAME,
        "N": int(cellsnap.particles.N),
        "typeid": [int(value) for value in cellsnap.particles.typeid],
        "bonds_group": [list(map(int, bond)) for bond in cellsnap.bonds.group],
        "total_N": int(ini_snapshot.particles.N),
        "kT": float(KT),
        "rcut": float(RCUT),
        "F0": float(f0),
        "D_rotation": float(d_rotation),
        "dt": float(delta_t),
        "force_period": int(FORCE_PERIOD),
        "jMat": [[1, 1, 0, 0], [float(jba), 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
        "Jba": float(jba),
        "log_period": int(LOG_PERIOD),
        "phi_E": float(PHI_E),
        "box": [final_l, final_l, 0, 0, 0, 0],
        "random_seed": int(RANDOM_SEED),
        "bond_param": {"type": "harmonic", "r0": 1, "k": float(HARMONIC_K)},
        "slj_param": {"epsilon": float(SLJ_EPSILON), "sigma": 1},
        "slj_type": "change",
        "simulationtype": SIMULATIONTYPE,
    }


def make_initial_theta(snapshot, sequence_len: int):
    rng = np.random.default_rng(seed=RANDOM_SEED)
    theta_arr = rng.random((snapshot.particles.N, 1)) * 2 * np.pi

    if THETA_MODE == "random":
        return {"type": "random", "theta_arr": None}
    if THETA_MODE != "seed_first_three":
        raise ValueError(f"Unknown THETA_MODE: {THETA_MODE}")

    templates = [
        np.array([np.pi - 0.1, np.pi, 2 * np.pi + 0.1]),
        np.array([np.pi - 0.5, np.pi, 2 * np.pi + 0.5]),
        np.array([np.pi - 1.0, np.pi, 2 * np.pi + 1.0]),
    ]
    for copy_index, template in enumerate(templates):
        start = copy_index * sequence_len
        stop = start + min(sequence_len, len(template))
        if stop <= snapshot.particles.N:
            theta_arr[start:stop] = template[: stop - start, None]

    return {"type": "set_afew_par", "theta_arr": theta_arr}


def initial_func(job, ini_snapshot, ini_theta_para=None):
    import action_with_loggables
    import hoomd
    import nonReciVicsek

    if ini_theta_para is None:
        ini_theta_para = {"type": "random", "theta_arr": None}

    job.doc.Exception = 0
    cpu = hoomd.device.CPU()
    simulation = hoomd.Simulation(device=cpu, seed=1)

    for operation in simulation.operations:
        if isinstance(operation, hoomd.tune.ParticleSorter):
            simulation.operations.remove(operation)

    simulation.create_state_from_snapshot(ini_snapshot)

    integrator = hoomd.md.Integrator(dt=job.sp.dt, integrate_rotational_dof=True)
    simulation.operations.integrator = integrator

    plane = hoomd.md.manifold.Plane()
    brownian_rattle = hoomd.md.methods.rattle.Brownian(
        filter=hoomd.filter.Type(["red", "blue", "yellow"]),
        kT=job.sp.kT,
        manifold_constraint=plane,
        default_gamma=1.0,
        default_gamma_r=(1.0, 1.0, 1.0),
    )
    integrator.methods.append(brownian_rattle)

    harmonic = hoomd.md.bond.Harmonic()
    harmonic.params["bond"] = dict(k=job.sp.bond_param["k"], r0=job.sp.bond_param["r0"])
    integrator.forces.append(harmonic)

    types = ini_snapshot.particles.types
    cell = hoomd.md.nlist.Cell(buffer=0.2)
    slj = hoomd.md.pair.ForceShiftedLJ(nlist=cell, default_r_cut=2 ** (1 / 6))
    for typei in types:
        for typej in types:
            slj.params[(typei, typej)] = dict(
                epsilon=job.sp.slj_param["epsilon"],
                sigma=job.sp.slj_param["sigma"],
            )
    integrator.forces.append(slj)

    f0_arr = np.zeros(ini_snapshot.particles.N)
    f0_arr[ini_snapshot.particles.typeid == 0] = job.sp.F0
    f0_arr[ini_snapshot.particles.typeid == 1] = job.sp.F0

    rng = np.random.default_rng(seed=job.sp.random_seed)
    if ini_theta_para["type"] == "random" and ini_theta_para["theta_arr"] is None:
        theta_arr = rng.random((ini_snapshot.particles.N, 1)) * 2 * np.pi
    elif ini_theta_para["type"] == "set_afew_par":
        theta_arr = ini_theta_para["theta_arr"]
    else:
        raise ValueError(f"Unknown initial theta parameters: {ini_theta_para}")

    nonreci_f = nonReciVicsek.VicsekForce(
        simulation=simulation,
        rcut=job.sp.rcut,
        F0=f0_arr,
        noise=job.sp.D_rotation,
        dt=integrator.dt,
        force_period=job.sp.force_period,
        jMat=np.array(job.sp.jMat),
        theta_arr=theta_arr,
        snapshot=ini_snapshot,
    )
    integrator.forces.append(nonreci_f)

    logger = hoomd.logging.Logger()
    action = action_with_loggables.ActionWithLoggables(nonreci_f=nonreci_f)
    logger += action

    gsd_writer = hoomd.write.GSD(
        filename="initial.gsd",
        trigger=hoomd.trigger.On(simulation.timestep + 1),
        mode="wb",
        filter=hoomd.filter.All(),
    )
    gsd_writer.logger = logger
    simulation.operations.writers.append(gsd_writer)

    simulation.run(100)
    job.doc.tps = simulation.tps
    job.doc.timestep = simulation.timestep
    gsd_writer.flush()

    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    job.doc.memory = mem_info.rss / (1024**3)
    print(f"RSS memory: {mem_info.rss / (1024**2):.2f} MB")
    print("simulation.tps:", simulation.tps)
    return nonreci_f


def main():
    for d_rotation in D_ROTATION_LIST:
        for f0 in F0_LIST:
            for jba in JBA_LIST:
                for sequence in OK_LIST:
                    cellsnap = make_cell_snapshot(sequence, CELLNAME)
                    ini_snapshot, final_l = build_lattice_snapshot(cellsnap, PHI_E, SQUARE_N)
                    statepoint = make_statepoint(
                        cellsnap=cellsnap,
                        ini_snapshot=ini_snapshot,
                        final_l=final_l,
                        f0=f0,
                        d_rotation=d_rotation,
                        jba=float(jba),
                    )

                    if DRY_RUN:
                        print(statepoint)
                        continue

                    existing_jobs = list(PROJECT.find_jobs(statepoint))
                    if existing_jobs:
                        job = existing_jobs[0]
                        print(f"found existing job: {job.id} sequence={sequence} Jba={jba}")
                        if not OVERWRITE_EXISTING:
                            continue
                    else:
                        job = PROJECT.open_job(statepoint)
                        print(f"creating job: sequence={sequence} Jba={jba}")
                        job.init()

                    theta_para = make_initial_theta(
                        ini_snapshot,
                        sequence_len=len(sequence),
                    )
                    with job:
                        initial_func(job=job, ini_snapshot=ini_snapshot, ini_theta_para=theta_para)
                    print(job)


if __name__ == "__main__":
    main()
