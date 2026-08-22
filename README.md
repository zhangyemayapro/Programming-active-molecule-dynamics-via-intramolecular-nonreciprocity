# Equilibrium simulation code for nonreciprocal active molecules

This folder contains the minimal code needed to initialize and run the
equilibrium/production simulations used for the active-molecule model.

## Contents

- `scripts/singlemolecular_initialize.py`: create signac jobs and write
  `initial.gsd` files for selected molecular sequences.
- `scripts/project.py`: signac-flow entry point exposing `equilibrium_op`.
- `scripts/equilibrium.py`: runs Brownian dynamics with bonded interactions,
  WCA repulsion, and nonreciprocal Vicsek-type propulsion.
- `scripts/nonReciVicsek.py`: custom HOOMD force for nonreciprocal orientation
  coupling and active propulsion.
- `scripts/action_with_loggables.py`: logs the orientation angles to GSD files.
- `scripts/utils/combine_snapshots.py`: helper used by the initialization script.

## Requirements

The scripts were developed with Python and HOOMD-blue 4. They require:

- `hoomd`
- `gsd`
- `signac`
- `signac-flow`
- `numpy`
- `scipy`
- `numba`
- `mpi4py`
- `psutil`

An example micromamba environment is provided in `environment.yml`.

## Basic usage

From this folder:

```bash
# 1. Create signac jobs and initial.gsd files.
python scripts/singlemolecular_initialize.py

# 2. Run the equilibrium/production operation for all eligible jobs.
python scripts/project.py run -o equilibrium_op

# 3. Or run one specific job.
python scripts/project.py run -o equilibrium_op -j <job_id>
```

Simulation parameters such as sequence, propulsion strength, rotational noise,
and nonreciprocal coupling are defined near the top of
`scripts/singlemolecular_initialize.py`.

The operation writes/continues `trajectory.gsd` in each signac job workspace.
If `trajectory.gsd` already exists, the simulation resumes from its last frame;
otherwise it starts from `initial.gsd`.
