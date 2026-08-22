"""Signac-flow entry point for equilibrium simulations.

This trimmed project file only exposes the initialization-independent
equilibrium operation used to continue a job from ``initial.gsd`` or an existing
``trajectory.gsd``.
"""

from __future__ import annotations

import gsd.hoomd
from flow import FlowProject

import equilibrium


RUN_TILL_STEP = int(15e7)


class Project(FlowProject):
    pass


@Project.operation(with_job=True, directives={"nranks": 8, "memory": "4g"})
def equilibrium_op(job):
    """Run the active-molecule equilibrium/production trajectory."""
    print(f"equilibrium_op of {job.id}", flush=True)
    equilibrium.equilibrium_func(job, run_till_step=RUN_TILL_STEP)


@Project.operation(with_job=True, directives={"nranks": 1, "memory": "1g"})
def get_traj_len(job):
    """Record the current number of frames in trajectory.gsd."""
    with job:
        traj = gsd.hoomd.open(name="trajectory.gsd", mode="r")
        job.doc.traj_len = len(traj)


if __name__ == "__main__":
    Project().main()
