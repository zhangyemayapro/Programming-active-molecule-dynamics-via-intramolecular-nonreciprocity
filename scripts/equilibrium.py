import traceback

import numpy as np
import gsd.hoomd
import hoomd
import ctypes


def equilibrium_func(job,run_till_step):
    job.doc.Exception = 0
    # Define initial setup
    cpu = hoomd.device.CPU()
    simulation = hoomd.Simulation(device=cpu, seed=1)
    if job.isfile("trajectory.gsd"):
        frames = gsd.hoomd.open("trajectory.gsd")
        print(len(frames))
        if len(frames) ==0:
            filename= "initial.gsd"
        else:
            filename= "trajectory.gsd"
    elif job.isfile("initial.gsd"):
        filename= "initial.gsd"
    else:
        raise FileNotFoundError(
            f"Job {job.id} has neither trajectory.gsd nor initial.gsd. "
            "Run scripts/singlemolecular_initialize.py first."
        )
        
    simulation.create_state_from_gsd(filename, frame=-1)    
    frames = gsd.hoomd.open(filename)

    snapshot = frames[-1]
    print(f"initial from {filename} time_step={simulation.timestep}", flush=True)
    
    integrator = hoomd.md.Integrator(dt=job.sp.dt, integrate_rotational_dof=True)

    # Define plane constraint for Brownian motion
    plane = hoomd.md.manifold.Plane()

    # Brownian rattle method setup
    brownian_rattle = hoomd.md.methods.rattle.Brownian(
        filter=hoomd.filter.Type(["red", "blue", "yellow"]),
        kT=job.sp.kT,
        manifold_constraint=plane,
        default_gamma=1.0,
        default_gamma_r=(1.0, 1.0, 1.0)
    )

    integrator.methods.append(brownian_rattle)
    simulation.operations.integrator = integrator

    # Remove ParticleSorter operation
    for operation in simulation.operations:
        if isinstance(operation, hoomd.tune.ParticleSorter):
            simulation.operations.remove(operation)

    # Harmonic bond force setup
    
    harmonic = hoomd.md.bond.Harmonic()
    if "bond_param" in job.sp:
        
        bond_param=job.sp.bond_param
        print(bond_param)
        harmonic.params['bond'] = dict(k=bond_param["k"], r0=bond_param["r0"])
    else:
        harmonic.params['bond'] = dict(k=20, r0=1)
    integrator.forces.append(harmonic)

    # Non-reciprocal force setup
    F0_arr = np.zeros(snapshot.particles.N)
    F0_arr[snapshot.particles.typeid == 0] = job.sp.F0
    F0_arr[snapshot.particles.typeid == 1] = job.sp.F0

    # Define the interaction matrix and Vicsek force
    import nonReciVicsek
    jMat = job.sp.jMat
    theta_arr = snapshot.log["action_with_loggables/ActionWithLoggables/theta"]
    
    nonreci_f = nonReciVicsek.VicsekForce(
        simulation=simulation,
        rcut=job.sp.rcut,
        F0=F0_arr,
        noise=job.sp.D_rotation,
        dt=integrator.dt,
        force_period=job.sp.force_period,
        jMat=jMat,
        theta_arr=theta_arr,
        snapshot=snapshot
    )

    integrator.forces.append(nonreci_f)
    
    # Hard repulsive force setup using shifted Lennard-Jones potential
    types = snapshot.particles.types
    cell = hoomd.md.nlist.Cell(buffer=0.4)
    slj = hoomd.md.pair.ForceShiftedLJ(nlist=cell, default_r_cut=2**(1/6))

    for typei in types:
        for typej in types:
            slj.params[(typei, typei)] = dict(epsilon=job.sp.slj_param["epsilon"], sigma=job.sp.slj_param["sigma"])
            slj.params[(typei, typej)] = dict(epsilon=job.sp.slj_param["epsilon"], sigma=job.sp.slj_param["sigma"])

    integrator.forces.append(slj)
    # from utils import resize_box
    # final_box=job.sp.box
    # if final_box[0]!=snapshot.configuration.box[0] or final_box[1]!=snapshot.configuration.box[1]:
    #     resize_box.resize_box_func(sim=simulation, final_box=final_box, period=100, t_ramp=10000, print_period=2000)

    import action_with_loggables        
    save_filename = "trajectory.gsd"
    log_period = job.sp.log_period
    
    logger = hoomd.logging.Logger()
    action = action_with_loggables.ActionWithLoggables(nonreci_f=nonreci_f)
    logger += action
    gsd_writer = hoomd.write.GSD(
        filename=save_filename,
        trigger=hoomd.trigger.Periodic(log_period),
        mode='ab',
        filter=hoomd.filter.All(),
    )
    gsd_writer.logger = logger
    simulation.operations.writers.append(gsd_writer)
    
    
    # simulation.run(10000)
    
    # Run the simulation
    try:
        for i in range(0,1000000):
            
            
            simulation.run(1000)
            libc = ctypes.CDLL("libc.so.6")
            cpu_id = libc.sched_getcpu()
            
            print(f"rank{nonreci_f.rank},当前运行在 CPU 核心: {cpu_id},timestep={simulation.timestep},tps={simulation.tps}",flush=True)
            job.doc.cpu_id = cpu_id
            
            job.doc.tps = simulation.tps
            job.doc.timestep =simulation.timestep
            
            
            if i % 1000==0:
                gsd_writer.flush()
            if simulation.timestep>run_till_step:
                return
            
    except Exception as e:
        
        print(e)
        if "no longer" in str(e):
            job.doc.Exception = 1
        else:
            job.doc.Exception = str(e)
            
        print("Simulation has flushed", flush=True)
        print(f"simulation.timestep={simulation.timestep}", flush=True)
        traceback.print_exc()
        gsd_writer.flush()
