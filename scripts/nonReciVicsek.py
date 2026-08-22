import hoomd
import numpy as np
import time
from scipy.sparse import csr_matrix
from scipy.sparse import coo_matrix
# from ccode import cpp_dtheta
from mpi4py import MPI
from numba import njit, prange
import scipy as sp
import timeit

@njit(parallel=False, fastmath=True)
def compute_local(theta_arr,local_deltaTheta,local_neighbors,local_weights):
    for k in range(local_neighbors.shape[0]):
        i = local_neighbors[k, 0]
        j = local_neighbors[k, 1]
        local_deltaTheta[i] += np.sin(theta_arr[j] - theta_arr[i]) * local_weights[k]
    return local_deltaTheta
    

class VicsekForce(hoomd.md.force.Custom):
    def __init__(self, simulation, rcut, F0, noise, 
                 dt, force_period, jMat, theta_arr, snapshot,
                 ):
        super().__init__(aniso=True)
        self.simulation = simulation
        self.set_para(rcut,F0, noise, dt,force_period, jMat)
        
        # print(rcut)
        self.set_particle_data(theta_arr, snapshot)
        self.get_rank()
        if rcut!=0.042:
            print("self.set_vicsekcell(rcut=rcut)")
            self.set_vicsekcell(rcut=rcut)

    def set_para(self, rcut,F0, noise, dt, force_period,jMat):
        param_dict = {}
        param_dict["rcut"] = rcut
        param_dict["F0"] = np.array(F0).reshape((-1,1))
        param_dict["noise"] = noise
        param_dict["dt"] = dt
        param_dict["force_period"] = force_period
        param_dict["jMat"] = np.array(jMat)
        self.param_dict = param_dict
        
    def get_rank(self):
        from mpi4py import MPI
        self.comm = MPI.COMM_WORLD
        
        self.rank = self.simulation.device.communicator.rank
        
    def set_particle_data(self, theta_arr, snapshot):
        self.theta_arr = theta_arr.flatten()
        self.force_arr = self.param_dict["F0"]*np.column_stack([np.cos(self.theta_arr),
                                                                np.sin(
                                                                    self.theta_arr),
                                                                np.zeros(self.theta_arr.shape)])
        self.force_arr=np.float32(self.force_arr)
        
        
        self.snapshot = snapshot
        neighbor_list0 = []
        
        # mask = np.array(snapshot.bonds.types)[snapshot.bonds.typeid]=="center-center"
        mask = snapshot.bonds.typeid==0
        
        mask_group=np.array(snapshot.bonds.group)[mask]
        bonds_n = len(mask_group)
        
        for i in range(bonds_n):
            neighbor_list0.append(list(mask_group[i]))
            neighbor_list0.append(list(mask_group[i][::-1]))
            
        self.neighbor_list0 = neighbor_list0
        
        # 因为最近运行的都是最近邻原子不变的rcut
        if self.param_dict["rcut"] ==0.042:
            Npar = self.snapshot.particles.N
            typeid = self.snapshot.particles.typeid
            
            neighbor_arr = np.array(neighbor_list0)
            
            if len(neighbor_arr)==0:
                i_arr = []
                j_arr = []
                jMatCsr = sp.sparse.csr_array(([], ([], [])), shape=(Npar, Npar))
            else:
                i_arr = neighbor_arr[:, 0].flatten()
                j_arr = neighbor_arr[:, 1].flatten()
                data = self.param_dict["jMat"][np.array(typeid)[i_arr], np.array(typeid)[j_arr]]
                jMatCsr = sp.sparse.csr_array(
                    (data, (i_arr, j_arr)), shape=(Npar, Npar))
            self.jMatCsr = jMatCsr
            self.i_arr=i_arr
            self.j_arr=j_arr
            
            # 为numba准备的
            weight_arr = np.zeros(len(neighbor_arr), dtype=np.float64)

            for k,pair in enumerate(neighbor_arr):
                i,j = pair[0],pair[1]
                weight_arr[k] =self.param_dict["jMat"][typeid[i], typeid[j]]
            
            self.weight_arr=weight_arr
            self.neighbor_arr=neighbor_arr

            
    def set_vicsekcell(self, rcut):
        # 妙用hoomd的cell减少计算量
        vicsekcell = hoomd.md.nlist.Cell(buffer=0.4)
        imagForce = hoomd.md.pair.Yukawa(nlist=vicsekcell)
        # imagForce = hoomd.md.pair.ForceShiftedLJ(nlist=vicsekcell)
        types = self.snapshot.particles.types
        for typei in types:
            for typej in types:
                imagForce.params[(typei, typei)] = dict(epsilon=0.0, kappa=1.0)
                imagForce.r_cut[(typei, typei)] = rcut

                imagForce.params[(typei, typej)] = dict(epsilon=0.0, kappa=1.0)
                imagForce.r_cut[(typei, typej)] = rcut

        self.simulation.operations.integrator.forces.append(imagForce)
        self.vicsekcell = vicsekcell
        self.imagForce = imagForce
    

    def updateDeltaThetaNumba(self):
       
        theta_arr=self.theta_arr
        neighbor_arr=self.neighbor_arr
        weight_arr=self.weight_arr
        
        
        rank = self.comm.Get_rank()
        size = self.comm.Get_size()
        
        N = theta_arr.shape[0]
        M = neighbor_arr.shape[0]
        
        local_M = M // size
        start = rank * local_M
        end = (rank + 1) * local_M if rank != size - 1 else M
        local_neighbors = neighbor_arr[start:end]
        local_weights = weight_arr[start:end]
        local_deltaTheta = np.zeros(N, dtype=np.float64)
        
        compute_local(theta_arr.flatten(),local_deltaTheta,local_neighbors,local_weights)
        
        global_deltaTheta = np.zeros_like(local_deltaTheta)
        self.comm.Allreduce(local_deltaTheta, global_deltaTheta, op=MPI.SUM)
        return global_deltaTheta
        
        
    def updateForceNumba(self):
        
        global_deltaTheta = self.updateDeltaThetaNumba()
        
        dt =  self.param_dict["dt"]
        noise = self.param_dict["noise"]
        F0 = self.param_dict["F0"][0]
        
        
        self.theta_arr += global_deltaTheta * dt
        self.theta_arr += np.random.normal(0, 1, self.theta_arr.shape) * np.sqrt(2 * noise * dt)       
        self.force_arr[:,0]= np.cos(self.theta_arr)*F0
        self.force_arr[:,1]= np.sin(self.theta_arr)*F0
        
    def updateForceOld(self):
        if self.rank==0:
            
            neighbor_list=self.neighbor_list0
            theta_arr = self.theta_arr
            # # 两个粒子被bond在一起，就不算vicsekcell的neighbour了
            # # 0.042是宇宙的答案,如果等于0.042，则只考虑bond粒子
            # if self.param_dict["rcut"] !=0.042:
            #     # print(f"neighbor_list.shape: {len(neighbor_list)}")
            #     with self.vicsekcell.cpu_local_nlist_arrays as arrays:
            #         nlist_iter = zip(arrays.head_list, arrays.n_neigh)
            #         for i, (head, nn) in  enumerate(nlist_iter):
            #             for j_idx in range(head, head + nn):
            #                 j = arrays.nlist[j_idx]
            #                 neighbor_list.append([i, j])
            #                 neighbor_list.append([j, i])    
            #     # 稀疏矩阵求法
            #     typeid = self.snapshot.particles.typeid
            #     Npar = self.snapshot.particles.N
            #     neighbor_arr = np.array(neighbor_list)
            #     i_arr = neighbor_arr[:, 0].flatten()
            #     j_arr = neighbor_arr[:, 1].flatten()
            #     data = self.param_dict["jMat"][np.array(typeid)[i_arr], np.array(typeid)[j_arr]]
            #     jMatCsr = sp.sparse.csr_array(
            #         (data, (i_arr, j_arr)), shape=(Npar, Npar))

            # 非互易相互作用
            # nonreciInter = np.array(neighbor_arr.shape[0])
            
            if self.param_dict["rcut"] ==0.042:
                i_arr =self.i_arr
                j_arr = self.j_arr
                jMatCsr = self.jMatCsr
                
            if len(neighbor_list) == 0:
                deltaTheta = 0
            else:
                
                Npar = self.snapshot.particles.N
                
                thetai_arr, thetaj_arr = theta_arr[i_arr].flatten(), theta_arr[j_arr].flatten()
                deltaThetaCsr = sp.sparse.csr_array(
                    (thetaj_arr-thetai_arr, (i_arr, j_arr)), shape=(Npar, Npar))
                deltaTheta = (jMatCsr*np.sin(deltaThetaCsr)
                                ).sum(axis=1).flatten()
                # print(deltaTheta.shape)

                # # 循环求法
                # deltaTheta = np.zeros(theta_arr.shape)
                # for pair_num, pair in enumerate(neighbor_arr):
                #     i, j = pair[0], pair[1]
                #     deltaTheta[i] += self.param_dict["jMat"][typeid[i], typeid[j]] * \
                #         (np.sin(theta_arr[j]-theta_arr[i]))   
                
                
                #c++ 求法
                
                
                # deltaTheta = cpp_dtheta.calculate_deltaTheta(theta_arr.flatten(), neighbor_arr, typeid, self.param_dict["jMat"])
                # deltaTheta=deltaTheta.reshape((-1,1))
                
                # print(f"deltaTheta.shape,theta_arr.shape :{deltaTheta.shape},{theta_arr.shape}")

                
                theta_arr += deltaTheta*self.param_dict["dt"]
                # 更新热扰动,normal为正态分布
                theta_arr += (np.random.normal(0, 1, theta_arr.shape))*(
                    2*self.param_dict["noise"]*self.param_dict["dt"])**0.5
                
                # self.theta_arr = theta_arr
                
        self.comm.Bcast(self.theta_arr, root=0)
        self.force_arr = self.param_dict["F0"]*np.column_stack([np.cos(self.theta_arr),
                                                                np.sin(
                                                                    self.theta_arr),
                                                                np.zeros(self.theta_arr.shape)])
        
    def updateForce(self):
        if self.rank==0:
            neighbor_list=self.neighbor_list0
            theta_arr = self.theta_arr
            if self.param_dict["rcut"] ==0.042:
                i_arr =self.i_arr
                j_arr = self.j_arr
                jMatCsr = self.jMatCsr
                
            if len(neighbor_list) == 0:
                deltaTheta = 0
            else:
                Npar = self.snapshot.particles.N
                
                thetai_arr, thetaj_arr = theta_arr[i_arr].flatten(), theta_arr[j_arr].flatten()
                deltaThetaCsr = sp.sparse.csr_array(
                    (thetaj_arr-thetai_arr, (i_arr, j_arr)), shape=(Npar, Npar))
                deltaTheta = (jMatCsr*np.sin(deltaThetaCsr)
                                ).sum(axis=1).flatten()
                
                
                theta_arr += deltaTheta*self.param_dict["dt"]*self.param_dict["force_period"]
                # 更新热扰动,normal为正态分布
                
            if self.param_dict["noise"] !=0:
                theta_arr += (np.random.normal(0, 1, theta_arr.shape))*(
                    2*self.param_dict["noise"]*self.param_dict["dt"]*self.param_dict["force_period"])**0.5
                
        self.comm.Bcast(self.theta_arr, root=0)
        self.force_arr = self.param_dict["F0"]*np.column_stack([np.cos(self.theta_arr),
                                                                np.sin(self.theta_arr),
                                                                np.zeros(self.theta_arr.shape)])
        
    def set_forces(self, timestep):
        if timestep % self.param_dict["force_period"] == 0:
            self.updateForce()
            
        # if timestep % 100 == 0:
        #     print(self.theta_arr[:6],flush=True)
            
        with self.cpu_local_force_arrays as arrays:
            with self.simulation.state.cpu_local_snapshot as snapshot:
                self.rtag = snapshot.particles.rtag
                self.rank_N = snapshot.particles.position.shape[0]

                full_rtag = np.column_stack(
                    [np.arange(0, self.rtag.shape[0]), self.rtag])
                full_rtag = full_rtag[full_rtag[:, 1].argsort()]
                arrays.force[:] = self.force_arr[full_rtag[:self.rank_N, 0]]
        return 0


    def set_forcesOld(self, timestep):
        
        # n=100
        # t = timeit.timeit(lambda: self.updateForceNumba(), number=n)/n
        # print(f"time={t*1000:.5f}ms")
        
        start =time.time()
        # self.updateForceNumba()
        self.updateForce()
        end1 =time.time()
        
        with self.cpu_local_force_arrays as arrays:
            with self.simulation.state.cpu_local_snapshot as snapshot:
                self.rtag = snapshot.particles.rtag
                self.rank_N = snapshot.particles.position.shape[0]

                full_rtag = np.column_stack(
                    [np.arange(0, self.rtag.shape[0]), self.rtag])
                full_rtag = full_rtag[full_rtag[:, 1].argsort()]
                arrays.force[:] = self.force_arr[full_rtag[:self.rank_N, 0]]
        end2=time.time()
        # if self.simulation.timestep %1000 ==0:
        
        #     print(f"updateForce time:{end1-start},set_forces time:{end2-end1}",flush=True)
        #     # print(f"timestep:{timestep} tps:{self.simulation.tps}",flush=True)
        #     # print(self.rank,self.force_arr[0],flush=True)
        #     pass
        return 0
    
