import numpy as np
import gsd.hoomd

def combine_snapshots_func(snapshot_shift_list):
    """合并多个 GSD snapshot 并应用位置偏移"""
    combined_snapshot = gsd.hoomd.Frame()

    # 合并粒子信息
    combined_typeid = []
    combined_position = []
    total_N = 0

    for snapshot, shift in snapshot_shift_list:
        combined_typeid.extend(snapshot.particles.typeid)
        combined_position.extend(snapshot.particles.position + shift)
        total_N += snapshot.particles.N

    combined_snapshot.particles.N = total_N
    combined_snapshot.particles.typeid = np.array(combined_typeid, dtype="uint32")
    combined_snapshot.particles.position = np.array(combined_position)

    # 合并键信息
    combined_bonds_group = []
    combined_bonds_typeid = []
    bond_offset = 0

    for snapshot, _ in snapshot_shift_list:
        if snapshot.bonds.N > 0:    
            combined_bonds_group.extend(
                [[bond[0] + bond_offset, bond[1] + bond_offset] for bond in snapshot.bonds.group]
            )
            combined_bonds_typeid.extend(snapshot.bonds.typeid)
            
        bond_offset += snapshot.particles.N

    combined_snapshot.bonds.group = combined_bonds_group
    combined_snapshot.bonds.N = len(combined_bonds_group)
    combined_snapshot.bonds.types = snapshot_shift_list[0][0].bonds.types  # 假设类型相同
    combined_snapshot.bonds.typeid = np.array(combined_bonds_typeid, dtype="uint32")
    
    combined_snapshot.particles.types = snapshot_shift_list[0][0].particles.types
    combined_snapshot.particles.type_shapes =snapshot_shift_list[0][0].particles.type_shapes
    
    
    # ✅ 合并 angle
    combined_angles_group = []
    combined_angles_typeid = []
    angle_offset = 0

    for snapshot, _ in snapshot_shift_list:
        if snapshot.angles.N > 0:
            combined_angles_group.extend(
                [[i + angle_offset, j + angle_offset, k + angle_offset] for i, j, k in snapshot.angles.group]
            )
            combined_angles_typeid.extend(snapshot.angles.typeid)
        angle_offset += snapshot.particles.N

    combined_snapshot.angles.group = combined_angles_group
    combined_snapshot.angles.N = len(combined_angles_group)
    combined_snapshot.angles.types = snapshot_shift_list[0][0].angles.types
    combined_snapshot.angles.typeid = np.array(combined_angles_typeid, dtype="uint32")
    
    return combined_snapshot
