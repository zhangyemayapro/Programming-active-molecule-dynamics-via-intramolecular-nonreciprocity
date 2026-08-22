"""
使用方法
save_filename="trajectory.gsd"
log_period=10
logger = hoomd.logging.Logger()

action = action_with_loggables.ActionWithLoggables(simulation=simulation)
logger += action

gsd_writer = hoomd.write.GSD(
    filename=save_filename,
    trigger=hoomd.trigger.Periodic(log_period),
    mode='wb',
    filter=hoomd.filter.All(),
)
gsd_writer.logger = logger
simulation.operations.writers.append(gsd_writer)
"""


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May  9 01:21:34 2022

@author: zhangye
"""

import numpy as np
import math
import hoomd


class ActionWithLoggables(hoomd.custom.Action):
    def __init__(self, nonreci_f):
        self.nonreci_f = nonreci_f

    @hoomd.logging.log(category='scalar')
    def dt(self):
        return self.nonreci_f.param_dict["dt"]
    
    @hoomd.logging.log(category='sequence')
    def theta(self):
        return self.nonreci_f.theta_arr

    def act(self, timestep):
        pass
