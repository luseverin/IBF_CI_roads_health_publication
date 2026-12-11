#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun 28 11:55:57 2022

@author: evelynm
---
Parallel calculation per hazard via impact cascade to saving results.

"""

import numpy as np

from climada.entity.impact_funcs import ImpactFunc, ImpactFuncSet

# =============================================================================
# Impact Class Defs
# =============================================================================

## Impact functions
class ImpFuncsThreshCI():
    """Class gathering different impact functions and thresholds for different CI types."""

    def __init__(self, haz_type, ci_types):
        self.tag = haz_type
        self.ci_types = ci_types
        self.impf_base_set = self.make_base_impfSet()

        #set up default impfset
        self.road_impf = self.step_impf_05m()
        self.people_impf = self.step_impf_05m()
        self.healthcare_impf = self.step_impf_05m()
        self.make_impfSet()
        #default values thresh
        self.road_thresh = 200 #if impact equals or above X m, entire road is considered as disrupted
                        #need to be consistent with the resolution of disaggregation
        self.healthcare_thresh = 0.4
        self.people_thresh = np.inf


    def step_impf_05m(self):
        step_impf = ImpactFunc()
        step_impf.id = 1
        step_impf.haz_type = self.tag
        step_impf.name = 'Step function flood'
        step_impf.intensity_unit = ''
        step_impf.intensity = np.array([0, 0.495,0.4955, 0.5, 1, 10])
        step_impf.mdd =       np.array([0, 0, 0, 1,1,1])
        step_impf.paa =       np.sort(np.linspace(1, 1, num=6))
        step_impf.check()
        return step_impf

    def step_impf_1m(self):
        step_impf = ImpactFunc()
        step_impf.id = 2
        step_impf.haz_type = self.tag
        step_impf.name = 'Step function flood'
        step_impf.intensity_unit = ''
        step_impf.intensity = np.array([0, 0.95,0.955, 1, 10])
        step_impf.mdd =       np.array([0, 0, 0, 1,1])
        step_impf.paa =       np.sort(np.linspace(1, 1, num=5))
        step_impf.check()
        return step_impf

    def step_impf_2m(self):
        step_impf = ImpactFunc()
        step_impf.id = 3
        step_impf.haz_type = self.tag
        step_impf.name = 'Step function flood'
        step_impf.intensity_unit = ''
        step_impf.intensity = np.array([0, 1.95,1.955, 2, 10])
        step_impf.mdd =       np.array([0, 0, 0, 1,1])
        step_impf.paa =       np.sort(np.linspace(1, 1, num=5))
        step_impf.check()
        return step_impf

    def impf_hc_lv1_struct(self):
        impf_hc_lv1 = ImpactFunc()
        impf_hc_lv1.id = 4
        impf_hc_lv1.haz_type = self.tag
        impf_hc_lv1.name = 'Healthcare level 1 flood' # from Deltares report in Mozambique
        impf_hc_lv1.intensity_unit = 'm'
        impf_hc_lv1.intensity = np.array([0, 0.7, 1.2, 2.5, 3.5, 4.5, 4.7,6])
        impf_hc_lv1.mdd =       np.array([0, 0.3, 0.45, 0.65, 0.75, 0.8, 0.81, 0.81])
        impf_hc_lv1.paa =       np.sort(np.linspace(1, 1, num=8))
        impf_hc_lv1.check()
        return impf_hc_lv1


    def no_impf(self):
        no_impf = ImpactFunc()
        no_impf.id = 5
        no_impf.haz_type = self.tag
        no_impf.name = 'No impact function flood'
        no_impf.intensity_unit = ''
        no_impf.intensity = np.array([0, 1, 10])
        no_impf.mdd =       np.array([0, 0, 0])
        no_impf.paa =       np.sort(np.linspace(1, 1, num=3))
        no_impf.check()
        return no_impf

    def make_base_impfSet(self):
        impfset = ImpactFuncSet()
        impfset.append(self.step_impf_05m())
        impfset.append(self.step_impf_1m())
        impfset.append(self.step_impf_2m())
        impfset.append(self.impf_hc_lv1_struct())
        impfset.append(self.no_impf())
        return impfset

    def make_impfSet(self):
        impfset = ImpactFuncSet()
        [impfset.append(self.getImpf(ci_type)) for ci_type in self.ci_types]
        self.impf_set = impfset

    def getThresh(self, ci_type=None):
        return getattr(self, f'{ci_type}_thresh')

    def getImpf(self, ci_type):
        return getattr(self, f'{ci_type}_impf')

    def setImpf(self, ci_type, impfid):
        impf = self.impf_base_set.get_func(haz_type=self.tag, fun_id=impfid)
        setattr(self, f'{ci_type}_impf', impf)
        self.make_impfSet()

    def setThresh(self, ci_type, thresh):
        setattr(self, f'{ci_type}_thresh', thresh)

class ImpactThresh():
    """"Thresholds to determine under which value a CI is considered disrupted."""
    def __init__(self):
        self.road = 200 #if impact equals or above X m, entire road is considered as disrupted
                        #need to be consistent with the resolution of disaggregation
        self.healthcare = 0.4
        self.people = np.inf

def assign_impfs(exp, haz_type, impf_thresh):
    exp.gdf[f'impf_{haz_type}'] = impf_thresh.getImpf(exp.description).id

def make_impfset(imp_class):
    impfset = ImpactFuncSet()
    for attribute in set(imp_class.__dict__.keys()).difference({'tag'}):
        impfset.append(getattr(imp_class, attribute))
    return impfset

#def ImpfClassDict():
#    return {
#        'RF' : ImpFuncsCIRiverFlood()
#    }