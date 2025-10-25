import numpy as np
from pressure_profile import _get_pressure_profile
from scipy.interpolate import CubicSpline
from solver import _compute_initial_state

from species_db import SpeciesDB
db = SpeciesDB("gri30.yaml")

Pc = 300 * 6895 # psi
MR = 2.0

print(db.MW("H2O"))
p_arr, x_arr, r_arr, A_arr, M_arr = _get_pressure_profile(Pc, MR)
p_spline = CubicSpline(x_arr, p_arr)
dpdx = p_spline(x_arr, 1)
deltaX = x_arr[1] - x_arr[0]

_compute_initial_state(Pc/6895, MR, p_arr, M_arr, r_arr, dpdx, deltaX)


