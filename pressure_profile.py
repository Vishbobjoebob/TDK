from rocketcea.cea_obj import CEA_Obj
import pandas as pd
import numpy as np

def _get_pressure_profile(Pc, MR):
    ispObj = CEA_Obj( oxName='LOX', fuelName='RP1')

    _, gam_cham = ispObj.get_Chamber_MolWt_gamma(Pc=Pc/6895, MR=MR)
    _, gam_tht = ispObj.get_Throat_MolWt_gamma(Pc=Pc/6895, MR=MR, frozen=0)

    gam = 0.5 * (gam_cham + gam_tht)
    x_arr, r_arr, A_arr = get_contour()
    M_arr = get_mach_number_arr(A_arr, gam)
    p_arr = get_pressure_arr(M_arr, Pc, gam)

    return p_arr, x_arr, r_arr, A_arr, M_arr
def get_pressure_arr(M_arr, Pc, gam):
    M_cham = M_arr[0]
    P0 = Pc * (1 + (gam-1)/2*M_cham*2)**(gam/(gam-1))
    p_arr = P0 * (1 + (gam-1)/2*M_arr*2)**(-gam/(gam-1))

    return p_arr

def get_contour():
    df = pd.read_csv("contour.csv")
    x_arr, r_arr = df.iloc[:, 0].to_numpy(), df.iloc[:, 1].to_numpy()
    A_arr = np.pi * r_arr**2

    return x_arr, r_arr, A_arr

def get_mach_number_arr(A_arr, gam):
    M_arr = np.ones_like(A_arr)
    A_tht = A_arr[-1]

    def eps_guess(M):
        return (1/M) * ((gam+1)/2)**(-(gam+1)/(2*(gam-1))) * (1+(gam-1)/2*M**2)**((gam+1)/(2*(gam-1)))

    for i, A in enumerate(A_arr):
        eps = A/A_tht
        lo, hi = 1e-9, 0.999999
        for _ in range(60):
            mid = 0.5*(lo+hi)
            if eps_guess(mid) > eps:
                lo = mid
            else:
                hi = mid
        M_arr[i] = 0.5*(lo+hi)

    return M_arr

