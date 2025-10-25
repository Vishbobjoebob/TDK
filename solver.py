from rocketcea.cea_obj import CEA_Obj
import numpy as np
import yaml
import math

def load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)
    
rxn_doc = load_yaml("reactions.yaml")
species = rxn_doc["metadata"]["species"]
rxns = rxn_doc["reactions"]
rxn_by_id = {r["id"]: r for r in rxns}

third_body_doc = load_yaml("third_body.yaml")
m = third_body_doc["third_body_efficiencies_by_id"]

from species_db import SpeciesDB
db = SpeciesDB("gri30.yaml")

def _compute_initial_state(Pc, MR, p_arr, M_arr, r_arr, dpdx, deltaX):
    Pc=Pc*6895
    ispObj = CEA_Obj( oxName='LOX', fuelName='RP1')

    T = ispObj.get_Tcomb(Pc=Pc, MR=MR) * 5/9
    _, mass_fracs_raw = ispObj.get_SpeciesMassFractions(Pc=Pc, MR=MR, frozen=0, frozenAtThroat=0, min_fraction=1e-04)

    species = ["CO","CO2","H","H2","H2O","N","NO","N2","O","OH","O2"]

    mf_first = {
        sp.lstrip('*'): (vals[0] if isinstance(vals, (list, tuple)) else vals)
        for sp, vals in mass_fracs_raw.items()
    }
    for s in ("N", "NO", "N2"):
        mf_first[s] = 0.0
    c_i = {sp: mf_first.get(sp, 0.0) for sp in species}
    rho = ispObj.get_Densities(Pc=Pc, MR=MR, frozen=0, frozenAtThroat=0)[0] * 16.0185
    MW, gam = ispObj.get_Chamber_MolWt_gamma(Pc=Pc, MR=MR)

    R = 8.314/(MW/1000)
    V = np.sqrt(gam*R*T) * M_arr[0]
    r_t = r_arr[-1]
    p = p_arr[0]

    omega_i_arr = np.zeros(len(species))
    for i, spec in enumerate(species):
        omega_i_arr[i] = compute_omega_i(spec, T, rho, c_i)
    
    # Compute A and B
    term1_sum = 0
    term2_sum = 0
    for i, spec in enumerate(species):
        omega_i = omega_i_arr[i]
        R_i = db.get_R(spec)
        term1_sum += omega_i*R_i*T

        h_i = db.get_h(spec, T, basis="mass")
        term2_sum += omega_i*h_i

    A = (r_t/(p*V))*(term1_sum - ((gam-1)/gam)*term2_sum)
    B = ((gam-1)/gam) * (r_t/(p*V)) * term2_sum

    dTdx = (((gam-1)/gam) * (1/p) * dpdx[1] - B) * T
    T_next = dTdx * deltaX + T
    print(T_next)

def compute_omega_i(spec, T, rho, c_i):
    c_bar_i = {}
    for sp, c in c_i.items():
        c_bar_i[sp] = rho * c / (db.MW(sp)/1000)
    
    X_j_arr = np.zeros(len(rxns))
    for j, rxn in enumerate(rxns, start=1):
        r_j = rxn_by_id[j]
        a_j = float(r_j["arrhenius"]['A'])
        n_j = float(r_j["arrhenius"]['N'])
        b_j = float(r_j["arrhenius"]['B'])

        k_j = 1e-6 * a_j * T**(n_j) * np.exp(-1000*b_j/(8.314*T)) # fix units --> convert to SI

        lamda_j = sum(r_j["nu_ij_hat"].values())

        deltaF_term1 = 0
        deltaF_term2 = 0
        for sp, nu_ij in r_j["nu_ij"].items():
            deltaF_term1 += (db.get_g(sp, T, basis="molar")/1000) * nu_ij
        for sp, nu_ij_prime in r_j["nu_ij_prime"].items():
            deltaF_term2 += (db.get_g(sp, T, basis="molar")/1000) * nu_ij_prime

        deltaF = deltaF_term1 - deltaF_term2
        Kap_j = np.exp(-deltaF/(8.314*T)) * (8.314 * T) ** (-lamda_j)

        if r_j["three_body"]==True:
            m_j = m[j]
            M_j = 0
            for sp, m_ji in m_j.items():
                M_j += m_ji*c_bar_i[sp]
        else:
            M_j = 1
        
        prod_react = math.prod(c_bar_i[sp] ** nu_ij for sp, nu_ij in r_j["nu_ij"].items())
        prod_prod  = math.prod(c_bar_i[sp] ** nu_ij_prime for sp, nu_ij_prime in r_j["nu_ij_prime"].items())
        
        X_j_arr[j-1] = (Kap_j * prod_react - (rho ** lamda_j) * prod_prod) * k_j * M_j

    omega_i_sum_term = 0
    for j, rxn in enumerate(rxns, start=1):
        r_j = rxn_by_id[j]
        nu_ij_sum = sum(r_j["nu_ij"].values())
        delta_nu_ij = r_j["nu_ij_hat"].get(spec, 0)
        X_j = X_j_arr[j-1]
        omega_i_sum_term += delta_nu_ij * X_j

    omega_i = (db.MW(spec)/1000) * omega_i_sum_term
    return omega_i
                