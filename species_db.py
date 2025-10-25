import cantera as ct

class SpeciesDB:
    def __init__(self, mech_path: str = "gri30.yaml", pressure: float = ct.one_atm, default_basis: str = "mass"):
        self.mech_path = mech_path
        self.pressure = pressure
        self._basis = default_basis  # "mass" or "molar"
        self._gas = ct.Solution(mech_path)
        self._names = list(self._gas.species_names)
        self._idx = {nm: i for i, nm in enumerate(self._names)}

    def list_species(self):
        return self._names

    def _set_pure(self, name: str, T: float):
        if name not in self._idx:
            raise KeyError(f"Unknown species: {name}")
        self._gas.TPX = T, self.pressure, {name: 1.0}

    def _pick(self, basis):
        return self._basis if basis is None else basis

    def get_cp(self, name: str, T: float, basis: str | None = None) -> float:
        b = self._pick(basis); self._set_pure(name, T)
        return self._gas.cp_mass if b == "mass" else self._gas.cp_mole

    def get_cv(self, name: str, T: float, basis: str | None = None) -> float:
        b = self._pick(basis); self._set_pure(name, T)
        return self._gas.cv_mass if b == "mass" else self._gas.cv_mole

    def get_h(self, name: str, T: float, basis: str | None = None) -> float:
        b = self._pick(basis); self._set_pure(name, T)
        return self._gas.enthalpy_mass if b == "mass" else self._gas.enthalpy_mole

    def get_s(self, name: str, T: float, basis: str | None = None) -> float:
        b = self._pick(basis); self._set_pure(name, T)
        return self._gas.entropy_mass if b == "mass" else self._gas.entropy_mole

    def get_g(self, name: str, T: float, basis: str | None = None) -> float:
        b = self._pick(basis); self._set_pure(name, T)
        return self._gas.gibbs_mass if b == "mass" else self._gas.gibbs_mole

    def MW(self, name: str) -> float:
        if name not in self._idx:
            raise KeyError(f"Unknown species: {name}")
        return float(self._gas.molecular_weights[self._idx[name]])

    def get_R(self, name: str) -> float:
        return 8.314 / (self.MW(name)/1000)  # J/(kg·K)
