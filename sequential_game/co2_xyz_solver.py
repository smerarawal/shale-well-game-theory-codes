"""Experimental 3D x-y-z CO2/brine IMPES solver for coarse research blocks.

This is a first 3D port of the local x-z pilot equations. Arrays use [z,y,x],
with z index 0 at the shallow boundary and increasing z downward. Permeability
is anisotropic (Kx, Ky, Kz). External faces are closed/no-flow and wells are
point-cell CO2 sources. This is not a field-calibrated or geomechanics-coupled
reservoir simulator; see CO2_3D_ROADMAP.md before generating labels.

Units: permeability mD, cell lengths ft, pressure Pa, rates m^3/s at reservoir
conditions, time seconds, phase densities kg/m^3. Constant densities and
viscosities, no capillary pressure, simplified Land trapping, and local
finite-rate dissolution match the assumptions of the accompanying x-z pilot.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
except ImportError:
    coo_matrix = None
    spsolve = None


MD_TO_M2 = 9.869233e-16
FT_TO_M = 0.3048


@dataclass(frozen=True)
class CO2XYZConfig:
    dx_ft: float = 20.0
    dy_ft: float = 20.0
    dz_ft: float = 2.0
    mu_brine_pa_s: float = 1.0e-3
    mu_co2_pa_s: float = 6.0e-5
    rho_brine_kg_m3: float = 1030.0
    rho_co2_kg_m3: float = 650.0
    gravity_m_s2: float = 9.81
    total_compressibility_pa_inv: float = 1.0e-9
    swc: float = 0.15
    krw_endpoint: float = 1.0
    krg_endpoint: float = 1.0
    corey_brine_exp: float = 2.0
    corey_co2_exp: float = 2.0
    land_coefficient: float = 2.0
    solubility_kg_m3_brine: float = 30.0
    dissolution_rate_s_inv: float = 2.0e-7
    transport_cfl: float = 0.35
    max_dt_s: float = 86400.0
    max_steps: int = 20000
    dissolution_model: str = "capacity"
    aqueous_diffusivity_m2_s: float = 0.0
    consistent_phase_fluxes: bool = False
    land_scanning: bool = False

    def __post_init__(self):
        if self.dissolution_model not in ("capacity", "mobile"):
            raise ValueError("Unknown dissolution model")
        if not np.isfinite(self.aqueous_diffusivity_m2_s) or self.aqueous_diffusivity_m2_s < 0:
            raise ValueError("Aqueous diffusivity must be finite and nonnegative")
        positive = (self.dx_ft, self.dy_ft, self.dz_ft, self.gravity_m_s2,
                    self.mu_brine_pa_s, self.mu_co2_pa_s,
                    self.rho_brine_kg_m3, self.rho_co2_kg_m3,
                    self.total_compressibility_pa_inv, self.max_dt_s)
        if any(v <= 0 for v in positive):
            raise ValueError("grid lengths, gravity, viscosities, densities, compressibility and max_dt must be positive")
        if not 0 <= self.swc < 1:
            raise ValueError("swc must be in [0,1)")
        if min(self.land_coefficient, self.solubility_kg_m3_brine,
               self.dissolution_rate_s_inv) < 0:
            raise ValueError("trapping and dissolution parameters must be nonnegative")
        if not 0 < self.transport_cfl <= 0.5:
            raise ValueError("transport_cfl must be in (0,0.5]")


def initial_state(shape_zyx, gas_seed=None, dissolved_kg_m3=0.0):
    """Create a brine-filled state on an (nz,ny,nx) grid."""
    shape = tuple(int(v) for v in shape_zyx)
    if len(shape) != 3 or shape[0] < 2 or shape[1] < 1 or shape[2] < 2:
        raise ValueError("shape must be (nz,ny,nx), with nz,nx >=2 and ny >=1")
    sg = (np.zeros(shape, dtype=np.float64) if gas_seed is None
          else np.asarray(gas_seed, dtype=np.float64).copy())
    if sg.shape != shape or np.any(~np.isfinite(sg)) or np.any(sg < 0) or np.any(sg >= 1):
        raise ValueError("gas_seed must match shape and lie in [0,1)")
    c = np.broadcast_to(np.asarray(dissolved_kg_m3, dtype=np.float64), shape).copy()
    if np.any(~np.isfinite(c)) or np.any(c < 0):
        raise ValueError("initial dissolved concentration must be finite and nonnegative")
    return {"p_pa": np.zeros(shape, dtype=np.float64),
            "sg_mobile": sg,
            "sg_trapped": np.zeros(shape, dtype=np.float64),
            "sg_max": sg.copy(),
            "c_dissolved_kg_m3": c,
            "time_s": 0.0,
            "injected_co2_kg": 0.0}


def hydrostatic_pressure_field(shape_zyx, config=CO2XYZConfig(), datum_pressure_pa=0.0):
    """Brine hydrostatic pressure at cell centers, referenced at shallow z=0.

    ``datum_pressure_pa`` is the gauge pressure at the top cell center. It is
    not an absolute reservoir pressure unless the caller supplies a calibrated
    absolute datum.
    """
    shape = tuple(int(v) for v in shape_zyx)
    if len(shape) != 3 or shape[0] < 2 or shape[1] < 1 or shape[2] < 2:
        raise ValueError("shape must be (nz,ny,nx), with nz,nx >=2 and ny >=1")
    if not np.isfinite(datum_pressure_pa):
        raise ValueError("datum_pressure_pa must be finite")
    depth_m = np.arange(shape[0], dtype=np.float64) * config.dz_ft * FT_TO_M
    pz = float(datum_pressure_pa) + config.rho_brine_kg_m3 * config.gravity_m_s2 * depth_m
    return np.broadcast_to(pz[:, None, None], shape).copy()


def _harmonic(a, b):
    return 2.0 * a * b / np.maximum(a + b, 1e-300)


def _divergence(qx, qy, qz):
    """Finite-volume divergence of positive-x, positive-y and positive-down rates."""
    div = np.zeros((qz.shape[0] + 1, qy.shape[1] + 1, qx.shape[2] + 1), dtype=np.float64)
    div[:, :, :-1] += qx
    div[:, :, 1:] -= qx
    div[:, :-1, :] += qy
    div[:, 1:, :] -= qy
    div[:-1, :, :] += qz
    div[1:, :, :] -= qz
    return div


def _outflow(qx, qy, qz):
    out = np.zeros((qz.shape[0] + 1, qy.shape[1] + 1, qx.shape[2] + 1), dtype=np.float64)
    out[:, :, :-1] += np.maximum(qx, 0.0)
    out[:, :, 1:] += np.maximum(-qx, 0.0)
    out[:, :-1, :] += np.maximum(qy, 0.0)
    out[:, 1:, :] += np.maximum(-qy, 0.0)
    out[:-1, :, :] += np.maximum(qz, 0.0)
    out[1:, :, :] += np.maximum(-qz, 0.0)
    return out


class CO2XYZSolver:
    """Coarse 3D two-phase x-y-z IMPES flow with trapping and dissolution.

    Wells are iterable ``(z,y,x,rate_m3_s)`` point-cell injection entries.
    A horizontal or vertical completion is represented by multiple entries;
    distribute a well's total rate across its entries before calling advance.
    """

    def __init__(self, config=CO2XYZConfig()):
        self.cfg = config
        self.dx = config.dx_ft * FT_TO_M
        self.dy = config.dy_ft * FT_TO_M
        self.dz = config.dz_ft * FT_TO_M
        self.cell_volume = self.dx * self.dy * self.dz
        self.ax = self.dy * self.dz
        self.ay = self.dx * self.dz
        self.az = self.dx * self.dy

    @staticmethod
    def _validate_fields(kx_mD, ky_mD, kz_mD, phi):
        arrays = tuple(np.asarray(a, dtype=np.float64) for a in (kx_mD, ky_mD, kz_mD, phi))
        if arrays[0].ndim != 3 or any(a.shape != arrays[0].shape for a in arrays[1:]):
            raise ValueError("Kx, Ky, Kz and porosity must be matching [z,y,x] 3D arrays")
        kx, ky, kz, poro = arrays
        if any(np.any(~np.isfinite(a)) for a in arrays):
            raise ValueError("rock fields must be finite")
        if any(np.any(k <= 0) for k in (kx, ky, kz)) or np.any((poro <= 0) | (poro >= 1)):
            raise ValueError("permeabilities must be positive and porosity must lie in (0,1)")
        return kx * MD_TO_M2, ky * MD_TO_M2, kz * MD_TO_M2, poro

    def _mobilities(self, sg_mobile, sg_trapped):
        cfg = self.cfg
        sw = 1.0 - sg_mobile - sg_trapped
        if np.any(sw < cfg.swc - 1e-9):
            raise FloatingPointError("brine saturation fell below connate-water saturation")
        se_w = np.clip((sw - cfg.swc) / (1.0 - cfg.swc), 0.0, 1.0)
        se_g = np.clip(sg_mobile / (1.0 - cfg.swc), 0.0, 1.0)
        lam_w = cfg.krw_endpoint * se_w ** cfg.corey_brine_exp / cfg.mu_brine_pa_s
        lam_g = cfg.krg_endpoint * se_g ** cfg.corey_co2_exp / cfg.mu_co2_pa_s
        return sw, lam_w, lam_g

    def _face_coefficients(self, kx, ky, kz, lam_w, lam_g):
        # Harmonic permeability and arithmetic lagged mobility at cell faces.
        kxf = _harmonic(kx[:, :, :-1], kx[:, :, 1:])
        kyf = _harmonic(ky[:, :-1, :], ky[:, 1:, :])
        kzf = _harmonic(kz[:-1, :, :], kz[1:, :, :])
        lxw, lxg = 0.5 * (lam_w[:, :, :-1] + lam_w[:, :, 1:]), 0.5 * (lam_g[:, :, :-1] + lam_g[:, :, 1:])
        lyw, lyg = 0.5 * (lam_w[:, :-1, :] + lam_w[:, 1:, :]), 0.5 * (lam_g[:, :-1, :] + lam_g[:, 1:, :])
        lzw, lzg = 0.5 * (lam_w[:-1, :, :] + lam_w[1:, :, :]), 0.5 * (lam_g[:-1, :, :] + lam_g[1:, :, :])
        txw, txg = kxf * lxw * self.ax / self.dx, kxf * lxg * self.ax / self.dx
        tyw, tyg = kyf * lyw * self.ay / self.dy, kyf * lyg * self.ay / self.dy
        tzw, tzg = kzf * lzw * self.az / self.dz, kzf * lzg * self.az / self.dz
        return txw, txg, tyw, tyg, tzw, tzg

    def _pressure(self, p_old, phi, txw, txg, tyw, tyg, tzw, tzg, qwell, dt, gravity_sign, control=None, mobility=None):
        nz, ny, nx = p_old.shape
        n = nz * ny * nx
        accum = phi * self.cfg.total_compressibility_pa_inv * self.cell_volume / dt
        diag = accum.copy()
        rhs = accum * p_old + qwell.copy()
        rows, cols, vals = [], [], []

        def add_edges(t, axis, gravity=None):
            nonlocal diag, rhs
            if axis == 0:  # x faces
                z, y, x = np.indices(t.shape)
                a = (z * ny + y) * nx + x
                b = a + 1
            elif axis == 1:  # y faces
                z, y, x = np.indices(t.shape)
                a = (z * ny + y) * nx + x
                b = a + nx
            else:  # z faces
                z, y, x = np.indices(t.shape)
                a = (z * ny + y) * nx + x
                b = a + ny * nx
            av, bv, tv = a.ravel(), b.ravel(), t.ravel()
            np.add.at(diag.ravel(), av, tv)
            np.add.at(diag.ravel(), bv, tv)
            rows.extend((av, bv))
            cols.extend((bv, av))
            vals.extend((-tv, -tv))
            if gravity is not None:
                rhs[:-1, :, :] -= gravity
                rhs[1:, :, :] += gravity

        add_edges(txw + txg, axis=0)
        add_edges(tyw + tyg, axis=1)
        grav = (self.cfg.rho_brine_kg_m3 * tzw + self.cfg.rho_co2_kg_m3 * tzg)
        grav *= self.cfg.gravity_m_s2 * gravity_sign * self.dz
        add_edges(tzw + tzg, axis=2, gravity=grav)
        idx = np.arange(n)
        rows.append(idx)
        cols.append(idx)
        vals.append(diag.ravel())
        row_idx, col_idx, values = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
        if control is not None and coo_matrix is None:
            raise ImportError("Controlled wells require SciPy")
        if coo_matrix is None:
            if n > 4096:
                raise ImportError("SciPy is required for 3D grids with more than 4096 cells")
            matrix = np.zeros((n, n), dtype=np.float64)
            np.add.at(matrix, (row_idx, col_idx), values)
            pressure = np.linalg.solve(matrix, rhs.ravel())
        else:
            matrix = coo_matrix((values, (row_idx, col_idx)), shape=(n, n)).tocsr()
            pressure = (spsolve(matrix, rhs.ravel()) if control is None else
                        control.solve(matrix, rhs.ravel(), mobility))
        return pressure.reshape(nz, ny, nx)

    def _phase_faces(self, p, kx, ky, kz, lamw, lamg, gravity_sign):
        cfg = self.cfg
        kxf = _harmonic(kx[:, :, :-1], kx[:, :, 1:])
        kyf = _harmonic(ky[:, :-1, :], ky[:, 1:, :])
        kzf = _harmonic(kz[:-1, :, :], kz[1:, :, :])
        drive_x = p[:, :, :-1] - p[:, :, 1:]
        drive_y = p[:, :-1, :] - p[:, 1:, :]
        gz = cfg.gravity_m_s2 * gravity_sign * self.dz
        drive_zw = p[:-1, :, :] - p[1:, :, :] + cfg.rho_brine_kg_m3 * gz
        drive_zg = p[:-1, :, :] - p[1:, :, :] + cfg.rho_co2_kg_m3 * gz
        up_x = drive_x >= 0
        up_y = drive_y >= 0
        up_zw = drive_zw >= 0
        up_zg = drive_zg >= 0
        lxw = np.where(up_x, lamw[:, :, :-1], lamw[:, :, 1:])
        lxg = np.where(up_x, lamg[:, :, :-1], lamg[:, :, 1:])
        lyw = np.where(up_y, lamw[:, :-1, :], lamw[:, 1:, :])
        lyg = np.where(up_y, lamg[:, :-1, :], lamg[:, 1:, :])
        lzw = np.where(up_zw, lamw[:-1, :, :], lamw[1:, :, :])
        lzg = np.where(up_zg, lamg[:-1, :, :], lamg[1:, :, :])
        tx, ty, tz = kxf*self.ax/self.dx, kyf*self.ay/self.dy, kzf*self.az/self.dz
        coeffs = (tx*lxw, tx*lxg, ty*lyw, ty*lyg, tz*lzw, tz*lzg)
        drives = (drive_x, drive_x, drive_y, drive_y, drive_zw, drive_zg)
        return coeffs, drives

    def _phase_fluxes(self, p, kx, ky, kz, lamw, lamg, gravity_sign):
        coeffs, drives = self._phase_faces(p, kx, ky, kz, lamw, lamg, gravity_sign)
        xw,xg,yw,yg,zw,zg = [coeff * drive for coeff,drive in zip(coeffs,drives)]
        return xw,yw,xg,yg,zw,zg

    def _upwind_pressure(self, old, phi, rock, lamw, lamg, qwell, dt, gravity, control):
        coeffs, _ = self._phase_faces(old,*rock,lamw,lamg,gravity)
        storage = phi*self.cell_volume*self.cfg.total_compressibility_pa_inv/dt
        for _ in range(30):
            p = self._pressure(old,phi,*coeffs,qwell,dt,gravity,control,lamw+lamg)
            coeffs, drives = self._phase_faces(p,*rock,lamw,lamg,gravity)
            xw,xg,yw,yg,zw,zg = [a*b for a,b in zip(coeffs,drives)]
            source = control.rates() if control is not None else qwell
            residual = storage*(p-old) + _divergence(xw+xg,yw+yg,zw+zg) - source
            scale = max(np.max(abs(source)),np.max(abs(zw))+np.max(abs(zg)),1e-9)
            if np.max(abs(residual)) <= 1e-14 + 1e-7*scale:
                return p,(xw,yw,xg,yg,zw,zg)
        raise RuntimeError("Upwind pressure and transport did not reach local volume balance")

    def _stable_dt(self, phi, sg_mobile, sg_trapped, qxw, qyw, qxg, qyg, qzw, qzg, wells):
        pv = phi * self.cell_volume
        dt = self.cfg.max_dt_s
        for saturation, out in ((1.0 - sg_mobile - sg_trapped, _outflow(qxw, qyw, qzw)),
                                (sg_mobile, _outflow(qxg, qyg, qzg))):
            active = out > 1e-30
            if np.any(active):
                capacity = pv * np.maximum(saturation, 1e-10)
                dt = min(dt, float(np.min(self.cfg.transport_cfl * capacity[active] / out[active])))
        for z, y, x, rate in wells:
            available = pv[z, y, x] * max(1.0 - self.cfg.swc - sg_mobile[z, y, x] - sg_trapped[z, y, x], 1e-8)
            dt = min(dt, self.cfg.transport_cfl * available / rate)
        return max(dt, 1e-6)

    def _dissolved_transport(self, c, sw, phi, qxw, qyw, qzw, dt):
        cx = np.where(qxw >= 0, c[:, :, :-1], c[:, :, 1:])
        cy = np.where(qyw >= 0, c[:, :-1, :], c[:, 1:, :])
        cz = np.where(qzw >= 0, c[:-1, :, :], c[1:, :, :])
        mass = phi * sw * self.cell_volume * c
        mass -= dt * _divergence(qxw * cx, qyw * cy, qzw * cz)
        if np.any(mass < -1e-9):
            raise FloatingPointError("dissolved-CO2 transport produced negative mass; reduce timestep")
        return np.maximum(mass, 0.0)

    def diffuse_dissolved_mass(self, mass, water_volume, dt):
        """Diffuse in connected brine at fixed water volume with closed boundaries."""
        diffusivity = self.cfg.aqueous_diffusivity_m2_s
        if diffusivity == 0:
            return mass
        lengths = (self.dx, self.dy, self.dz)
        pairs = ((np.s_[:, :, :-1], np.s_[:, :, 1:]),
                 (np.s_[:, :-1, :], np.s_[:, 1:, :]),
                 (np.s_[:-1, :, :], np.s_[1:, :, :]))
        conductance = [diffusivity * _harmonic(water_volume[a], water_volume[b]) / spacing**2
                       for (a, b), spacing in zip(pairs, lengths)]
        # Harmonic face volume gives a per-cell rate bound of 4D sum(1/h²).
        steps = max(1, int(np.ceil(4 * diffusivity * dt * sum(h**-2 for h in lengths))))
        for _ in range(steps):
            c = np.divide(mass, water_volume, out=np.zeros_like(mass), where=water_volume > 0)
            rates = [g * (c[a] - c[b]) for g, (a, b) in zip(conductance, pairs)]
            mass = mass - (dt / steps) * _divergence(*rates)
        return mass

    def component_masses(self, state, phi):
        pv = np.asarray(phi, dtype=np.float64) * self.cell_volume
        mobile_kg = self.cfg.rho_co2_kg_m3 * float(np.sum(pv * state["sg_mobile"]))
        trapped_kg = self.cfg.rho_co2_kg_m3 * float(np.sum(pv * state["sg_trapped"]))
        water_volume = pv * (1.0 - state["sg_mobile"] - state["sg_trapped"])
        dissolved_kg = float(np.sum(water_volume * state["c_dissolved_kg_m3"]))
        return {"mobile_gas_kg": mobile_kg, "trapped_gas_kg": trapped_kg,
                "dissolved_kg": dissolved_kg, "total_co2_kg": mobile_kg + trapped_kg + dissolved_kg}

    def advance(self, kx_mD, ky_mD, kz_mD, phi, state, wells, duration_s,
                *, gravity_sign=1, save_snapshots=False, control=None):
        """Advance one stage; wells are (z,y,x,rate_m3_s) point-cell sources."""
        kx, ky, kz, poro = self._validate_fields(kx_mD, ky_mD, kz_mD, phi)
        if gravity_sign not in (-1, 0, 1):
            raise ValueError("gravity_sign must be -1, 0 or 1")
        if duration_s <= 0:
            raise ValueError("duration_s must be positive")
        wells = [(int(z), int(y), int(x), float(q)) for z, y, x, q in wells]
        shape = poro.shape
        if any(not (0 <= z < shape[0] and 0 <= y < shape[1] and 0 <= x < shape[2]) or q <= 0
               for z, y, x, q in wells):
            raise ValueError("injection wells require valid cells and positive rates")
        keys = ("p_pa", "sg_mobile", "sg_trapped", "sg_max", "c_dissolved_kg_m3")
        st = {key: (value.copy() if isinstance(value, np.ndarray) else value) for key, value in state.items()}
        for key in keys:
            if key not in st or np.asarray(st[key]).shape != shape or np.any(~np.isfinite(st[key])):
                raise ValueError(f"state {key} must be finite and match the geology shape")
        sw0 = 1.0 - st["sg_mobile"] - st["sg_trapped"]
        if (np.any(st["sg_mobile"] < 0) or np.any(st["sg_trapped"] < 0)
                or np.any(st["sg_max"] < st["sg_mobile"] + st["sg_trapped"] - 1e-10)
                or np.any(sw0 < self.cfg.swc - 1e-9)
                or np.any(st["c_dissolved_kg_m3"] < 0)):
            raise ValueError("state contains invalid saturation or dissolved concentration")

        if control is not None:
            if wells or gravity_sign != 1 or control.ref.shape != shape:
                raise ValueError("Control needs matching geometry, gravity and no prescribed sources")
            control.reset()
        start = self.component_masses(st, poro)
        initial_pressure = st["p_pa"].copy()
        qwell = np.zeros(shape, dtype=np.float64)
        qgas = np.zeros(shape, dtype=np.float64)
        for z, y, x, rate in wells:
            qwell[z, y, x] += rate
            qgas[z, y, x] += rate
        injected_total = 0.0
        time_left = float(duration_s)
        steps = 0
        max_step_residual = 0.0
        snapshots = []

        while time_left > max(1e-9, duration_s * 1e-14):
            steps += 1
            if steps > self.cfg.max_steps:
                raise RuntimeError(f"stage exceeded max_steps={self.cfg.max_steps}; reduce rate/duration or coarsen grid")
            sg_mob, sg_trap = st["sg_mobile"], st["sg_trapped"]
            sw, lamw, lamg = self._mobilities(sg_mob, sg_trap)
            if not self.cfg.consistent_phase_fluxes:
                faces = self._face_coefficients(kx, ky, kz, lamw, lamg)
            dt = min(time_left, self.cfg.max_dt_s)
            cfl_ok = False
            for _ in range(64):
                if self.cfg.consistent_phase_fluxes:
                    p_new, fluxes = self._upwind_pressure(st["p_pa"],poro,(kx,ky,kz),
                                                         lamw,lamg,qwell,dt,gravity_sign,control)
                else:
                    p_new = self._pressure(st["p_pa"], poro, *faces, qwell, dt, gravity_sign,
                                           control, lamw + lamg if control is not None else None)
                    fluxes = self._phase_fluxes(p_new,kx,ky,kz,lamw,lamg,gravity_sign)
                if control is not None:
                    qgas = control.rates()
                    wells = [(*idx, qgas[idx]) for idx in zip(*np.nonzero(qgas))]
                qxw, qyw, qxg, qyg, qzw, qzg = fluxes
                stable = self._stable_dt(poro, sg_mob, sg_trap, qxw, qyw, qxg, qyg, qzw, qzg, wells)
                if stable >= dt * (1.0 - 1e-10):
                    cfl_ok = True
                    break
                dt = min(dt, stable)
            if not cfl_ok:
                raise RuntimeError("could not satisfy 3D transport CFL bound after 64 pressure/transport iterations")

            if control is not None:
                control.accept(dt, p_new)
            old_mass = self.component_masses(st, poro)["total_co2_kg"]
            pv = poro * self.cell_volume
            sg_candidate = sg_mob - dt * _divergence(qxg, qyg, qzg) / pv + dt * qgas / pv
            if np.any(sg_candidate < -1e-8) or np.any(sg_candidate + sg_trap > 1.0 - self.cfg.swc + 1e-8):
                raise FloatingPointError("mobile-gas update exceeded saturation bounds; reduce timestep/rate")
            sg_candidate = np.maximum(sg_candidate, 0.0)

            gas_total_candidate = sg_candidate + sg_trap
            previous_total = sg_mob + sg_trap
            sg_max = np.maximum(st["sg_max"], gas_total_candidate)
            retreat = gas_total_candidate < previous_total - 1e-12
            target = sg_max / (1.0 + self.cfg.land_coefficient * sg_max)
            trapped_target = np.minimum(gas_total_candidate,target)
            if self.cfg.land_scanning and self.cfg.land_coefficient > 0:
                # Land scanning relation for connected gas above residual saturation.
                excess = np.maximum(gas_total_candidate-target,0.)
                mobile = .5*(excess+np.sqrt(excess**2+4*excess/self.cfg.land_coefficient))
                trapped_target = np.clip(gas_total_candidate-mobile,0,gas_total_candidate)
            sg_trap_new = np.maximum(sg_trap,np.where(retreat,trapped_target,sg_trap))
            sg_mob_new = gas_total_candidate - sg_trap_new

            sw_new = 1.0 - sg_mob_new - sg_trap_new
            dissolved_mass = self._dissolved_transport(st["c_dissolved_kg_m3"], sw, poro,
                                                       qxw, qyw, qzw, dt)
            water_volume = pv * sw_new
            if self.cfg.aqueous_diffusivity_m2_s:
                dissolved_mass = self.diffuse_dissolved_mass(dissolved_mass, water_volume, dt)
            capacity = np.maximum(self.cfg.solubility_kg_m3_brine * water_volume - dissolved_mass, 0.0)
            mobile_mass = self.cfg.rho_co2_kg_m3 * pv * sg_mob_new
            if self.cfg.dissolution_model == "mobile":
                # Hypothesis: finite contact scales with available mobile gas, not cell volume.
                limit = self.cfg.solubility_kg_m3_brine * water_volume
                deficit = np.divide(capacity, limit, out=np.zeros_like(limit), where=limit > 0)
                fraction = -np.expm1(-self.cfg.dissolution_rate_s_inv * deficit * dt)
                transfer = np.minimum(capacity, mobile_mass * fraction)
            else:
                transfer = np.minimum(mobile_mass, capacity * (1.0 - np.exp(-self.cfg.dissolution_rate_s_inv * dt)))
            mobile_mass -= transfer
            dissolved_mass += transfer
            sg_mob_new = mobile_mass / (self.cfg.rho_co2_kg_m3 * pv)
            water_volume = pv * (1.0 - sg_mob_new - sg_trap_new)
            c_new = np.divide(dissolved_mass, water_volume, out=np.zeros_like(dissolved_mass), where=water_volume > 1e-20)

            injected = self.cfg.rho_co2_kg_m3 * sum(q for _, _, _, q in wells) * dt
            st = {"p_pa": p_new, "sg_mobile": sg_mob_new, "sg_trapped": sg_trap_new,
                  "sg_max": sg_max, "c_dissolved_kg_m3": c_new,
                  "time_s": float(st.get("time_s", 0.0) + dt),
                  "injected_co2_kg": float(st.get("injected_co2_kg", 0.0) + injected)}
            end_mass = self.component_masses(st, poro)["total_co2_kg"]
            max_step_residual = max(max_step_residual, abs(end_mass - old_mass - injected))
            injected_total += injected
            time_left -= dt
            if save_snapshots:
                snapshots.append({key: (value.copy() if isinstance(value, np.ndarray) else value)
                                  for key, value in st.items()})

        end = self.component_masses(st, poro)
        plume = st["sg_mobile"] >= 0.01
        diagnostics = {
            "steps": steps, "duration_s": float(duration_s),
            "pmax_pa": float(np.max(st["p_pa"])),
            "pmax_increase_pa": float(np.max(st["p_pa"] - initial_pressure)),
            "min_sw": float(np.min(1.0 - st["sg_mobile"] - st["sg_trapped"])),
            "max_sg_mobile": float(np.max(st["sg_mobile"])),
            "max_sg_trapped": float(np.max(st["sg_trapped"])),
            **end,
            "injected_co2_kg_stage": injected_total,
            "mass_balance_residual_kg": end["total_co2_kg"] - start["total_co2_kg"] - injected_total,
            "max_step_mass_residual_kg": max_step_residual,
            "plume_cell_fraction_sg_ge_0p01": float(plume.mean()),
            "top_boundary_mobile_gas_fraction": float(plume[0, :, :].mean()),
        }
        return st, diagnostics, snapshots


def gas_vertical_centroid_m(state, phi, dz_ft):
    """Depth center of total gas inventory; lower coordinates are shallower."""
    gas = np.asarray(phi) * (state["sg_mobile"] + state["sg_trapped"])
    total = gas.sum()
    if total <= 1e-20:
        return float("nan")
    z = (np.arange(gas.shape[0]) + 0.5) * dz_ft * FT_TO_M
    return float((gas * z[:, None, None]).sum() / total)
