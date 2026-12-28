"""Axis-aligned rate/BHP constrained injectors for the experimental XYZ solver."""
from dataclasses import dataclass
import numpy as np
from scipy.sparse.linalg import spsolve
from co2_xyz_solver import FT_TO_M, MD_TO_M2


@dataclass(frozen=True)
class Injector:
    name: str
    start_ft: tuple  # x,y,z, depth positive down
    end_ft: tuple
    target_m3_s: float
    max_buildup_pa: float  # above initial brine pressure at interval midpoint
    radius_m: float = .1
    skin: float = 0.
    support_ft: tuple = ()  # optional transverse x,y,z widths for sensitivity tests
    connection_spacing_ft: float | None = None  # fixed physical axial segment length


def well_index(k1, k2, d1, d2, length, radius, skin):
    """Anisotropic Peaceman index in m³, transverse k in m², lengths in m."""
    r = (k2/k1)**.25
    re = .28*np.hypot(r*d1, d2/r)/(r+1/r)
    denominator = np.log(re/radius) + skin
    if re <= radius or denominator <= 0:
        raise ValueError("Unresolved well radius or invalid skin")
    return 2*np.pi*np.sqrt(k1*k2)*length/denominator


def connections(well, solver, k, ref):
    """One connection per axial segment, with optional transverse averaging."""
    a, b = np.asarray([well.start_ft, well.end_ft], float)*FT_TO_M
    sizes = np.array([solver.dx, solver.dy, solver.dz])
    shape = np.array(ref.shape[::-1])
    if (a.shape != (3,) or not well.name or
            not np.isfinite([*a, *b, well.target_m3_s, well.radius_m, well.skin,
                             well.max_buildup_pa]).all() or well.radius_m <= 0 or
            well.target_m3_s <= 0 or well.max_buildup_pa < 0 or
            np.minimum(a,b).min() < 0 or np.any(np.maximum(a,b) > sizes*shape+1e-10)):
        raise ValueError("Invalid well parameters or coordinates")
    axes = np.flatnonzero(a != b)
    if len(axes) != 1:
        raise ValueError("Use one nonzero axis-aligned interval")
    axis = axes[0]
    i, j = [d for d in range(3) if d != axis]
    pos = a/sizes
    if well.support_ft:
        # Parallel sub-connections. Weight along both transverse coordinates by
        # physical overlap. Use the support widths as effective drainage dimensions.
        transverse = np.asarray(well.support_ft, float)*FT_TO_M
        if transverse.shape != (3,) or not np.isfinite(transverse).all() or min(transverse)<=0:
            raise ValueError("Support needs three positive widths")
        weights = {}
        for d in (i,j):
            edges = np.arange(shape[d]+1)*sizes[d]
            left, right = a[d]-transverse[d]/2, a[d]+transverse[d]/2
            if left < 0 or right > edges[-1]:
                raise ValueError("Support crosses domain boundary")
            fractions = np.maximum(0, np.minimum(edges[1:],right)-np.maximum(edges[:-1],left))/transverse[d]
            weights[d] = [(int(idx), fractions[idx]) for idx in np.where(fractions>1e-12)[0]]
    else:
        if any(np.isclose(pos[d], round(pos[d]), atol=1e-10, rtol=0) for d in (i,j)):
            raise ValueError("Ambiguous completion on a transverse cell face")
        transverse = sizes
        weights = {d:[(int(pos[d]),1.)] for d in (i,j)}
    lo, hi = sorted((a[axis], b[axis]))
    mid = .5*(a[2]+b[2])
    cfg = solver.cfg
    if well.connection_spacing_ft is None:
        edges = np.arange(shape[axis]+1)*sizes[axis]
    else:
        spacing = well.connection_spacing_ft*FT_TO_M
        if not np.isfinite(spacing) or spacing <= 0:
            raise ValueError("Fixed connection spacing must be finite and positive")
        edges = np.r_[np.arange(lo,hi,spacing),hi]
    cell_edges = np.arange(shape[axis]+1)*sizes[axis]
    for left,right in zip(edges[:-1],edges[1:]):
        overlap = np.minimum(min(hi,right),cell_edges[1:])-np.maximum(max(lo,left),cell_edges[:-1])
        cells = np.flatnonzero(overlap>1e-10)
        if not len(cells):
            continue
        length = overlap[cells].sum()
        xyz = np.floor(pos).astype(int)
        indices, coeff = [], []
        length_wi = head = 0.
        for m in cells:
            xyz[axis] = m
            for ii, fi in weights[i]:
                for jj, fj in weights[j]:
                    xyz[i], xyz[j] = ii, jj
                    cell = tuple(xyz[::-1])
                    length_part = overlap[m]*fi*fj
                    wi = well_index(k[i][cell]*MD_TO_M2, k[j][cell]*MD_TO_M2, transverse[i],
                                    transverse[j], length_part, well.radius_m, well.skin)
                    # Hydrostatic brine datum at midpoint plus CO2 head to the cell centre.
                    dz = (cell[0]+.5)*solver.dz-mid
                    offset = ref[cell] + (cfg.rho_co2_kg_m3-cfg.rho_brine_kg_m3)*cfg.gravity_m_s2*dz
                    indices.append(np.ravel_multi_index(cell, ref.shape))
                    coeff.append(length_part/length)
                    length_wi += wi
                    head += length_part/length*offset
        yield indices, coeff, length_wi, head, length


def allocate(h, drive, groups, targets):
    """Solve the small convex connection flow problem using an active set.

    Minimise q'Hq/2 - drive'q subject to q>=0 and groups@q<=targets.
    Rate multipliers are the pressure reductions below each BHP limit.
    """
    n = len(drive)
    # Work in millilitres per second (1e-6 m³/s) and Pa.
    scaled = h*1e-6
    limits = targets*1e6
    active = np.ones(n, bool)
    limited = np.zeros(len(targets), bool)
    for _ in range(10*(n+len(targets)+1)):
        limited &= groups[:,active].any(axis=1)
        g = groups[limited][:,active]
        k = scaled[active][:,active]
        block = np.block([[k, g.T], [g, np.zeros((len(g),len(g)))]])
        v = np.linalg.solve(block, np.r_[drive[active], limits[limited]])
        q, dual = np.zeros(n), np.zeros(len(limits))
        q[active], dual[limited] = v[:active.sum()], v[active.sum():]
        if q.min() < -1e-12:
            active[q.argmin()] = False
            continue
        if dual.min() < -1e-6:
            limited[dual.argmin()] = False
            continue
        excess = groups@q-limits
        if excess.max() > 1e-10:
            limited[excess.argmax()] = True
            continue
        gradient = scaled@q - drive + groups.T@dual
        if (~active).any() and gradient[~active].min() < -1e-5:
            active[np.argmin(np.where(active, np.inf, gradient))] = True
            continue
        return np.maximum(q, 0)*1e-6, np.maximum(dual, 0)
    raise RuntimeError("Well active set failed to converge")


class WellControl:
    def __init__(self, specs, solver, fields, ref):
        self.specs = tuple(specs)
        if not specs or len(set(w.name for w in specs)) != len(specs):
            raise ValueError("Use distinct well names")
        parts = [(i, *p) for i,w in enumerate(specs)
                 for p in connections(w, solver, fields[:3], ref)]
        owner, indices, weights, wi, head, length = zip(*parts)
        self.owner, self.wi, self.offset, self.length = map(np.array, (owner,wi,head,length))
        self.scatter = np.zeros((ref.size, len(parts)))
        for column, (idx, weight) in enumerate(zip(indices,weights)):
            self.scatter[idx,column] = weight
        if not np.allclose(self.scatter.sum(axis=0), 1., atol=1e-12, rtol=0):
            raise ValueError("Source weights must conserve volume")
        self.groups = (np.arange(len(specs))[:,None] == self.owner).astype(float)
        if not self.groups.any(axis=1).all():
            raise ValueError("Empty completion")
        self.targets = np.array([w.target_m3_s for w in specs])
        self.caps = np.array([w.max_buildup_pa for w in specs])
        self.ref = ref
        self.reset()

    def reset(self):
        self.volumes = np.zeros(len(self.wi))
        self.max_bhp = np.full(len(self.specs), -np.inf)
        self.capped_s = np.zeros(len(self.specs))
        self.zero_s = np.zeros(len(self.specs))
        self.peak_pa = -np.inf

    def solve(self, matrix, rhs, mobility):
        # Exact linear response of all cells to each connection at frozen mobility.
        # Multiple RHS use a single sparse factorisation, including cross-well effects.
        b = np.zeros((len(rhs), len(self.wi)+1))
        b[:,0] = rhs
        b[:,1:] = self.scatter
        response = spsolve(matrix.tocsc(), b)
        base, influence = response[:,0], response[:,1:]
        conductance = self.wi*(self.scatter.T@mobility.ravel())
        if (conductance <= 0).any():
            raise ValueError("Zero completion mobility")
        h = self.scatter.T@influence + np.diag(1/conductance)
        drive = self.caps[self.owner]+self.offset-self.scatter.T@base
        q, dual = allocate(h, drive, self.groups, self.targets)
        self.bhp = self.caps-dual
        self.q = q
        p = base + influence@q
        check = conductance*np.maximum(self.bhp[self.owner]+self.offset-self.scatter.T@p, 0)
        if (not np.isfinite(p).all() or not np.allclose(q, check, rtol=1e-6, atol=1e-13)
                or (self.groups@q > self.targets+1e-14).any()):
            raise RuntimeError("Inconsistent coupled well solution")
        return p

    def rates(self):
        return (self.scatter@self.q).reshape(self.ref.shape)

    def accept(self, dt, p):
        self.volumes += self.q*dt
        rates = self.groups@self.q
        self.capped_s += dt*(rates < self.targets-1e-14)
        self.zero_s += dt*(rates <= 1e-15)
        self.max_bhp = np.maximum(self.max_bhp, self.bhp)
        self.peak_pa = max(self.peak_pa, float(np.max(p-self.ref)))
