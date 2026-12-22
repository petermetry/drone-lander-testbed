"""A quadrotor flying as a lunar lander.  Batched simulation (every array has a leading run index).

Virtual lander: the landing software commands a thrust vector; a lander model (lunar gravity, engine and attitude
lag, thrust limits) turns it into an acceleration and a reference trajectory.
Drone: 6-DOF quadrotor in Earth gravity with drag, wind and motor lag, asked to fly that acceleration.
The software only ever sees the drone's own state (RTK/IMU grade noise) and a lidar scan from the drone's position.
"""

import numpy as np
from lunar import *

GE, GM = 9.81, 1.62
E3 = np.array([0, 0, 1.0])
unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)


class Lander:
    """Point mass with a gimballed descent engine: thrust direction and magnitude follow the command with first-order lags."""

    tau_att, tau_eng, amin, amax, tilt = 0.50, 0.15, 0.55, 3.4, np.radians(35)

    def __init__(self, p, v):
        self.p, self.v = p.copy(), v.copy()
        self.f = np.tile(GM * E3, (len(p), 1))
        self.dv = np.zeros(len(p))

    def limit(self, f):
        """Specific thrust command (acceleration + lunar gravity) to the feasible set."""
        fz = np.clip(f[:, 2], self.amin, None)
        h = np.linalg.norm(f[:, :2], axis=1)
        s = np.minimum(1, np.tan(self.tilt) * fz / np.maximum(h, 1e-9))
        f = np.c_[f[:, :2] * s[:, None], fz]
        m = np.linalg.norm(f, axis=1, keepdims=True)
        return f * np.clip(m, self.amin, self.amax) / m

    def step(self, fc, dt):
        d, m = unit(self.f), np.linalg.norm(self.f, axis=1)
        mc = np.linalg.norm(fc, axis=1)
        m = m + dt / self.tau_eng * (mc - m)
        d = unit(d + dt / self.tau_att * (unit(fc) - d))
        self.f = d * m[:, None]
        self.a = self.f - GM * E3
        self.p = self.p + self.v * dt + 0.5 * self.a * dt * dt
        self.v = self.v + self.a * dt
        self.dv += m * dt


class Drone:
    """Quadrotor: collective thrust and body torque with motor lag, linear drag, geometric attitude control."""

    m, J, tm, kd = 3.2, np.array([0.045, 0.045, 0.08]), 0.045, 0.22
    kR, kw = np.array([9.0, 9.0, 3.0]), np.array([1.15, 1.15, 0.8])

    def __init__(self, p, v, rng, wind):
        n = len(p)
        self.p, self.v = p.copy(), v.copy()
        self.R = np.tile(np.eye(3), (n, 1, 1))
        self.w = np.zeros((n, 3))
        self.T = np.full(n, self.m * GE)
        self.M = np.zeros((n, 3))
        th = rng.uniform(0, 2 * np.pi, n)
        self.W0 = wind * np.c_[np.cos(th), np.sin(th), 0 * th]
        self.g = np.zeros((n, 3))
        self.sg = 0.25 * wind
        self.rng = rng
        self.a = np.zeros((n, 3))

    def step(self, Fd, dt, ground):
        """Fd: desired force vector (world).  Yaw held at zero."""
        b3 = unit(Fd)
        b2 = unit(np.cross(b3, np.array([1.0, 0, 0])))
        Rd = np.stack([np.cross(b2, b3), b2, b3], 2)
        E = np.einsum("nji,njk->nik", Rd, self.R)
        E = 0.5 * (E - np.transpose(E, (0, 2, 1)))
        eR = np.stack([E[:, 2, 1], E[:, 0, 2], E[:, 1, 0]], 1)
        Mc = np.clip(-self.kR * eR - self.kw * self.w, -4, 4)
        Tc = np.clip((Fd * self.R[:, :, 2]).sum(1), 4.0, 2.2 * self.m * GE)
        self.T += dt / self.tm * (Tc - self.T)
        self.M += dt / self.tm * (Mc - self.M)
        self.w += dt * (self.M - np.cross(self.w, self.J * self.w)) / self.J
        th = np.linalg.norm(self.w, axis=1) * dt
        k = self.w * dt / np.maximum(th, 1e-12)[:, None]
        K = np.zeros_like(self.R)
        K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = (
            -k[:, 2],
            k[:, 1],
            k[:, 2],
            -k[:, 0],
            -k[:, 1],
            k[:, 0],
        )
        self.R = self.R @ (
            np.eye(3) + np.sin(th)[:, None, None] * K + (1 - np.cos(th))[:, None, None] * K @ K
        )
        self.g += -dt / 1.5 * self.g + self.sg * np.sqrt(2 * dt / 1.5) * self.rng.normal(
            size=self.g.shape
        ) * [1, 1, 0.5]
        h = np.maximum(self.p[:, 2] - ground, 0.05)
        ge = 1 / (1 - np.minimum(0.16 / (4 * h + 0.4), 0.5) ** 2)  # rotor ground effect
        self.a = (
            self.R[:, :, 2] * (self.T * ge)[:, None] - self.kd * (self.v - self.W0 - self.g)
        ) / self.m - GE * E3
        self.p = self.p + self.v * dt + 0.5 * self.a * dt * dt
        self.v = self.v + self.a * dt


class Emulator:
    """Outer loop that makes the drone fly the lander's motion.
    'pd': position-velocity feedback only.  'ff': adds the lander acceleration.  'ff+dob': adds a disturbance observer (INDI-like).
    """

    kp, kv = 3.2, 3.0

    def __init__(self, mode, n):
        self.mode, self.d, self.Fp = mode, np.zeros((n, 3)), np.tile(Drone.m * GE * E3, (n, 1))
        self.lp = None

    def force(self, D, L, pm, vm, am, dt):
        a = self.kp * (L.p - pm) + self.kv * (L.v - vm)
        if self.mode != "pd":
            a = a + L.a
        if (
            self.mode == "ff+dob"
        ):  # specific force measured minus the one expected from the thrust just applied
            self.d += dt / 0.12 * (am - (D.R[:, :, 2] * (D.T / D.m)[:, None] - GE * E3) - self.d)
            a = a - self.d
        return D.m * (np.clip(a, -6, 6) + GE * E3)


def guidance(p, v, tgt, tgo, vf=-0.7):
    """ZEM/ZEV feedback in the lander frame; returns the specific thrust command."""
    t = np.maximum(tgo, 1.5)[:, None]
    vt = np.array([0, 0, vf])
    a = 6 / t**2 * (tgt - p - v * t) - 2 / t * (vt - v)
    last = 1.5 * (vt - v) + np.array([0.8, 0.8, 0]) * (
        tgt - p
    )  # final metre: constant descent rate
    return np.where(tgo[:, None] < 1.5, last, a) + GM * E3


def hazard_map(ter, p, rng, R=None, fov=50, n=72, foot=2.2, cell=0.25, noise=0.02):
    """Lidar scan from p, gridded to a height map; returns grid axes, cost (1 = unsafe) and slope / roughness of the footprint."""
    f = n / 2 / np.tan(np.radians(fov / 2))
    Rc = look_at(p, p - E3 * 10) if R is None else R
    t = np.empty((n, n), np.float32)
    import lunar

    lunar._lib.raycast(
        ter.z,
        ter.n,
        ter.res,
        ter.x0,
        ter.x0,
        ter.zmax,
        p.astype(np.float32),
        np.ascontiguousarray(Rc, np.float32),
        f,
        (n - 1) / 2,
        (n - 1) / 2,
        n,
        n,
        400,
        0.4 * ter.res,
        t,
    )
    u = np.arange(n) - (n - 1) / 2
    d = np.stack([*np.meshgrid(u / f, u / f), np.ones((n, n))], -1)
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    m = t > 0
    P = p + (d @ Rc.T)[m] * (t[m] + noise * rng.normal(size=m.sum()))[:, None]
    half = p[2] * np.tan(np.radians(fov / 2)) * 0.92
    g = np.arange(-half, half + cell, cell * 2)
    from scipy.interpolate import griddata

    X, Y = np.meshgrid(p[0] + g, p[1] + g)
    Z = griddata(P[:, :2], P[:, 2], (X, Y), "linear")
    Z = np.where(np.isnan(Z), griddata(P[:, :2], P[:, 2], (X, Y), "nearest"), Z)
    return X, Y, Z, footprint(X, Y, Z, foot)


def footprint(X, Y, Z, foot):
    """Least-squares plane over the lander footprint around every cell: slope [deg] and largest residual [m]."""
    c = X[0, 1] - X[0, 0]
    r = int(round(foot / 2 / c))
    o = np.arange(-r, r + 1)
    ox, oy = np.meshgrid(o, o)
    k = np.hypot(ox, oy) <= r + 0.3
    ox, oy = ox[k], oy[k]
    pad = np.pad(Z, r, constant_values=np.nan)
    n = len(Z)
    I, J = np.mgrid[0:n, 0:n]
    S = pad[I[..., None] + oy + r, J[..., None] + ox + r]
    A = np.c_[ox * c, oy * c, np.ones(len(ox))]
    q = S @ np.linalg.pinv(A).T
    res = np.abs(S - q @ A.T).max(-1)
    return np.degrees(np.arctan(np.hypot(q[..., 0], q[..., 1]))), res


SL, RO = 10.0, 0.20  # lander limits: slope [deg], roughness [m]


def pick_site(X, Y, S, Q, old):
    cost = np.maximum(S / SL, Q / RO)
    cost = np.where(np.isnan(cost), 9, cost)
    from_old = np.hypot(X - old[0], Y - old[1])
    j0 = np.unravel_index(from_old.argmin(), X.shape)
    if cost[j0] < 0.6:
        return old, cost, False
    k = (cost + 0.022 * from_old).argmin()
    return np.array([X.flat[k], Y.flat[k]]), cost, True


def fly(
    n,
    seed,
    terrains,
    wind=0.0,
    mode="ff+dob",
    emulate=True,
    scan_h=28.0,
    dt=0.005,
    gimbal=0.08,
    log=False,
):
    """n landings.  emulate=False flies the lander model alone (the reference the testbed should reproduce)."""
    rng = np.random.default_rng(seed)
    r2 = np.random.default_rng(seed + 1)
    p0 = np.c_[-22 + 3 * rng.normal(size=n), 6 * rng.normal(size=n), np.full(n, 45.0)]
    v0 = np.c_[
        3 + 0.4 * rng.normal(size=n), 0.4 * rng.normal(size=n), -2.6 + 0.2 * rng.normal(size=n)
    ]
    L = Lander(p0, v0)
    D = Drone(p0, v0, r2, wind) if emulate else None
    if emulate:
        D.R = np.tile(np.eye(3), (n, 1, 1))
        D.T *= 1
    Em = Emulator(mode, n)
    gz = np.array([terrains[k].sample(terrains[k].z, 0.0, 0.0) for k in range(n)])
    tgt = np.c_[np.zeros((n, 2)), gz]
    tgo = np.full(n, 26.0)
    scanned, done = np.zeros(n, bool), np.zeros(n, bool)
    out = np.full((n, 9), np.nan)
    sites, G = np.zeros((n, 2)), []
    div = np.zeros(n, bool)
    e2, ea2, et = np.zeros((n, 3)), np.zeros((n, 3)), 0
    bias = np.zeros((n, 3))
    fc = np.tile(GM * E3, (n, 1))
    vatt = np.zeros(n)
    natt = 0
    gim = np.zeros((n, 2))
    scans = {}
    for k in range(int(45 / dt)):
        p, v = (D.p, D.v) if emulate else (L.p, L.v)
        if k % 4 == 0:  # 50 Hz navigation and guidance
            bias = 0.995 * bias + 0.1 * 0.02 * rng.normal(size=(n, 3))
            pm = p + bias + 0.008 * rng.normal(size=(n, 3))
            vm = v + 0.02 * rng.normal(size=(n, 3))
            for i in np.flatnonzero(~scanned & ~done & (pm[:, 2] - gz < scan_h)):
                scanned[i] = True
                X, Y, Z, (S, Q) = hazard_map(
                    terrains[i], p[i], np.random.default_rng(seed * 1000 + i)
                )
                s, cost, dv = pick_site(X, Y, S, Q, tgt[i, :2])
                div[i] = dv
                if dv:
                    tgt[i, :2] = s
                    tgt[i, 2] = Z.flat[np.hypot(X - s[0], Y - s[1]).argmin()]
                    tgo[i] = max(tgo[i], 12 + 0.35 * np.hypot(*(s - pm[i, :2])))
                sites[i] = tgt[i, :2]
                if log:
                    scans[i] = (X, Y, cost, p[i].copy())
            fc = L.limit(guidance(pm, vm, tgt, tgo))
        L.step(fc, dt)
        if emulate:
            am = D.a + 0.05 * rng.normal(size=(n, 3))
            gr = np.array([0.0]) + gz
            D.step(Em.force(D, L, pm + (D.p - p), vm, am, dt), dt, gr)
            act = ~done
            e = D.p - L.p
            e2[act] += e[act] ** 2
            ea2[act] += (D.a - L.a)[act] ** 2
            tl = np.arctan2(L.f[:, :2], L.f[:, 2:3])
            td = np.arctan2(D.R[:, :2, 2], D.R[:, 2:3, 2])
            gim += dt / gimbal * ((tl - td) - gim)
            er = tl - td - gim
            vatt[act] += (er[act] ** 2).sum(1)
            natt += 1
        tgo -= dt
        et += (~done).sum() / n
        p, v = (D.p, D.v) if emulate else (L.p, L.v)
        h = np.array(
            [
                (
                    p[i, 2] - terrains[i].sample(terrains[i].z, p[i, 0], p[i, 1])
                    if not done[i] and p[i, 2] - gz[i] < 6
                    else 99.0
                )
                for i in range(n)
            ]
        )
        for i in np.flatnonzero((h <= 0.0) & ~done):
            done[i] = True
            m = k + 1
            out[i] = [
                np.hypot(*(p[i, :2] - tgt[i, :2])),
                np.hypot(*v[i, :2]),
                -v[i, 2],
                L.dv[i],
                (k + 1) * dt,
                np.sqrt(e2[i].sum() / m),
                np.sqrt(ea2[i].sum() / m),
                p[i, 0],
                p[i, 1],
            ]
            vatt[i] = np.degrees(np.sqrt(vatt[i] / m))
        if log and k % 10 == 0:
            G.append(
                np.c_[
                    p,
                    v,
                    L.a,
                    D.a if emulate else L.a,
                    tl if emulate else np.zeros((n, 2)),
                    td if emulate else np.zeros((n, 2)),
                    L.p,
                ]
            )
        if done.all():
            break
    r = dict(out=out, sites=sites, diverted=div, scanned=scanned, att_err=vatt)
    if log:
        r.update(log=np.array(G), scans=scans, tgt=tgt)
    return r


def touchdown_quality(ter, xy, foot=2.2):
    """True slope and roughness under the lander at the touchdown point, from the terrain model."""
    c = 0.1
    g = np.arange(-foot / 2 - c, foot / 2 + 2 * c, c)
    X, Y = np.meshgrid(xy[0] + g, xy[1] + g)
    Z = ter.sample(ter.z, X, Y)
    S, Q = footprint(X, Y, Z, foot)
    m = len(g) // 2
    return S[m, m], Q[m, m]
