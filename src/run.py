import json, os, time, pickle
from testbed import *

here = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(here, "..", "results")
N, WINDS, MODES = 64, (0.0, 3.0, 6.0, 9.0, 12.0), ("pd", "ff", "ff+dob")
make = lambda s: make_terrain(
    700,
    0.1,
    s,
    relief=0.25,
    dmin=1.2,
    dmax=14,
    density=0.3,
    rock_k=0.05,
    rock_dmin=0.25,
    rock_dmax=1.6,
)


def bandwidth(mode, freqs=(0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.4, 2, 2.8, 4), amp=0.8, dt=0.005):
    """Gain and phase from lander acceleration to drone acceleration, one frequency per run, along x and z."""
    n, out = len(freqs), {}
    for ax in (0, 2):
        rng = np.random.default_rng(0)
        p = np.tile([0, 0, 40.0], (n, 1))
        D = Drone(p, p * 0, rng, 0.0)
        E = Emulator(mode, n)

        class Ref:
            pass

        L = Ref()
        L.p, L.v, L.a = p.copy(), p * 0, p * 0
        w = 2 * np.pi * np.array(freqs)
        L.v[:, ax] = -amp / w
        T = 30.0
        S = np.zeros((n, 2, 2))
        for k in range(int(T / dt)):
            t = k * dt
            L.a[:, ax] = amp * np.sin(w * t)
            D.step(E.force(D, L, D.p, D.v, D.a, dt), dt, 0.0)
            L.v = L.v + L.a * dt
            L.p = L.p + L.v * dt
            if t > 10:
                b = np.stack([np.sin(w * t), np.cos(w * t)], 1)
                S[:, 0] += b * D.a[:, [ax]]
                S[:, 1] += b * L.a[:, [ax]]
        z = (S[:, 0, 0] + 1j * S[:, 0, 1]) / (S[:, 1, 0] + 1j * S[:, 1, 1])
        out["xz"[ax // 2]] = dict(
            gain=np.abs(z).tolist(), phase=np.degrees(np.unwrap(np.angle(z))).tolist()
        )
    return dict(freq=list(freqs), **out)


def summary(r, T):
    o = r["out"]
    q = np.array([touchdown_quality(T[i], o[i, 7:]) for i in range(len(T))])
    sd = lambda a: [float(np.median(a)), float(np.percentile(a, 95))]
    return dict(
        miss=sd(o[:, 0]),
        vh=sd(o[:, 1]),
        vz=sd(o[:, 2]),
        dv=sd(o[:, 3]),
        time=sd(o[:, 4]),
        pos_err=sd(o[:, 5]),
        acc_err=sd(o[:, 6]),
        att_err=sd(r["att_err"]),
        diverted=float(r["diverted"].mean()),
        safe=float(((q[:, 0] <= SL) & (q[:, 1] <= RO)).mean()),
        good=float(
            (
                (q[:, 0] <= SL)
                & (q[:, 1] <= RO)
                & (o[:, 0] < 0.5)
                & (o[:, 1] < 0.3)
                & (o[:, 2] < 1.2)
            ).mean()
        ),
    )


if __name__ == "__main__":
    t = time.time()
    T = [make(s) for s in range(N)]
    R = {}
    ref = fly(N, 11, T, emulate=False)
    R["lander model"] = summary(ref, T)
    q0 = np.array([touchdown_quality(x, (0.0, 0.0)) for x in T])
    R["no hazard avoidance"] = dict(safe=float(((q0[:, 0] <= SL) & (q0[:, 1] <= RO)).mean()))
    for m in MODES:
        for w in WINDS:
            r = fly(N, 11, T, wind=w, mode=m)
            s = summary(r, T)
            d = np.hypot(*(r["sites"] - ref["sites"]).T)
            s["same_site"] = float((d < 1.1).mean())
            s["dv_diff"] = float(
                np.median(np.abs(r["out"][:, 3] - ref["out"][:, 3]) / ref["out"][:, 3])
            )
            R[f"{m}|{w:g}"] = s
            print(
                m,
                w,
                {k: (np.round(v, 3).tolist()) for k, v in s.items()},
                round(time.time() - t),
                flush=True,
            )
    G = {
        str(g): float(np.median(fly(16, 11, T[:16], wind=3.0, gimbal=g)["att_err"]))
        for g in (0.02, 0.05, 0.08, 0.15, 0.3, 1e6)
    }
    B = {m: bandwidth(m) for m in MODES}
    json.dump(dict(runs=R, gimbal=G, bandwidth=B, n=N), open(f"{OUT}/results.json", "w"), indent=1)
    a, b = fly(12, 11, T[:12], emulate=False, log=True), fly(12, 11, T[:12], wind=6.0, log=True)
    pickle.dump((a, b), open(f"{OUT}/traces.pkl", "wb"))
    print(R["lander model"], R["no hazard avoidance"], G)
    print(
        {m: np.round(B[m]["x"]["gain"], 2).tolist() for m in B},
        {m: np.round(B[m]["x"]["phase"]).tolist() for m in B},
        round(time.time() - t),
    )
