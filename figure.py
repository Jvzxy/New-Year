"""figure.py - a small articulated person made of shaded points.

Head, torso, two legs with knees and two arms with elbows, each a rigid piece of a point cloud
(`Person`), plus `pose_sit` to pose one sitting down. Scenes pose the pieces from the time t,
so everything stays a pure function of t.

Person-local frame (before yaw): facing +x, +y up, +z is the person's right-hand side.
Height is normalised to 1; `spec["h"] * HSCALE` is the height in world units.
"""
import math

import numpy as np

from geometry import TAU, rot_y

# ------------------------------------------------------------------ constants
SKIN, COAT, PANTS, HAIR, SHOE, HAT, SCARF, WHITE, PHONE = range(9)          # materials
BODY, THIGH_L, CALF_L, THIGH_R, CALF_R, UARM_L, FARM_L, UARM_R, FARM_R = range(9)  # rigid parts

HIP_Y, HIP_Z = 0.50, 0.05            # skeleton, person height = 1
THIGH, CALF = 0.245, 0.235
SHOULDER_Y, SHOULDER_Z = 0.82, 0.14
UARM, FARM = 0.17, 0.15
HSCALE = 1.5                          # world height of a 1.0 'adult' (tree is ~4.2 tall)

COATS = [(0.85, 0.12, 0.15), (0.15, 0.30, 0.78), (0.95, 0.75, 0.15), (0.12, 0.62, 0.55),
         (0.92, 0.92, 0.95), (0.90, 0.35, 0.62), (0.20, 0.58, 0.28), (0.50, 0.25, 0.75),
         (0.95, 0.50, 0.12), (0.30, 0.32, 0.38)]
PANTS_C = [(0.24, 0.32, 0.60), (0.34, 0.34, 0.42), (0.66, 0.54, 0.38), (0.32, 0.46, 0.74)]
SKINS = [(0.95, 0.76, 0.62), (0.80, 0.58, 0.42), (0.65, 0.44, 0.31), (0.50, 0.33, 0.24),
         (0.88, 0.66, 0.50)]
HAIRS = [(0.07, 0.06, 0.06), (0.28, 0.17, 0.10), (0.85, 0.70, 0.35), (0.72, 0.72, 0.75),
         (0.45, 0.20, 0.10)]
SPEC = {SKIN: 0.15, COAT: 0.12, PANTS: 0.08, HAIR: 0.25, SHOE: 0.2, HAT: 0.1,
        SCARF: 0.1, WHITE: 0.1, PHONE: 0.9}


# ------------------------------------------------------------------- helpers
def rz(a):
    """Rotation about the lateral axis: a > 0 swings a hanging limb forward (+x)."""
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], np.float32)


def smooth(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


class Geo:
    """Accumulates the surface points of one person."""

    def __init__(self, rng, ppu):
        self.rng, self.ppu = rng, ppu
        self.pts, self.nrm, self.mat, self.part = [], [], [], []

    def _add(self, pts, nrm, mat, part):
        n = len(pts)
        nrm = np.asarray(nrm, np.float32)
        nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
        self.pts.append(np.asarray(pts, np.float32))
        self.nrm.append(nrm)
        self.mat.append(np.broadcast_to(np.asarray(mat), (n,)).astype(np.int8))
        self.part.append(np.full(n, part, np.int8))

    def ellipsoid(self, centre, radii, mat, part, keep=None):
        a, b, c = radii
        p = 1.6
        area = 4 * math.pi * (((a * b) ** p + (a * c) ** p + (b * c) ** p) / 3) ** (1 / p)
        n = max(10, int(area * self.ppu))
        u = self.rng.normal(size=(n, 3)).astype(np.float32)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        pts = np.asarray(centre, np.float32) + u * np.asarray(radii, np.float32)
        nrm = u / np.asarray(radii, np.float32)
        if keep is not None:
            k = keep(pts)
            pts, nrm = pts[k], nrm[k]
        self._add(pts, nrm, mat(pts) if callable(mat) else mat, part)

    def tube(self, r0, r1, length, mat, part):
        """Limb segment hanging down from the origin (y: 0 -> -length)."""
        n = max(10, int(math.pi * (r0 + r1) * length * self.ppu))
        t = self.rng.random(n).astype(np.float32)
        a = self.rng.uniform(0, TAU, n).astype(np.float32)
        r = r0 + (r1 - r0) * t
        pts = np.stack([r * np.cos(a), -length * t, r * np.sin(a)], -1)
        nrm = np.stack([np.cos(a), np.full(n, (r0 - r1) / length, np.float32), np.sin(a)], -1)
        self._add(pts, nrm, mat, part)

    def cone(self, base, apex, radius, mat_fn, part):
        """Pointed hat."""
        base, apex = np.asarray(base, np.float32), np.asarray(apex, np.float32)
        axis = apex - base
        La = float(np.linalg.norm(axis))
        ua = axis / La
        v = np.array([ua[1], -ua[0], 0.0], np.float32)
        n = max(10, int(math.pi * radius * math.hypot(radius, La) * self.ppu))
        t = 1 - np.sqrt(self.rng.random(n)).astype(np.float32)
        phi = self.rng.uniform(0, TAU, n).astype(np.float32)
        r = radius * (1 - t)
        radial = np.cos(phi)[:, None] * v + np.sin(phi)[:, None] * np.array([0, 0, 1], np.float32)
        pts = base + t[:, None] * axis + r[:, None] * radial
        self._add(pts, radial + (radius / La) * ua, mat_fn(t), part)


class Person:
    def __init__(self, rng, ppu, spec):
        self.s = spec["h"] * HSCALE
        self.off, self.role = spec["off"], spec["role"]
        self.ph0 = rng.uniform(0, TAU)
        self.yaw_off = rng.uniform(-0.12, 0.12)
        kid = spec["h"] < 0.75
        hat = spec["hat"]

        pal = np.zeros((9, 3), np.float32)
        pal[SKIN], pal[COAT], pal[PANTS] = SKINS[spec["skin"]], COATS[spec["coat"]], PANTS_C[spec["pants"]]
        pal[HAIR], pal[SHOE], pal[SCARF] = HAIRS[spec["hair"]], (0.08, 0.08, 0.10), COATS[spec["scarf"]]
        pal[HAT] = (0.85, 0.12, 0.15) if hat == "santa" else COATS[(spec["coat"] + 3) % len(COATS)]
        pal[WHITE], pal[PHONE] = (0.95, 0.95, 0.98), (0.75, 0.88, 1.0)

        g = Geo(rng, ppu * self.s * self.s)
        for th, ca in ((THIGH_L, CALF_L), (THIGH_R, CALF_R)):               # legs + shoes
            g.tube(0.072, 0.058, THIGH, PANTS, th)
            g.tube(0.054, 0.042, CALF, PANTS, ca)
            g.ellipsoid((0.04, -CALF - 0.005, 0), (0.08, 0.036, 0.05), SHOE, ca)
        for ua, fa in ((UARM_L, FARM_L), (UARM_R, FARM_R)):                 # arms + hands
            g.tube(0.047, 0.040, UARM, COAT, ua)
            g.tube(0.040, 0.032, FARM, COAT, fa)
            g.ellipsoid((0, -FARM - 0.015, 0), (0.036, 0.042, 0.034), SKIN, fa)
        if self.role == "photo":                                            # the phone
            g.ellipsoid((0.04, -FARM - 0.02, 0), (0.016, 0.042, 0.03), PHONE, FARM_R)
        g.ellipsoid((0, 0.67, 0), (0.098, 0.20, 0.14), COAT, BODY)          # torso / coat
        g.ellipsoid((0.0, 0.86, 0), (0.07, 0.034, 0.09), SCARF, BODY)     # scarf
        g.ellipsoid((0.0, 0.89, 0), (0.03, 0.04, 0.03), SKIN, BODY)         # neck

        hs = 1.3 if kid else 1.0                                            # kids: bigger heads
        hc = np.array([0.005, 0.935 + (0.02 if kid else 0.0), 0.0], np.float32)
        hr = np.array([0.062, 0.07, 0.058], np.float32) * hs
        g.ellipsoid(hc, hr, lambda p: np.where((p[:, 1] - hc[1] > 0.012 * hs) |
                                               (p[:, 0] - hc[0] < -0.012 * hs), HAIR, SKIN), BODY)
        if spec["long"]:
            g.ellipsoid(hc + np.array([-0.045, -0.08, 0]) * hs, np.array([0.04, 0.11, 0.062]) * hs, HAIR, BODY)
        if hat == "santa":
            base = hc + np.array([0.0, 0.052, 0.0]) * hs
            apex = base + np.array([-0.075, 0.095, 0.0]) * hs
            g.cone(base, apex, 0.072 * hs, lambda t: np.where(t < 0.14, WHITE, HAT), BODY)
            g.ellipsoid(apex, (0.022 * hs,) * 3, WHITE, BODY)
        elif hat == "beanie":
            cc = hc + np.array([0.0, 0.018, 0.0]) * hs
            g.ellipsoid(cc, np.array([0.068, 0.062, 0.064]) * hs, HAT, BODY,
                        keep=lambda p: p[:, 1] - cc[1] > 0.01 * hs)
            g.ellipsoid(cc + np.array([0, 0.062, 0]) * hs, (0.02 * hs,) * 3, WHITE, BODY)

        self.pts, self.nrm = np.concatenate(g.pts), np.concatenate(g.nrm)
        self.mat, self.part = np.concatenate(g.mat).astype(int), np.concatenate(g.part).astype(int)
        jitter = (0.85 + 0.3 * rng.random(len(self.pts)))[:, None].astype(np.float32)
        self.col = pal[self.mat] * jitter
        self.spec = np.array([SPEC[m] for m in range(9)], np.float32)[self.mat]
        self.phone = self.mat == PHONE


def pose_sit(p, base, psi, lean, th=2.27, kn=-2.52, au=0.35, af=1.15):
    """Seated (defaults: knees up, arms around the shins, hunched forward).
    th/kn = thigh and knee angles, au/af = upper-arm and forearm angles."""
    s = p.s
    Rb = rz(-lean)                                                    # lean > 0 = forward
    piv = np.array([0, HIP_Y, 0], np.float32)
    tb = piv - Rb @ piv
    hipL, hipR = np.array([0, HIP_Y, -HIP_Z], np.float32), np.array([0, HIP_Y, HIP_Z], np.float32)
    shL = Rb @ np.array([0, SHOULDER_Y, -SHOULDER_Z], np.float32) + tb
    shR = Rb @ np.array([0, SHOULDER_Y, SHOULDER_Z], np.float32) + tb
    down = lambda L: np.array([0, -L, 0], np.float32)
    R = [Rb, rz(th), rz(th + kn), rz(th), rz(th + kn), rz(au), rz(au + af), rz(au), rz(au + af)]
    T = [tb, hipL, hipL + rz(th) @ down(THIGH), hipR, hipR + rz(th) @ down(THIGH),
         shL, shL + rz(au) @ down(UARM), shR, shR + rz(au) @ down(UARM)]
    Ra, Ta = np.stack(R), np.stack(T)
    Ry = rot_y(psi)
    Mn = np.einsum("ij,kjl->kil", Ry, Ra)
    Tw = s * (Ta @ Ry.T) + base
    pos = np.einsum("nij,nj->ni", (s * Mn)[p.part], p.pts) + Tw[p.part]
    nrm = np.einsum("nij,nj->ni", Mn[p.part], p.nrm)
    return pos, nrm
