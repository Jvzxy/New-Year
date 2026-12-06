"""newyear.py - New Year's Eve in ASCII: fireworks over a glowing skyline, watched by one
lonely guy sitting on a snowy mountain.   (python main.py)

Layers, back to front:  stars -> moon -> fireworks -> skyline / mountain / pines / the guy
(3D point cloud with a z-buffer, lit by the fireworks) -> water reflections -> snow -> text.
Everything is a pure function of t and repeats every `loop` seconds.
"""
import datetime
import math

import numpy as np

from canvas import Canvas, Sky
from figure import COAT, HAT, SKIN, Person, pose_sit, smooth
from geometry import TAU, cloud, merge, unit_sphere

Y_WATER = -2.0            # water level / base of the city
FW_Z = -16.0              # fireworks hang far behind the skyline

# ------------------------------------------------------------------ terrain
def terrain_h(x, z):
    """Height of the mountain at (x, z): a big peak off the left edge and a shoulder to sit on."""
    big = 6.4 * np.exp(-((x + 10.8) / 4.6) ** 2)
    shoulder = 1.7 * np.exp(-((x + 6.0) / 2.7) ** 2)
    zf = np.exp(-((z - 0.8) / 4.3) ** 2)
    bumps = 0.16 * np.sin(1.7 * x + 0.6 * z) + 0.10 * np.sin(3.1 * z - 1.3 * x + 1.0)
    return -4.3 + (big + shoulder + bumps) * zf


def make_mountain(rng, ppu):
    xr, zr = (-11.5, 2.0), (-2.5, 4.4)
    n = int((xr[1] - xr[0]) * (zr[1] - zr[0]) * ppu * 0.42)
    x, z = rng.uniform(*xr, n), rng.uniform(*zr, n)
    y = terrain_h(x, z)
    e = 0.05
    gx = (terrain_h(x + e, z) - terrain_h(x - e, z)) / (2 * e)
    gz = (terrain_h(x, z + e) - terrain_h(x, z - e)) / (2 * e)
    nrm = np.stack([-gx, np.ones(n), -gz], -1) + rng.normal(0, 0.025, (n, 3))
    snow_p = np.clip((y + 3.4) / 2.4, 0, 1) ** 1.2                    # more snow higher up
    snow = rng.random(n) < snow_p
    rock = np.array([0.17, 0.20, 0.30]) * (0.7 + 0.5 * rng.random(n))[:, None]
    white = np.array([0.66, 0.74, 0.90]) * (0.8 + 0.2 * rng.random(n))[:, None]
    col = np.where(snow[:, None], white, rock)
    fade = np.clip((zr[1] - z) / 1.8, 0, 1) * np.clip((xr[1] - x) / 2.6, 0, 1)        # fade out at the edges
    keep = fade > 0.20
    col = col[keep] * fade[keep][:, None]
    return cloud(np.stack([x, y, z], -1)[keep], nrm[keep], col, spec=0.05)


def make_pine(rng, ppu, x, z, h):
    y0 = float(terrain_h(np.float32(x), np.float32(z)))
    parts = []
    for i in range(4):                                                # four stacked skirts
        yb = y0 + h * (0.12 + 0.20 * i)
        hh, R = h * 0.40, h * (0.36 - 0.07 * i)
        n = max(30, int(math.pi * R * math.hypot(R, hh) * ppu))
        s = np.sqrt(rng.random(n))
        phi = rng.uniform(0, TAU, n)
        pos = np.stack([R * s * np.cos(phi), yb + hh * (1 - s) - 0.05 * s * s, R * s * np.sin(phi)], -1)
        pos += np.array([x, 0.0, z])
        nrm = np.stack([hh * np.cos(phi), np.full(n, R), hh * np.sin(phi)], -1) + rng.normal(0, 0.3, (n, 3))
        col = np.array([0.03, 0.15, 0.10]) * (0.6 + 0.7 * rng.random(n))[:, None]
        c = cloud(pos, nrm, col, spec=0.03)
        dust = (rng.random(n) < 0.16) & (nrm[:, 1] > 0.4)             # snow on the branches
        c["col"][dust] = (0.8, 0.88, 1.0)
        parts.append(c)
    return merge(parts)


# --------------------------------------------------------------------- city
WINDOWS = [(1.00, 0.84, 0.45), (1.00, 0.93, 0.70), (0.65, 0.88, 1.00)]


def tube_up(rng, ppu, x, z, y0, y1, r0, r1, col, spec=0.1):
    L = y1 - y0
    n = max(20, int(math.pi * (r0 + r1) * L * ppu))
    t, a = rng.random(n), rng.uniform(0, TAU, n)
    r = r0 + (r1 - r0) * t
    pos = np.stack([x + r * np.cos(a), y0 + L * t, z + r * np.sin(a)], -1)
    nrm = np.stack([np.cos(a), np.full(n, (r0 - r1) / L), np.sin(a)], -1)
    return cloud(pos, nrm, col, spec=spec)


def glow_ball(rng, ppu, centre, r, col, amp=0.9, cyc=0, ph=math.pi / 2):
    n = max(20, int(4 * math.pi * r * r * ppu))
    u = unit_sphere(rng, n)
    return cloud(np.asarray(centre) + r * u, u, col, spec=0.3, amp=amp, cyc=cyc, ph=ph)


def make_building(rng, ppu, x, z, w, h, d, body, roof, lit_p=0.42):
    y0, y1 = Y_WATER, Y_WATER + h
    parts = []
    n = max(30, int(w * h * ppu))                                     # front wall
    px, py = rng.uniform(x - w / 2, x + w / 2, n), rng.uniform(y0, y1, n)
    nrm = np.stack([rng.normal(0, 0.03, n), rng.normal(0, 0.03, n), np.ones(n)], -1)
    parts.append(cloud(np.stack([px, py, np.full(n, z + d / 2)], -1), nrm,
                       np.asarray(body) * (0.85 + 0.3 * rng.random(n))[:, None], spec=0.05))
    for sx in (-1, 1):                                                # thin side walls
        n = max(10, int(d * h * ppu * 0.6))
        pz, py = rng.uniform(z - d / 2, z + d / 2, n), rng.uniform(y0, y1, n)
        nrm = np.stack([np.full(n, float(sx)), rng.normal(0, 0.06, n), rng.normal(0, 0.1, n)], -1)
        parts.append(cloud(np.stack([np.full(n, x + sx * w / 2), py, pz], -1), nrm,
                           np.asarray(body) * 0.8 * (0.7 + 0.6 * rng.random(n))[:, None], spec=0.03))
    gx = np.arange(x - w / 2 + 0.16, x + w / 2 - 0.10, 0.27)         # windows: a grid of lit points
    gy = np.arange(y0 + 0.22, y1 - 0.14, 0.46)
    if len(gx) and len(gy):
        GX, GY = [a.ravel() for a in np.meshgrid(gx, gy)]
        lit = rng.random(len(GX)) < lit_p
        GX, GY = GX[lit], GY[lit]
        m = len(GX)
        col = np.array(WINDOWS)[rng.choice(3, m, p=[0.65, 0.2, 0.15])]
        blink = rng.random(m) < 0.18
        parts.append(cloud(np.stack([GX, GY, np.full(m, z + d / 2 + 0.03)], -1),
                           np.tile([0.0, 0.0, 1.0], (m, 1)), col, spec=-1.0,
                           amp=np.where(blink, 0.95, 0.75), cyc=np.where(blink, rng.integers(1, 4, m), 0),
                           ph=np.where(blink, rng.uniform(0, TAU, m), math.pi / 2)))
    if roof == "spire":
        hh = rng.uniform(0.7, 1.4)
        parts.append(tube_up(rng, ppu, x, z, y1, y1 + hh, 0.035, 0.012, (0.5, 0.52, 0.6)))
        parts.append(glow_ball(rng, ppu, (x, y1 + hh, z), 0.05, (1.0, 0.15, 0.15), 1.0,
                               int(rng.integers(2, 4)), rng.uniform(0, TAU)))
    elif roof == "step":
        parts.append(_lift(make_building(rng, ppu, x, z, w * 0.55, h * 0.22, d * 0.7, body, "flat", lit_p), h))
    return merge(parts)


def _lift(c, dy):
    c = {k: v.copy() for k, v in c.items()}
    c["pos"][:, 1] += dy
    return c


def make_city(rng, ppu):
    parts = []
    layers = [  # z, buildings, height range, x range, body colour
        (-10.0, 14, (2.6, 6.4), (-7.0, 12.5), (0.20, 0.26, 0.45)),
        (-7.5, 12, (1.4, 5.0), (-6.0, 12.0), (0.12, 0.16, 0.30)),
        (-5.4, 11, (0.5, 3.3), (-4.5, 11.5), (0.06, 0.08, 0.17)),
    ]
    for z, count, (h0, h1), (x0, x1), body in layers:
        xs = np.linspace(x0, x1, count) + rng.normal(0, 0.15, count)
        for x in xs:
            if rng.random() < 0.10:
                continue                                              # a gap in the skyline
            w = rng.uniform(0.70, 1.15) * (x1 - x0) / count * 0.80
            h = rng.uniform(h0, h1)
            roof = rng.choice(["flat", "spire", "step"], p=[0.45, 0.30, 0.25])
            tone = np.array(body) * rng.uniform(0.7, 1.5)
            parts.append(make_building(rng, ppu * 0.5, float(x), z, float(w), float(h), 0.8, tone, roof))
    # the radio tower with observation decks and a red beacon
    tx, tz = 5.6, -9.0
    parts.append(tube_up(rng, ppu, tx, tz, Y_WATER, Y_WATER + 8.2, 0.22, 0.05, (0.62, 0.64, 0.72), 0.2))
    parts.append(glow_ball(rng, ppu, (tx, Y_WATER + 4.4, tz), 0.30, (0.95, 0.85, 0.6), 0.55))
    parts.append(glow_ball(rng, ppu, (tx, Y_WATER + 5.9, tz), 0.20, (0.95, 0.85, 0.6), 0.55))
    parts.append(glow_ball(rng, ppu, (tx, Y_WATER + 8.25, tz), 0.07, (1.0, 0.12, 0.12), 1.0, 3, 0.0))
    return merge(parts)


# -------------------------------------------------------------------- guy
def make_guy(rng, ppu, hood=(0.46, 0.52, 0.78)):
    spec = dict(h=2.1, off=(0, 0), role="idle", coat=9, pants=0, skin=1, hair=0, hat="beanie",
                long=False, scarf=0)
    p = Person(rng, ppu, spec)
    p.col = p.col.copy()
    jit = (0.9 + 0.2 * rng.random(int((p.mat == HAT).sum())))[:, None]
    p.col[p.mat == HAT] = np.array([0.85, 0.14, 0.20]) * jit           # red beanie
    jit = (0.9 + 0.2 * rng.random(int((p.mat == COAT).sum())))[:, None]
    p.col[p.mat == COAT] = np.array(hood) * jit                          # pale blue hoodie
    return p


# --------------------------------------------------------------- fireworks
COL = dict(gold=(1.0, 0.76, 0.28), red=(1.0, 0.22, 0.26), cyan=(0.25, 0.88, 1.0), green=(0.35, 1.0, 0.5),
           magenta=(1.0, 0.30, 0.90), blue=(0.35, 0.55, 1.0), white=(1.0, 1.0, 1.0), orange=(1.0, 0.50, 0.15),
           pink=(1.0, 0.55, 0.75))
# kind: (particles, radius, drag, gravity, life, trail samples, trail dt)
KINDS = dict(peony=(120, 3.8, 1.8, 0.8, 2.4, 5, 0.05), double=(150, 4.0, 1.8, 0.8, 2.5, 5, 0.05),
             ring=(70, 3.6, 1.8, 0.7, 2.2, 5, 0.05), willow=(140, 3.4, 2.2, 1.5, 3.6, 8, 0.07),
             heart=(90, 3.0, 1.8, 0.4, 2.5, 5, 0.05), crackle=(130, 4.2, 1.8, 0.8, 2.3, 4, 0.05))
# (launch time as a fraction of the loop, x, y, kind, colour 1, colour 2)
SHOW = [
    (0.02, 4.0, 3.4, "peony", "gold", "white"), (0.09, 9.5, 2.8, "ring", "cyan", "white"),
    (0.15, 1.5, 3.9, "double", "red", "gold"), (0.22, 11.0, 4.0, "willow", "gold", "gold"),
    (0.29, 6.5, 2.4, "crackle", "white", "white"), (0.36, 2.5, 3.0, "peony", "magenta", "pink"),
    (0.43, 8.0, 3.8, "heart", "red", "pink"), (0.50, 12.5, 3.0, "peony", "green", "white"),
    (0.57, 3.5, 4.2, "willow", "gold", "gold"), (0.64, 10.0, 2.6, "double", "blue", "cyan"),
    (0.70, 5.5, 3.4, "ring", "magenta", "white"), (0.76, 0.0, 3.0, "peony", "orange", "gold"),
    (0.83, 2.0, 3.6, "crackle", "white", "white"), (0.855, 9.0, 3.2, "willow", "gold", "gold"),
    (0.88, 5.0, 4.2, "double", "red", "gold"), (0.905, 11.5, 3.6, "peony", "cyan", "white"),
    (0.93, 7.0, 3.0, "peony", "magenta", "gold"),
]
RISE = 0.9                                                            # seconds a rocket climbs
FW_RAMP = ".'`:;+*oO#@"


class Burst:
    def __init__(self, rng, spec):
        self.frac, self.x, self.y, self.kind, c1, c2 = spec
        self.c1, self.c2 = np.array(COL[c1], np.float32), np.array(COL[c2], np.float32)
        n, R, self.k, self.g, self.life, self.J, self.dt = KINDS[self.kind]
        if self.kind == "ring":
            phi = np.linspace(0, TAU, n, endpoint=False)
            a = rng.uniform(0.3, 1.2)
            d = np.stack([np.cos(phi), np.sin(phi) * math.cos(a), np.sin(phi) * math.sin(a)], -1)
        elif self.kind == "heart":
            th = np.linspace(0, TAU, n, endpoint=False)
            hx = 16 * np.sin(th) ** 3
            hy = 13 * np.cos(th) - 5 * np.cos(2 * th) - 2 * np.cos(3 * th) - np.cos(4 * th)
            d = np.stack([hx / 17.0, (hy + 2.0) / 17.0, rng.normal(0, 0.03, n)], -1)
        else:
            d = unit_sphere(rng, n).astype(np.float64)
        self.dirs = d.astype(np.float32)
        sp = R * self.k * (0.88 + 0.24 * rng.random(n))
        self.use2 = np.zeros(n, bool)
        if self.kind == "double":
            self.use2 = rng.random(n) < 0.45
            sp = np.where(self.use2, sp * 0.52, sp)
        self.speed = sp.astype(np.float32)
        self.cyc = rng.integers(60, 120, n).astype(np.float32)        # fast twinkle for crackle
        self.ph = rng.uniform(0, TAU, n).astype(np.float32)
        self.launch_x = self.x + rng.uniform(-1.2, 1.2)


class Fireworks:
    def __init__(self, loop, seed=7):
        rng = np.random.default_rng(seed + 21)
        self.loop = loop
        self.bursts = [Burst(rng, s) for s in SHOW]

    def launched(self, t):
        tl = t % self.loop
        return sum(1 for b in self.bursts if b.frac * self.loop <= tl)

    def sample(self, t):
        """Particles at time t -> (world pos (M,3), brightness (M,), colour (M,3), flashes, tint)."""
        P, B, C, flashes = [], [], [], []
        tint = np.zeros(3, np.float32)
        for b in self.bursts:
            tau = (t - b.frac * self.loop) % self.loop
            if tau < RISE:                                            # rocket climbing
                for j in range(8):
                    tj = tau - j * 0.035
                    if tj < 0:
                        break
                    u = tj / RISE
                    P.append([[b.launch_x + (b.x - b.launch_x) * u, -2.4 + (b.y + 2.4) * (1 - (1 - u) ** 2), FW_Z]])
                    B.append([0.9 * (1 - j / 8)])
                    C.append([[1.0, 0.8, 0.5]])
                continue
            tp = tau - RISE
            if tp > b.life:
                continue
            life = max(0.0, 1 - tp / b.life) ** 1.4
            col1 = np.where(b.use2[:, None], b.c2, b.c1)             # (N,3)
            mix = min(1.0, tp / 0.45)
            ember = min(1.0, max(0.0, (0.35 - life) / 0.35)) * 0.6
            for j in range(b.J):
                tj = tp - j * b.dt
                if tj < 0:
                    break
                disp = b.dirs * (b.speed * (1 - math.exp(-b.k * tj)) / b.k)[:, None]
                pos = np.array([b.x, b.y, FW_Z], np.float32) + disp
                pos[:, 1] -= 0.5 * b.g * tj * tj
                fade = (1 - j / b.J) ** 1.3
                bri = np.full(len(pos), life * fade + 1.2 * math.exp(-tp / 0.10) * fade, np.float32)
                if b.kind == "crackle":
                    bri *= 0.30 + 0.70 * (0.5 + 0.5 * np.sin(TAU * b.cyc * t / self.loop + b.ph))
                col = (np.array([1, 1, 1], np.float32) * (1 - mix) + col1 * mix) * (1 - ember) \
                    + np.array([1.0, 0.35, 0.10], np.float32) * ember
                P.append(pos)
                B.append(bri)
                C.append(col)
            c = b.c1
            tint += c * (math.exp(-tp / 0.45) * 1.0 + 0.30 * life)
            if tp < 0.22:
                flashes.append((np.array([b.x, b.y, FW_Z], np.float32), 1 - tp / 0.22, c))
        if not P:
            return np.zeros((0, 3), np.float32), np.zeros(0, np.float32), np.zeros((0, 3), np.float32), flashes, tint
        return (np.concatenate([np.asarray(p, np.float32).reshape(-1, 3) for p in P]),
                np.concatenate([np.asarray(b_, np.float32).ravel() for b_ in B]),
                np.concatenate([np.asarray(c_, np.float32).reshape(-1, 3) for c_ in C]),
                flashes, np.clip(tint, 0, 1.4))


# ------------------------------------------------------------------ numbers
FONT = {"0": ["###", "# #", "# #", "# #", "###"], "1": [" # ", "## ", " # ", " # ", "###"],
        "2": ["###", "  #", "###", "#  ", "###"], "3": ["###", "  #", "###", "  #", "###"],
        "4": ["# #", "# #", "###", "  #", "  #"], "5": ["###", "#  ", "###", "  #", "###"],
        "6": ["###", "#  ", "###", "# #", "###"], "7": ["###", "  #", "  #", "  #", "  #"],
        "8": ["###", "# #", "###", "# #", "###"], "9": ["###", "# #", "###", "  #", "###"]}


def next_new_year():
    today = datetime.date.today()
    ny = datetime.date(today.year + (0 if (today.month, today.day) == (1, 1) else 1), 1, 1)
    return ny, (ny - today).days


# ----------------------------------------------------------------- renderer
class NewYearRenderer(Canvas):
    def __init__(self, width, height, font_size=None, font_path=None, seed=7,
                 caption="@yourname.ascii", loop=24.0, shift=0.0, hud=True, tilt=0.08, **_):
        self._setup_canvas(width, height, font_size, font_path, loop, caption, hud, tilt)
        self.cam = 22.0
        self.Mt = self._matrix(0.0)
        self.scale_r = self.rows / 9.2
        self.scale_c = self.scale_r * self.ch / self.cw
        self.cx, self.cy = self.cols * (0.5 + shift), self.rows * 0.52
        self.ramp_fw = np.array([self.cmap[c] for c in FW_RAMP])
        self.ramp_guy = np.array([self.cmap[c] for c in ":;+=ox*#%&8B@"])
        self.ramp_soft = np.array([self.cmap[c] for c in ".,:;-~=+*#%"])     # calm glyphs for big surfaces
        self.ramp_win = np.array([self.cmap[c] for c in ".:=+#"])           # window lights

        rng = np.random.default_rng(seed)
        ppu = 5.0 * self.scale_r * self.scale_c
        parts = [make_city(rng, ppu), make_mountain(rng, ppu)]
        for _ in range(16):                                           # pines on the slopes
            x, z = rng.uniform(-10.5, -0.8), rng.uniform(-1.0, 4.5)
            if abs(x + 4.6) < 1.3 and abs(z - 1.2) < 1.3:
                continue
            parts.append(make_pine(rng, ppu * 0.55, x, z, rng.uniform(0.8, 2.3)))
        self.S = merge(parts)
        self.S_pos = self.S["pos"] @ self.Mt.T                        # camera tilt is constant
        self.S_nrm = self.S["nrm"] @ self.Mt.T
        self.S_face = self.S_nrm[:, 2] > -0.3

        self.guy = make_guy(rng, 4.0 * self.scale_r * self.scale_c)
        self.guy_xz = (-4.6, 1.2)
        gy = float(terrain_h(np.float32(self.guy_xz[0]), np.float32(self.guy_xz[1])))
        self.guy_base = np.array([self.guy_xz[0], gy - 0.4 * self.guy.s, self.guy_xz[1]], np.float32)
        self.guy_head = (self.guy.mat == SKIN) & (self.guy.part == 0)
        self.fw = Fireworks(self.loop, seed)
        self.sky = Sky(self.rows, self.cols, self.loop, np.random.default_rng(seed + 1))
        self.dither = np.random.default_rng(seed + 2).random((self.rows, self.cols, 3)).astype(np.float32)
        self.moon_dir = np.array([-0.4, 0.6, 0.7], np.float32) / np.linalg.norm([-0.4, 0.6, 0.7])
        self.fw_dir = np.array([0.35, 0.25, -0.9], np.float32) / np.linalg.norm([0.35, 0.25, -0.9])
        h = self.moon_dir + np.array([0, 0, 1], np.float32)
        self.half = h / np.linalg.norm(h)
        rw, _ = self._project((np.array([[0.0, Y_WATER, -5.4]], np.float32) @ self.Mt.T))
        self.r_water = int(rw[0])
        ny, self.days = next_new_year()
        self.year = ny.year

    # --------------------------------------------------------------- pieces
    def _moon(self, ci, cc):
        r0, c0, R = int(self.rows * 0.17), int(self.cols * 0.30), max(3, int(self.rows * 0.085))
        rr, c_ = np.mgrid[r0 - R - 1:r0 + R + 2, c0 - 2 * R - 2:c0 + 2 * R + 3]
        dy, dx = (rr - r0) / R, (c_ - c0) / (2.0 * R)
        d2 = dx * dx + dy * dy
        ok = (d2 <= 1) & (rr >= 0) & (rr < self.rows) & (c_ >= 0) & (c_ < self.cols)
        z = np.sqrt(np.clip(1 - d2, 0, 1))
        lum = np.clip(-0.4 * dx - 0.5 * dy + 0.7 * z, 0, 1) * 0.55 + 0.22
        lum *= 0.80 + 0.20 * (0.5 + 0.5 * np.sin(9 * dx + 2.0) * np.sin(8 * dy + 1.0))     # craters
        ci[rr[ok], c_[ok]] = self.ramp_soft[(np.clip(lum[ok] * 1.15, 0, 1) * (len(self.ramp_soft) - 1)).astype(int)]
        cc[rr[ok], c_[ok]] = (np.array([232, 232, 212], np.float32) * (0.45 + 0.55 * lum[ok])[:, None])

    def _fireworks(self, ci, cc, t, dx):
        P, B, C, flashes, tint = self.fw.sample(t)
        if len(P):
            view = (P - np.array([dx, 0, 0], np.float32)) @ self.Mt.T
            row, col = self._project(view)
            ok = (row >= 0) & (row < self.rows) & (col >= 0) & (col < self.cols) & (B > 0.02)
            row, col, b, c = row[ok], col[ok], np.clip(B[ok], 0, 1), C[ok]
            cell = row * self.cols + col
            order = np.argsort(cell + (1 - b) * 0.999)                 # brightest sample wins a cell
            cs = cell[order]
            first = np.ones(len(cs), bool)
            first[1:] = cs[1:] != cs[:-1]
            o = order[first]
            gl = self.ramp_fw[np.minimum((b[o] * len(FW_RAMP)).astype(int), len(FW_RAMP) - 1)]
            ci[row[o], col[o]] = gl
            cc[row[o], col[o]] = np.clip(c[o] * (0.30 + 0.95 * b[o][:, None]), 0, 1) * 255
        return flashes, tint

    def _paint_ny(self, ci, cc, r, c, n, spec, e, base, z, tint, ramp=None, amb=0.10, gb=0.0):
        if len(r) == 0:
            return
        moon = np.clip(n @ self.moon_dir, 0, 1)
        fwd = np.clip(0.35 + 0.65 * (n @ self.fw_dir), 0, 1)           # faces the fireworks
        sp = np.clip(n @ self.half, 0, 1) ** 24 * np.maximum(spec, 0)
        lum_amb = amb + 0.62 * moon
        glow = fwd * float(tint.max())
        lum = np.clip(lum_amb + 0.9 * glow + sp + 0.8 * e, 0, 1)
        haze = np.clip((-z - 2.0) / 14.0, 0, 0.6)[:, None]             # distance fades into the haze
        color = base * (0.20 + 0.90 * lum_amb[:, None]) + base * (fwd[:, None] * tint[None, :]) * 1.3
        color += e[:, None] * (0.60 * base + 0.15) + sp[:, None] * 0.3
        color = color * (1 - haze) + np.array([0.15, 0.20, 0.36], np.float32) * haze     # lit night haze
        ramp = self.ramp if ramp is None else ramp
        gb = gb * (1.0 - 0.8 * np.clip((-z - 5.0) / 6.0, 0, 1)) if np.ndim(gb) == 0 and gb else gb
        lum_g = np.clip(lum * 0.8 + gb, 0, 1)                           # glyph density (colour is unchanged)
        ci[r, c] = ramp[(lum_g * (len(ramp) - 1)).astype(int)]
        cc[r, c] = np.clip(color, 0, 1) * 255

    def _water(self, ci, cc, t):
        rw, rows, cols = self.r_water, self.rows, self.cols
        D = rows - rw - 1
        if D <= 0:
            return
        sh = np.sin(0.8 * np.arange(cols)[None, :] + 1.9 * np.arange(rw + 1, rows)[:, None] + TAU * 3 * t / self.loop)
        ripple = sh * np.sin(0.3 * np.arange(cols)[None, :] - 0.7 * np.arange(rw + 1, rows)[:, None])
        for d in range(1, D + 1):
            row = rw + d
            src = rw - int(round(d * 1.35))
            if src < 0:
                break
            wob = int(round(1.3 * math.sin(TAU * 2 * t / self.loop + d * 0.9)))
            srcc = np.roll(cc[src], wob, axis=0)
            bright = srcc.max(axis=1)
            empty = ci[row] == 0
            m = (bright > 75) & empty
            ci[row][m] = self.cmap["|" if d % 2 else ":"]
            cc[row][m] = srcc[m] * (0.42 * (1 - d / (D + 4)))
            wave = empty & ~m & (ripple[d - 1] > 0.86)
            ci[row][wave] = self.cmap["~"]
            cc[row][wave] = (38, 56, 92)

    def _bubble(self, ci, cc, t, hr, hc):
        """The little thought cloud above the guy."""
        a = smooth((0.5 + 0.5 * math.sin(TAU * t / self.loop * 2 - 0.6)) * 2.2 - 0.3)   # fades in and out
        if a < 0.05:
            return
        face = ":(" if (t / self.loop * 4) % 1 < 0.5 else ":'("
        col = np.array([185, 200, 235], np.float32) * a
        r0, c0 = hr - 7, hc + 3
        art = [("  .-~~~~-.  ", 0), (" (  " + face.ljust(4) + "   ) ", 1), ("  `-.__.-'  ", 0)]
        for i, (line, _) in enumerate(art):
            self._text(ci, cc, r0 + i, c0, line, col)
        self._text(ci, cc, r0 + 3, c0 + 1, "o", col)
        self._text(ci, cc, r0 + 4, c0 - 1, ".", col * 0.8)

    def _finale(self, ci, cc, t):
        """The year, glowing in the sky at the end of every loop."""
        f = (t % self.loop) / self.loop
        a = smooth((f - 0.84) / 0.03) * (1 - smooth((f - 0.96) / 0.03))
        if a < 0.02:
            return
        txt = str(self.year)
        gw, gh, sx, sy = 3, 5, 3, 2
        total_w = len(txt) * gw * sx + (len(txt) - 1) * 2
        c0, r0 = int(self.cols * 0.5 - total_w / 2), int(self.rows * 0.07)
        pulse = 0.8 + 0.2 * math.sin(TAU * 6 * t / self.loop)
        rng = np.random.default_rng(int((t % self.loop) * 8))            # loop-safe shimmer
        for k, ch in enumerate(txt):
            for ry, line in enumerate(FONT[ch]):
                for rx, px in enumerate(line):
                    if px != "#":
                        continue
                    for by in range(sy):
                        for bx in range(sx):
                            rr, cc_ = r0 + ry * sy + by, c0 + k * (gw * sx + 2) + rx * sx + bx
                            if 0 <= rr < self.rows and 0 <= cc_ < self.cols:
                                ci[rr, cc_] = self.cmap["@" if rng.random() < 0.55 else "#"]
                                cc[rr, cc_] = np.array([255, 205, 95], np.float32) * a * pulse
        msg = "H A P P Y   N E W   Y E A R"
        self._text(ci, cc, r0 + gh * sy + 2, int(self.cols * 0.5 - len(msg) / 2), msg,
                   np.array([235, 225, 200], np.float32) * a)

    def _hud_ny(self, ci, cc, t):
        dim = (95, 105, 125)
        left, r0 = 4, 3
        self._text(ci, cc, r0, left, self.caption, (150, 162, 190))
        self._text(ci, cc, r0 + 2, left, f"fireworks {self.fw.launched(t):2d}/{len(self.fw.bursts)}", dim)
        self._text(ci, cc, r0 + 3, left, "people next to me 0", dim)
        self._text(ci, cc, r0 + 4, left, "mood :(", dim)
        self._text(ci, cc, r0 + 5, left, "happy new year!" if self.days == 0 else
                   f"{self.year} in {self.days} days", dim)
        timer = f"t {t % self.loop:05.2f}s"
        c = self.cols - len(timer) - 4
        self._text(ci, cc, 3, c, timer, (150, 162, 190))
        self._text(ci, cc, 3, c - 2, "*", (235, 70, 70) if int(t * 2) % 2 == 0 else (110, 40, 40))

    # ---------------------------------------------------------------- frame
    def cells(self, t):
        ci = np.zeros((self.rows, self.cols), np.int32)
        cc = np.zeros((self.rows, self.cols, 3), np.float32)
        put = self._put_factory(ci, cc)
        dx = 0.30 * math.sin(TAU * t / self.loop)                     # slow camera drift -> parallax

        self.sky.stars(t, put)
        self.sky.snow(t, 1, put)
        self._moon(ci, cc)
        flashes, tint = self._fireworks(ci, cc, t, dx)

        # ---- 3D: city, mountain, pines and the guy (one z-buffer)
        lean = 0.22 + 0.03 * math.sin(TAU * 3 * t / self.loop)         # slow, sad breathing
        psi = math.atan2(0.83, 0.55)                                   # facing the city, away from us
        gp, gn = pose_sit(self.guy, self.guy_base, psi, lean)
        gp, gn = gp @ self.Mt.T, gn @ self.Mt.T
        off = np.array([dx, 0, 0], np.float32)
        pos = np.concatenate([self.S_pos - off, gp - off])
        Ns = len(self.S_pos)
        facing = np.concatenate([self.S_face, gn[:, 2] > -0.3])
        row, col = self._project(pos)
        ok = facing & (row >= 0) & (row < self.rows) & (col >= 0) & (col < self.cols)
        ids = np.nonzero(ok)[0]
        cell = row[ids] * self.cols + col[ids]
        z = pos[ids, 2].astype(np.float64)
        order = np.argsort(cell + (z.max() - z) / (z.max() - z.min() + 1e-6) * 0.999)
        cs = cell[order]
        first = np.ones(len(cs), bool)
        first[1:] = cs[1:] != cs[:-1]
        sel = ids[order[first]]

        S = self.S
        i = sel[sel < Ns]
        e = S["amp"][i] * (0.5 + 0.5 * np.sin(TAU * S["cyc"][i] * t / self.loop + S["ph"][i]))
        win = S["spec"][i] < 0
        for m, ramp, gb, amb in ((~win, self.ramp_soft, 0.42, 0.16), (win, self.ramp_win, 0.0, 0.10)):
            k = i[m]
            self._paint_ny(ci, cc, row[k], col[k], self.S_nrm[k], S["spec"][k], e[m], S["col"][k], pos[k, 2],
                           tint, ramp=ramp, gb=gb, amb=amb)
        i = sel[sel >= Ns]
        j = i - Ns
        G = self.guy
        self._paint_ny(ci, cc, row[i], col[i], gn[j], G.spec[j], np.zeros(len(j), np.float32), G.col[j],
                       pos[i, 2], tint, ramp=self.ramp_guy, amb=0.34)

        self._water(ci, cc, t)
        self.sky.snow(t, 2, put)

        # ---- burst flashes, the thought bubble, the year
        for wp, f, c in flashes:
            fr, fc = self._project(((wp - np.array([dx, 0, 0], np.float32)) @ self.Mt.T)[None, :])
            self._burst_flash(ci, put, int(fr[0]), int(fc[0]), f, np.asarray(c, np.float32))
        hp = gp[self.guy_head].mean(axis=0) - off
        hr, hc = self._project(hp[None, :])
        self._bubble(ci, cc, t, int(hr[0]), int(hc[0]))
        self._finale(ci, cc, t)
        if self.hud_on:
            self._hud_ny(ci, cc, t)
        return ci, cc

    def _burst_flash(self, ci, put, r0, c0, f, color):
        col = (np.array([1, 1, 1], np.float32) * 0.5 + color * 0.5) * 255
        put([r0], [c0], "*", col)
        L = 2 + int(round(5 * f))
        for k in range(1, L + 1):
            b = f * (1 - (k - 1) / (L + 1))
            for (rr, cc_, g) in ((r0 - k, c0, "|"), (r0 + k, c0, "|"), (r0, c0 - 2 * k, "-"), (r0, c0 + 2 * k, "-")):
                if 0 <= rr < self.rows and 0 <= cc_ < self.cols and ci[rr, cc_] == 0:
                    put([rr], [cc_], g, col * b)
