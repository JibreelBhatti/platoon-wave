"""Looping GIFs for the presentation, each making one point in 5-7 s. None is a result unless it says so.

    jam       a phantom traffic jam with time jumps: the paper's own driver model and simulator (Sec. 2-4),
              22 cars on a 300 m ring and one brief brake tap, unrolled onto a straight road. Real model output.
    platoon   platooning: the follower drafts; a car cuts into the gap, the follower drops back and the link
              breaks (illustration)
    absorb    wave absorption: two lanes meet the same stop-and-go wave, ordinary vs absorbing truck, with bars
              for the fuel the cars behind burn (toy speeds through the paper's affine fuel model; illustration)
    union     one kit, two modes: the pair drafts in flowing traffic; in a wave the lead truck eases off and hangs
              back from the braking traffic ahead, the platoon unlinks below 40 mph and re-links after; the
              bar's parts are in proportion to the corridor CO2 saved by each (results/tables/s11_matching_summary.csv)
    standard  the shared standard: equipped trucks of three fleets in two lanes; nose-to-tail platoons in the same
              lane, within each fleet vs across fleets, with a bar for the platoons on the road (illustration)

Run from the repo root: python3 scripts/slides_gifs.py [name ...]   (union needs s11_matching.py's summary)
Outputs: results/figures/slides/gif_<name>.gif (loops forever) and gif_<name>_end.png.
"""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Circle, FancyArrow, Rectangle  # noqa: E402

from platoonwave import config  # noqa: E402
from platoonwave.energy import CAR_ENERGY_AFFINE, TRUCK_ENERGY_AFFINE, wheel_power  # noqa: E402
from platoonwave.microsim import Perturbation, simulate_ring  # noqa: E402

FPS = 12
ORANGE, BLUE, TEAL, PURPLE = "#f47230", "#257de0", "#2a9d8f", "#7b5ea7"
INK, INK_2, ROAD, BG = "#14213d", "#5b6475", "#e6e2d6", "#fbfbf8"
VEH, BRAKE, GOOD = "#9aa0aa", "#d62828", "#2a9d8f"
OUT = config.FIGURES / "slides"


def save(fig, update, n_frames: int, name: str, dpi: int = 72) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    anim = FuncAnimation(fig, update, frames=n_frames, blit=False)
    anim.save(OUT / f"gif_{name}.gif", dpi=dpi, writer=PillowWriter(fps=FPS))
    update(n_frames - 1)
    fig.savefig(OUT / f"gif_{name}_end.png", dpi=dpi, facecolor=BG)
    plt.close(fig)
    size = (OUT / f"gif_{name}.gif").stat().st_size / 1e6
    print(f"wrote gif_{name}.gif ({n_frames} frames, {size:.1f} MB)")


def shade(base: str, f: float) -> tuple:
    """Blend a colour toward brake-red; f = 0 keeps it, f = 1 is red."""
    f = float(np.clip(f, 0, 1))
    return tuple((1 - f) * np.array(to_rgb(base)) + f * np.array(to_rgb(BRAKE)))


# ---------------------------------------------------------------------------------------------------
def _scroll_road(ax, x0, x1, y0, h):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, h, color=ROAD, zorder=0))
    dashes = [ax.add_patch(Rectangle((0, y0 + h / 2 - 0.12), 4.0, 0.24, color="#ffffff", zorder=1))
              for _ in range(int((x1 - x0) / 12) + 2)]
    return dashes


def _place_dashes(dashes, x0, x1, offset):
    span = x1 - x0
    for i, d in enumerate(dashes):
        d.set_x(x0 + np.mod(i * 12.0 - offset, span + 12) - 6)


def jam() -> None:
    """A phantom jam in about 7 s, with time jumps. The paper's own driver model and simulator (Sec. 2-4):
    22 cars on a 300 m ring, one brief brake tap, unrolled onto a straight road (a car leaving on the right
    re-enters on the left)."""
    n, length, dt = 22, 300.0, 0.1
    res = simulate_ring([config.CAR] * n, length, 420.0, dt=dt, perturb=Perturbation(0, 10.0, 2.0, 1.0),
                        record_every=1)
    acc = np.gradient(res.v, dt, axis=0)
    v_ref = float(res.v[0, 0])                       # the evenly spaced cars' common speed
    car_len = config.CAR.length
    # (sim start, sim end, GIF frames, note); the jumps between phases are labelled on screen
    phases = [(0.0, 9.0, 14, "evenly spaced, all at the same speed"),
              (9.0, 15.0, 16, "one driver taps the brakes"),
              (60.0, 75.0, 12, "each driver behind brakes a little harder"),
              (360.0, 392.0, 42, "stop-and-go, with no bottleneck and no crash")]
    frames, which = [], []
    for p, (a, b, nf, _) in enumerate(phases):
        frames += list(np.round(np.linspace(a, b, nf) / dt).astype(int))
        which += [p] * nf
    jumps = {2: "+ 45 s", 3: "+ 5 min"}

    fig = plt.figure(figsize=(14, 3.6), facecolor=BG)
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96])
    ax.set_xlim(-4, length + 4)
    ax.set_ylim(-5.2, 6.2)
    ax.axis("off")
    ax.add_patch(Rectangle((-4, -1.6), length + 8, 3.2, color=ROAD, zorder=0))
    band = [ax.add_patch(Rectangle((0, -1.6), 0, 3.2, color=BRAKE, alpha=0.18, zorder=1)) for _ in range(n)]
    bodies = [ax.add_patch(Rectangle((0, -0.75), car_len * 1.6, 1.5, color=VEH, zorder=3)) for _ in range(n)]
    lights = [ax.add_patch(Rectangle((0, -0.95), 1.6, 1.9, color=BRAKE, zorder=4, visible=False)) for _ in range(n)]
    clock = ax.text(-2, 5.6, "", fontsize=26, weight="bold", color=INK, va="top")
    note = ax.text(34, 5.25, "", fontsize=20, color=INK, va="top")
    tap = ax.text(0, 2.1, "", fontsize=17, color=BRAKE, weight="bold", ha="center")
    flash = ax.text(length / 2, 0, "", fontsize=34, weight="bold", color=INK, ha="center", va="center", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.35", fc=BG, ec=INK_2, lw=1.5))
    cars_dir = ax.text(-2, -2.3, "", fontsize=17, color=INK_2, va="top")
    jam_dir = ax.text(0, -2.3, "", fontsize=17, color=BRAKE, weight="bold", va="top", ha="center")
    start_of = {p: which.index(p) for p in jumps}

    def update(f):
        k, p = frames[f], which[f]
        x = np.mod(res.x[k], length)
        v = res.v[k]
        for j in range(n):
            w = car_len * 1.6
            bodies[j].set_x(x[j] - w)
            bodies[j].set_color(shade(VEH, 1.3 * (v_ref - v[j]) / v_ref))
            lights[j].set_x(x[j] - w - 0.8)
            lights[j].set_visible(bool(acc[k, j] < -0.4))
            slow = v[j] < 1.5
            band[j].set_x(x[j] - 9)
            band[j].set_width(12)
            band[j].set_visible(bool(slow))
        t = res.t[k]
        clock.set_text(f"{int(t // 60)}:{int(t % 60):02d}")
        note.set_text(phases[p][3])
        tap.set_text("tap" if p == 1 and t < 13 else "")
        tap.set_position((x[0] - car_len * 0.8, 2.1))
        flash.set_text(jumps[p] if p in jumps and f - start_of[p] < 6 else "")
        flash.set_visible(bool(flash.get_text()))
        if p == 3:
            cars_dir.set_text("cars move forward  →")
            slow = np.where(v < 1.5)[0]
            if len(slow):
                xs = x[slow]
                centre = float(np.angle(np.exp(1j * 2 * np.pi * xs / length).mean()) % (2 * np.pi)) * length / (2 * np.pi)
                jam_dir.set_position((float(np.clip(centre, 60, length - 40)), -2.3))
                jam_dir.set_text("←  the jam drifts backward")
            else:
                jam_dir.set_text("")
        else:
            cars_dir.set_text("")
            jam_dir.set_text("")
        return []

    save(fig, update, len(frames), "jam", dpi=80)


# ---------------------------------------------------------------------------------------------------
def platoon() -> None:
    """Platooning in 6.5 s: the follower drafts in the leader's wake; a car cuts into the gap, the follower drops
    back to a safe distance and the link is lost (illustration). Platoons also unlink by design below 40 mph."""
    t = np.arange(0, 6.5, 1 / FPS)
    L, x_lead, CL = 22.0, 20.0, 5.0
    cut0, cut1 = 2.4, 3.2                                    # the car moves across between these times
    gap = np.interp(t, [0, cut0 + 0.4, 4.6, 6.5], [14, 14, 44, 44])
    offset = np.arange(len(t)) * 6.0
    fig = plt.figure(figsize=(12, 4.0), facecolor=BG)
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96])
    x0, x1 = -125.0, 45.0
    ax.set_xlim(x0, x1)
    ax.set_ylim(-8, 15)
    ax.axis("off")
    dashes = _scroll_road(ax, x0, x1, -4.0, 8.0)
    ax.add_patch(Rectangle((x0, 4.2), x1 - x0, 6.4, color=ROAD, zorder=0))      # the next lane
    lead = ax.add_patch(Rectangle((x_lead - L, -1.9), L, 3.8, color=BLUE, zorder=3))
    fol = ax.add_patch(Rectangle((0, -1.9), L, 3.8, color=BLUE, zorder=3))
    car = ax.add_patch(Rectangle((0, 5.9), CL * 1.6, 3.0, color=VEH, zorder=3))
    link, = ax.plot([], [], color=INK, lw=5, zorder=4)
    rng = np.random.default_rng(1)
    n_air = 70
    air_y = rng.uniform(-3.4, 3.4, n_air)
    air_x0 = rng.uniform(x0, x1, n_air)
    air = ax.scatter(air_x0, air_y, s=30, marker="_", color="#8fb8e8", zorder=2, linewidths=2.5)
    arrows = []
    tag = ax.text(0, -6.6, "", ha="center", fontsize=19, weight="bold")
    label = ax.text(x0 + 3, 14.4, "", fontsize=19, color=INK, va="top")

    def update(f):
        tt = t[f]
        x_fol = x_lead - L - gap[f]
        fol.set_x(x_fol - L)
        _place_dashes(dashes, x0, x1, offset[f])
        # the car: alongside the gap, then it moves across into it and stays mid-gap
        mid = (x_lead - L + x_fol) / 2 - CL * 0.8
        u = float(np.clip((tt - cut0) / (cut1 - cut0), 0, 1))
        u = u * u * (3 - 2 * u)
        car.set_xy((mid, 5.9 - 7.4 * u))
        linked = tt < cut0 + 0.4
        xs = np.mod(air_x0 - 60 * tt + 130, 170) - 130
        shielded = (xs < x_lead - L) & (xs > x_fol - L - 6) & (np.abs(air_y) < 1.9) & linked
        air.set_offsets(np.column_stack([np.where(shielded, -500, xs), air_y]))
        for a in arrows:
            a.remove()
        arrows.clear()
        arrows.append(ax.add_patch(FancyArrow(x_lead + 9, 0, -7, 0, width=1.2, head_width=2.6, head_length=2.2,
                                              color=BRAKE, zorder=5)))
        arrows.append(ax.add_patch(FancyArrow(x_fol + (9 if not linked else 4), 0, -(7 if not linked else 2.5), 0,
                                              width=1.2, head_width=2.6, head_length=2.2 if not linked else 1.2,
                                              color=BRAKE, zorder=5)))
        tag.set_position(((x_fol + x_lead - L) / 2, -6.6))
        if linked:
            link.set_data([x_fol, x_lead - L], [0, 0])
            tag.set_text("linked: the follower drafts")
            tag.set_color(BLUE)
        else:
            link.set_data([], [])
            tag.set_text("follower drops back: link lost")
            tag.set_color(BRAKE)
        label.set_text("Linked: the follower rides in the leader’s wake and pushes less air" if tt < cut0
                       else "A car cuts in: the follower must drop back, and the link breaks")
        return []

    save(fig, update, len(t), "platoon", dpi=80)


# ---------------------------------------------------------------------------------------------------
# toy stop-and-go queue (as slides_illustrations.py, with deeper stops)
DT = 0.1
V = 13.0
HEADWAY, S0, TAU, GROWTH = 2.0, 2.0, 1.4, 1.22
DIP_CAP = 0.97 * V
ABSORB_DEPTH = 0.25
CAR_L, TRUCK_L = 4.6, 22.0
DRAW = {"car": 1.6, "truck": 1.1}


def _dips(n, a0, w0, absorb_at, tt, t0):
    amp, wid, cen = np.empty(n), np.empty(n), np.empty(n)
    for i in range(n):
        if i == 0:
            amp[i], wid[i], cen[i] = a0, w0, t0
            continue
        cen[i] = cen[i - 1] + TAU
        if absorb_at is not None and i == absorb_at:
            amp[i], wid[i] = amp[i - 1] * ABSORB_DEPTH, wid[i - 1] / ABSORB_DEPTH
        elif absorb_at is not None and i > absorb_at:
            amp[i], wid[i] = amp[i - 1], wid[i - 1]
        else:
            amp[i] = min(amp[i - 1] * GROWTH, DIP_CAP)
            wid[i] = wid[i - 1] * (1.06 if amp[i] >= DIP_CAP else 1.0)    # a stop lasts longer further back
    # flat-bottomed dips (a stop holds for a while), from a raised-power Gaussian
    u = (tt[:, None] - cen[None, :]) / wid[None, :]
    return V - amp[None, :] * np.exp(-(u ** 4))


def _positions(kinds, v, buffer=None):
    lengths = [TRUCK_L if k.startswith("truck") else CAR_L for k in kinds]
    x0 = [0.0]
    for i in range(1, len(kinds)):
        x0.append(x0[-1] - lengths[i - 1] - (S0 + HEADWAY * V) - (buffer or {}).get(i, 0.0))
    return np.array(x0)[None, :] - np.cumsum(V - v, axis=0) * DT


def _co2(kinds, v):
    a = np.gradient(v, DT, axis=0)
    tot = np.zeros(len(v))
    for j, k in enumerate(kinds):
        if j == 0:
            continue
        veh = TRUCK_ENERGY_AFFINE if k.startswith("truck") else CAR_ENERGY_AFFINE
        p = wheel_power(v[:, j], a[:, j], veh)
        step = np.maximum(p, 0) * DT / veh.efficiency / (veh.mj_per_gal * 1e6) + veh.idle_gal_per_h * DT / 3600
        tot += np.cumsum(step) * veh.kg_co2_per_gal
    return tot


def absorb() -> None:
    """Wave absorption in about 7 s: two lanes meet the same stop-and-go wave, one behind an ordinary truck,
    one behind an absorbing truck. Bars: fuel burned by the cars behind (toy speeds through the paper's affine
    fuel model; illustration)."""
    kinds = ["car", "truck"] + ["car"] * 12          # the wave's own vehicle, the truck, the cars behind
    tt = np.arange(0, 56.0, DT)
    v_o = _dips(len(kinds), 6.0, 3.0, None, tt, 8.0)
    v_a = _dips(len(kinds), 6.0, 3.0, 1, tt, 8.0)
    lost_a = np.cumsum(V - v_a, axis=0) * DT
    buf = float((lost_a[:, 0] - lost_a[:, 1]).max()) + 2.0
    x_o, x_a = _positions(kinds, v_o), _positions(kinds, v_a, {1: buf})
    lens = np.array([TRUCK_L if k.startswith("truck") else CAR_L for k in kinds])
    for x, name in ((x_o, "ordinary"), (x_a, "absorbing")):
        g = x[:, :-1] - lens[None, :-1] - x[:, 1:]
        assert g.min() > 0.5, f"{name}: vehicles overlap ({g.min():.1f} m)"
    c_o, c_a = _co2(kinds, v_o), _co2(kinds, v_a)
    print(f"absorb: {(v_o < 1.0).any(axis=0).sum()} vehicles near-stop behind the ordinary truck; "
          f"fuel behind {c_o[-1]:.2f} vs {c_a[-1]:.2f} kg CO2 (toy traffic)")
    lo = float(min(x_o[:, -1].min(), x_a[:, -1].min())) - 8
    fig = plt.figure(figsize=(14, 5.6), facecolor=BG)
    arts = {}
    for key, x, v, c, title, col, y in (("o", x_o, v_o, c_o, "Ordinary truck: the wave grows behind it", ORANGE, 0.56),
                                        ("a", x_a, v_a, c_a, "Absorbing truck: only a ripple behind it", BLUE, 0.1)):
        ax = fig.add_axes([0.01, y, 0.75, 0.3])
        ax.set_facecolor(BG)
        ax.set_xlim(lo, 30)
        ax.set_ylim(-1, 1.5)
        ax.axis("off")
        ax.add_patch(Rectangle((lo, -0.62), 30 - lo, 1.24, color=ROAD, zorder=0))
        ax.text(lo + 2, 1.0, title, fontsize=21, color=col, weight="bold", va="bottom")
        vehs = []
        for k in kinds:
            kind = "truck" if k.startswith("truck") else "car"
            Lr = (TRUCK_L if kind == "truck" else CAR_L) * DRAW[kind]
            h = 0.7 if kind == "truck" else 0.5
            body = ax.add_patch(Rectangle((0, -h / 2), Lr, h, color=col if kind == "truck" else VEH, zorder=3))
            light = ax.add_patch(Rectangle((0, -h / 2 - 0.1), 1.8, h + 0.2, color=BRAKE, zorder=4, visible=False))
            vehs.append((body, light, Lr, kind))
        stop_txt = ax.text(0, -0.95, "", ha="center", va="top", fontsize=16, color=BRAKE, weight="bold")
        bx = fig.add_axes([0.79, y + 0.02, 0.19, 0.16])
        bx.set_xlim(0, 1)
        bx.set_ylim(0, 1)
        bx.axis("off")
        bx.add_patch(Rectangle((0, 0), 1, 1, color="#efece3", zorder=0))
        bar = bx.add_patch(Rectangle((0, 0), 0, 1, color=col, zorder=1))
        fig.text(0.79, y + 0.2, "fuel burned by the cars behind", fontsize=14, color=INK_2)
        arts[key] = (x, v, np.gradient(v, DT, axis=0), vehs, stop_txt, bar, c / c_o[int(48 / DT)])
    step = 6                                          # 0.6 s per frame at 12 fps: 7.2x real time
    frames = list(np.arange(int(3 / DT), int(48 / DT), step)) + [int(48 / DT)] * 8

    def update(f):
        k = frames[min(f, len(frames) - 1)]
        for key, (x, v, a, vehs, stop_txt, bar, c) in arts.items():
            for j, (body, light, Lr, kind) in enumerate(vehs):
                body.set_x(x[k, j] - Lr)
                if kind == "car":
                    body.set_color(shade(VEH, (V - v[k, j]) / V))
                light.set_x(x[k, j] - Lr - 0.9)
                light.set_visible(bool(a[k, j] < -0.6))
            st = np.where(v[k] < 1.0)[0]
            stop_txt.set_text("stopped" if len(st) else "")
            if len(st):
                stop_txt.set_position((float(x[k, st].mean()) - 3, -0.95))
            bar.set_width(float(min(c[k], 1.0)))
        return []

    save(fig, update, len(frames), "absorb", dpi=72)


# ---------------------------------------------------------------------------------------------------
def standard() -> None:
    """Two lanes, trucks keep their lane and order; a platoon is two nose-to-tail trucks in the same lane."""
    rng = np.random.default_rng(7)
    L_CORR, REACH, TRUCK_W = 100.0, 7.0, 2.6
    BAR_PER_PLATOON = 1.6                   # length of the platoon-count bar per platoon, corridor units
    lanes_speed = {0: 1.0, 1: 0.82}
    trucks = []
    for lane in (0, 1):
        t_in = 0.0
        while t_in < 140:
            t_in += rng.uniform(2.2, 6.0)
            trucks.append({"lane": lane, "t_in": t_in, "fleet": int(rng.choice(3, p=[0.4, 0.35, 0.25]))})
    cols = [BLUE, ORANGE, PURPLE]
    T = np.arange(0, 150, 0.5)

    def xpos(tr, tt):
        return (tt - tr["t_in"]) * lanes_speed[tr["lane"]] * 1.6

    def pairs(same_fleet: bool, tt: float):
        out = []
        for lane in (0, 1):
            on = sorted([i for i, tr in enumerate(trucks) if tr["lane"] == lane and 0 <= xpos(tr, tt) <= L_CORR],
                        key=lambda i: -xpos(trucks[i], tt))
            used = set()
            for a, b in zip(on, on[1:]):           # front truck a, the truck right behind it b (same lane)
                if a in used or b in used:
                    continue
                if xpos(trucks[a], tt) - TRUCK_W - xpos(trucks[b], tt) > REACH:
                    continue
                if same_fleet and trucks[a]["fleet"] != trucks[b]["fleet"]:
                    continue
                out.append((a, b))
                used |= {a, b}
        return out

    fig = plt.figure(figsize=(12, 6.4), facecolor=BG)
    panels = []
    for title, y, same in (("Each fleet may pair only with its own trucks", 0.55, True),
                           ("Shared standard: any two equipped trucks may pair", 0.1, False)):
        ax = fig.add_axes([0.02, y, 0.96, 0.3])
        ax.set_facecolor(BG)
        ax.set_xlim(-1, L_CORR + 4 + 20 * BAR_PER_PLATOON + 1)
        ax.set_ylim(-1.5, 1.5)
        ax.axis("off")
        ax.add_patch(Rectangle((0, 0.08), L_CORR, 0.9, color=ROAD, zorder=0))
        ax.add_patch(Rectangle((0, -0.98), L_CORR, 0.9, color=ROAD, zorder=0))
        ax.text(0, 1.2, title, fontsize=17, weight="bold", color=INK, va="bottom")
        rects = [ax.add_patch(Rectangle((-10, 0), TRUCK_W, 0.5, color=cols[tr["fleet"]], zorder=3)) for tr in trucks]
        links = [ax.plot([], [], color=INK, lw=4, zorder=4)[0] for _ in range(len(trucks))]
        cb = ax.add_patch(Rectangle((L_CORR + 4, -0.45), 0, 0.9, color=INK, zorder=2))
        count = ax.text(L_CORR + 4, 0.0, "", fontsize=22, color="white", weight="bold", ha="left", va="center", zorder=3)
        panels.append((same, rects, links, (cb, count)))
    fig.text(0.02, 0.02, "Illustration. Colours are fleets; a black bar joins two trucks nose to tail in one lane. "
             "Dark bar at right: platoons on the road now.", fontsize=14, color=INK_2)
    frames = np.arange(140, 140 + 84)               # once the corridor has filled; 7 s at 12 fps

    def update(f):
        tt = T[frames[min(f, len(frames) - 1)]]
        for same, rects, links, count in panels:
            for tr, r in zip(trucks, rects):
                x = xpos(tr, tt)
                r.set_xy((x - TRUCK_W if 0 <= x <= L_CORR + TRUCK_W else -50, 0.28 if tr["lane"] == 0 else -0.78))
            for ln in links:
                ln.set_data([], [])
            pr = pairs(same, tt)
            for ln, (a, b) in zip(links, pr):
                ya = 0.53 if trucks[a]["lane"] == 0 else -0.53
                ln.set_data([xpos(trucks[b], tt), xpos(trucks[a], tt) - TRUCK_W], [ya, ya])
            cb, ct = count
            cb.set_width(len(pr) * BAR_PER_PLATOON)
            ct.set_text(f" {len(pr)}")
        return []

    save(fig, update, len(frames), "standard", dpi=80)


# ---------------------------------------------------------------------------------------------------
def _bump(t, a, b):
    """0 outside [a, b]; a raised-cosine dip of height 1 in between."""
    x = np.clip((t - a) / (b - a), 0, 1)
    return np.where((t > a) & (t < b), 0.5 * (1 - np.cos(2 * np.pi * x)), 0.0)


def union(shares: tuple | None = None) -> None:
    """One kit, two modes, in 7.5 s: the pair drafts while traffic flows; a wave arrives and the lead truck eases
    off early, hanging back from the braking traffic ahead (absorbing), so the cars behind need no hard braking;
    below 40 mph the platoon unlinks by design, and it re-links once traffic flows again. Speeds and gaps are
    illustrative. The bar's two parts are in proportion to the corridor CO2 the recommended design saves a year
    from drafting and from absorbing (the trucks' own smoothing plus the traffic behind), read from
    results/tables/s11_matching_summary.csv unless `shares` = (drafting, absorbing) is given. The drafting part
    fills during the first drafting phase, the absorbing part during the wave."""
    if shares is None:
        import pandas as pd
        r = pd.read_csv(config.TABLES / "s11_matching_summary.csv").set_index("variant").loc["cross_selfish"]
        shares = (float(r["corridor_kt_after_drafting"]),
                  float(r["corridor_kt_after_own"]) + float(r["corridor_kt_after_public"]))
    d_share = shares[0] / sum(shares)
    print(f"union: drafting {shares[0]:.2f} kt, absorbing {shares[1]:.2f} kt ({100 * d_share:.0f}% drafting)")
    T_END, V_FREE, DISSOLVE = 7.5, 55.0, 40.0                # s of GIF; mph
    t = np.arange(0, T_END, 1 / FPS)
    wave0, wave1 = 1.3, 5.9                                   # the wave is ahead of the truck between these
    dip = _bump(t, wave0 + 0.2, wave1 + 0.2)
    v_lead = V_FREE - 23 * dip                                # the lead truck's speed (illustrative)
    linked = v_lead >= DISSOLVE
    absorbing = (t >= wave0 + 0.2) & (t <= wave1 + 0.2)
    L, x_lead, CL = 22.0, 0.0, 5.0
    target = np.where(linked, 12.0, 24.0)
    gap = np.empty_like(t)                                    # the follower eases to its new gap over ~0.5 s
    gap[0] = target[0]
    for i in range(1, len(t)):
        gap[i] = gap[i - 1] + (target[i] - gap[i - 1]) * 0.18
    bar_d = np.clip(t / wave0, 0, 1) * d_share
    bar_a = np.clip((t - (wave0 + 0.2)) / ((wave1 + 0.2) - (wave0 + 0.2)), 0, 1) * (1 - d_share)
    offset = np.cumsum(v_lead / V_FREE) * 6.0
    hang = 22 * dip                                           # the absorber's extra room ahead
    fig = plt.figure(figsize=(14, 4.6), facecolor=BG)
    ax = fig.add_axes([0.01, 0.33, 0.98, 0.52])
    x0, x1 = -200.0, 110.0
    ax.set_xlim(x0, x1)
    ax.set_ylim(-6, 8)
    ax.axis("off")
    dashes = _scroll_road(ax, x0, x1, -4.0, 8.0)
    band = ax.add_patch(Rectangle((x_lead + 14, -4.0), x1 - x_lead, 8.0, color=BRAKE, alpha=0.0, zorder=1))
    ahead = [ax.add_patch(Rectangle((0, -1.3), CL * 1.6, 2.6, color=VEH, zorder=3, visible=False)) for _ in range(4)]
    ahead_l = [ax.add_patch(Rectangle((0, -1.5), 1.6, 3.0, color=BRAKE, zorder=4, visible=False)) for _ in range(4)]
    brake_lab = ax.text(0, -5.4, "", fontsize=15, color=BRAKE, weight="bold")
    lead = ax.add_patch(Rectangle((x_lead - L, -1.9), L, 3.8, color=BLUE, zorder=3))
    fol = ax.add_patch(Rectangle((0, -1.9), L, 3.8, color=BLUE, zorder=3))
    cars = [ax.add_patch(Rectangle((0, -1.3), CL * 1.6, 2.6, color=VEH, zorder=3)) for _ in range(6)]
    behind_lab = ax.text(0, -5.4, "", fontsize=15, color="#1f7a6f", weight="bold", ha="center")
    link, = ax.plot([], [], color=INK, lw=5, zorder=4)
    badge = ax.text(x_lead - L / 2, 5.6, "", ha="center", fontsize=18, weight="bold", color="white", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.3", fc=BLUE, ec="none"))
    head = fig.text(0.015, 0.96, "", fontsize=20, color=INK, va="top")
    bx = fig.add_axes([0.04, 0.09, 0.92, 0.1])
    bx.set_xlim(0, 1)
    bx.set_ylim(0, 1)
    bx.axis("off")
    bx.add_patch(Rectangle((0, 0), 1, 1, color="#efece3", zorder=0))
    seg_d = bx.add_patch(Rectangle((0, 0), 0, 1, color=BLUE, zorder=1))
    seg_a = bx.add_patch(Rectangle((d_share, 0), 0, 1, color=TEAL, zorder=1))
    fig.text(0.04, 0.215, "CO₂ the same kit saves on the corridor, a year:", fontsize=15, color=INK_2)
    lab_d = fig.text(0.04, 0.015, "", fontsize=15, color=BLUE, weight="bold")
    lab_a = fig.text(0.04 + 0.92 * d_share + 0.01, 0.015, "", fontsize=15, color="#1f7a6f", weight="bold")

    def update(f):
        tt = t[f]
        x_fol = x_lead - L - gap[f]
        fol.set_x(x_fol - L)
        for i, c in enumerate(cars):
            c.set_x(x_fol - L - 14 - i * 17 - CL * 1.6)
        _place_dashes(dashes, x0, x1, offset[f])
        w = float(_bump(np.array([tt]), wave0 - 0.3, wave1 + 0.3)[0]) ** 0.5
        front = x_lead + 10 + hang[f]                         # where the braking traffic ahead begins
        band.set_x(front)
        band.set_alpha(0.25 * w)
        for i, (c, l_) in enumerate(zip(ahead, ahead_l)):
            c.set_x(front + 4 + 17 * i)
            l_.set_x(front + 3.2 + 17 * i)
            c.set_visible(w > 0.05)
            l_.set_visible(w > 0.3)
        brake_lab.set_position((front + 2, -5.4))
        brake_lab.set_text("braking hard" if w > 0.3 else "")
        behind_lab.set_position((x_fol - L - 14 - 2.5 * 17 - CL * 0.8, -5.4))
        behind_lab.set_text("no hard braking behind" if absorbing[f] and w > 0.3 else "")
        link.set_data([x_fol, x_lead - L], [0, 0]) if linked[f] else link.set_data([], [])
        if absorbing[f]:
            badge.set_text("ABSORBING")
            badge.get_bbox_patch().set_facecolor(TEAL)
        else:
            badge.set_text("DRAFTING")
            badge.get_bbox_patch().set_facecolor(BLUE)
        badge.set_position((x_lead - L / 2 if absorbing[f] else (x_fol - L + x_lead) / 2, 5.6))
        if not absorbing[f]:
            head.set_text("Traffic flowing: the pair drafts")
        elif linked[f] and tt < 3.5:
            head.set_text("A wave ahead: the lead truck eases off early and hangs back")
        elif not linked[f]:
            head.set_text("Below 40 mph the platoon unlinks, by design; the lead truck keeps absorbing")
        else:
            head.set_text("Back above 40 mph: the platoon re-links")
        seg_d.set_width(float(bar_d[f]))
        seg_a.set_width(float(bar_a[f]))
        seg_d.set_visible(bool(bar_d[f] > 0))
        seg_a.set_visible(bool(bar_a[f] > 0))
        lab_d.set_text("drafting" if bar_d[f] > 0.06 else "")
        lab_a.set_text("absorbing: the trucks + everyone behind" if bar_a[f] > 0.06 else "")
        return []

    save(fig, update, len(t), "union", dpi=72)


GIFS = {"jam": jam, "platoon": platoon, "absorb": absorb, "union": union, "standard": standard}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(GIFS)):
        GIFS[name]()