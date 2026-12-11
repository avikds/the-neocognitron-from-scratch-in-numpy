"""
The Neocognitron from Scratch in NumPy scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""The Neocognitron from Scratch in NumPy (Fukushima, 1980).

Story: build a three-module neocognitron on a 16 x 16 input layer, show it five digit-like
patterns ("1", "2", "4", "7" and a "C"), each 20 times at a random position and never with a
label, and let it organise itself. Then check the paper's claim: each pattern drives its own
cell of the last layer, and shifted, distorted and noisy copies drive the same cell. The last
section changes the selectivity r of the upper S-layers to show the trade-off the paper
describes. Takes under a minute on a CPU.
"""
import numpy as np


PATTERNS = {
    "0": ["..###..", ".#...#.", "#.....#", "#.....#", "#.....#", ".#...#.", "..###.."],
    "1": ["...#...", "..##...", ".#.#...", "...#...", "...#...", "...#...", ".#####."],
    "2": [".#####.", "#.....#", "......#", "....##.", "..##...", ".#.....", "#######"],
    "3": ["######.", "......#", "......#", ".#####.", "......#", "......#", "######."],
    "4": ["....#..", "...##..", "..#.#..", ".#..#..", "#######", "....#..", "....#.."],
    "7": ["#######", "......#", ".....#.", "....#..", "...#...", "..#....", ".#....."],
    "L": ["#......", "#......", "#......", "#......", "#......", "#......", "#######"],
    "T": ["#######", "...#...", "...#...", "...#...", "...#...", "...#...", "...#..."],
    "X": ["#.....#", ".#...#.", "..#.#..", "...#...", "..#.#..", ".#...#.", "#.....#"],
    "C": ["..####.", ".#.....", "#......", "#......", "#......", ".#.....", "..####."],
}


def pattern(name):
    """The 7 x 7 pattern `name` as a float array of 0s and 1s."""
    return np.array([[1.0 if ch == "#" else 0.0 for ch in row] for row in PATTERNS[name]])


def place(p, dy=0, dx=0, size=16):
    """Put pattern p on a size x size input layer U0: centred, then moved dy rows down and dx columns right."""
    h, w = p.shape
    top, left = (size - h) // 2 + dy, (size - w) // 2 + dx
    out = np.zeros((size, size))
    out[top:top + h, left:left + w] = p
    return out


def decreasing_weights(size, sigma):
    """A size x size array (size odd) that is 1 at the centre and falls off with the distance |v| from it."""
    h = size // 2
    y, x = np.mgrid[-h:h + 1, -h:h + 1]
    return np.exp(-(x ** 2 + y ** 2) / (2.0 * sigma ** 2))


def initial_a(k_prev, k_planes, size, eps):
    """Small positive starting values for the modifiable excitatory synapses, shape (k_planes, k_prev, size, size).

    No randomness: plane k slightly prefers lines at angle pi * k / k_planes, and in deeper layers it is a little
    more strongly connected to the input planes whose index k_prev / K_prev is close to its own k / K."""
    h = size // 2
    y, x = np.mgrid[-h:h + 1, -h:h + 1]
    angle = np.arctan2(y, x)
    base = decreasing_weights(size, size / 2.0)
    a = np.zeros((k_planes, k_prev, size, size))
    for k in range(k_planes):
        orient = np.cos(angle - np.pi * k / k_planes) ** 2
        orient[h, h] = 1.0
        for kp in range(k_prev):
            near = 1.0 - abs(kp / k_prev - k / k_planes) if k_prev > 1 else 1.0
            a[k, kp] = eps * base * (0.5 + orient) * near
    return a


def new_network(K=(24, 24, 24), r=(4.0, 3.0, 1.5), q=(1.0, 16.0, 16.0), alpha=0.5, eps=1e-4):
    """Three modules U_S1 -> U_C1 -> U_S2 -> U_C2 -> U_S3 -> U_C3 on a 16 x 16 input layer, as a list of dicts.

    Module l holds its modifiable synapses "a" (K_l, K_(l-1), 5, 5) and "b" (K_l,), the fixed V-cell weights "c"
    (5 x 5, summing to 1 over all input planes), the selectivity "r", the reinforcement speed "q", the fixed C-cell
    weights "d", the C-layer "stride" (a C-cell at every stride-th position), the S-column size "column", and the
    C-cell saturation "alpha". Plane sizes: U_S1 16 x 16, U_C1 8 x 8, U_S2 8 x 8, U_C2 4 x 4, U_S3 4 x 4, U_C3 1 x 1.
    """
    net, k_prev = [], 1
    d_list = [decreasing_weights(7, 2.0), decreasing_weights(7, 2.0), np.ones((7, 7))]
    for l in range(3):
        c = decreasing_weights(5, 1.5)
        c = c / (k_prev * c.sum())
        net.append({"a": initial_a(k_prev, K[l], 5, eps), "b": np.zeros(K[l]), "c": c, "r": r[l], "q": q[l],
                    "d": d_list[l], "stride": (2, 2, 4)[l], "column": (5, 5, 7)[l], "alpha": alpha})
        k_prev = K[l]
    return net


def show_side_by_side(images, labels):
    """Print a few 16 x 16 (or smaller) 0/1 images next to each other."""
    rows = max(im.shape[0] for im in images)
    print("      " + "".join(f"{lab:<{im.shape[1] + 3}}" for im, lab in zip(images, labels)))
    for y in range(rows):
        line = ""
        for im in images:
            line += ("".join("#" if v else "." for v in im[y]) if y < im.shape[0] else " " * im.shape[1]) + "   "
        print("      " + line)


def bend(p):
    """Lower part of the pattern moved one column to the right (a 7 x 8 pattern)."""
    q = np.zeros((7, 8))
    q[:4, :7] = p[:4]
    q[4:, 1:] = p[4:]
    return q


def stretch(p):
    """One row taller: the middle row is drawn twice."""
    return np.vstack([p[:4], p[3:4], p[4:]])


def widen(p):
    """One column wider: the middle column is drawn twice."""
    return np.hstack([p[:, :4], p[:, 3:4], p[:, 4:]])


def with_gaps(p, rng, n=2):
    """n lit points of the pattern switched off."""
    q = p.copy()
    lit = np.argwhere(q > 0)
    q[tuple(lit[rng.choice(len(lit), n, replace=False)].T)] = 0.0
    return q


def with_noise(x, rng, n=4):
    """n dark points of the 16 x 16 input layer switched on."""
    x = x.copy()
    dark = np.argwhere(x == 0)
    x[tuple(dark[rng.choice(len(dark), n, replace=False)].T)] = 1.0
    return x


SPOTS = [(0, 0), (2, -2), (-2, 1), (1, 3), (-3, -1)]


def distorted_copies(patterns, rng):
    kinds = {
        "lower part bent": lambda p: [place(bend(p), dy, dx) for dy, dx in SPOTS],
        "stretched taller": lambda p: [place(stretch(p), dy, dx) for dy, dx in SPOTS],
        "stretched wider": lambda p: [place(widen(p), dy, dx) for dy, dx in SPOTS],
        "two points missing": lambda p: [place(with_gaps(p, rng), dy, dx) for dy, dx in SPOTS],
        "four noise points": lambda p: [with_noise(place(p, dy, dx), rng) for dy, dx in SPOTS],
    }
    return {name: [make(p) for p in patterns] for name, make in kinds.items()}


def main():
    names = ["1", "2", "4", "7", "C"]
    patterns = [pattern(n) for n in names]

    # ---- 1. The patterns and the network ----
    print("[1] the five patterns, each 7 x 7, placed on the 16 x 16 input layer U0 at random positions")
    show_side_by_side(patterns, names)
    net = new_network()
    print("    layers: U0 16x16 -> U_S1 24x16x16 -> U_C1 24x8x8 -> U_S2 24x8x8 -> U_C2 24x4x4 -> U_S3 24x4x4 -> U_C3 24")
    print(f"    selectivity r = {[m['r'] for m in net]}, reinforcement q = {[m['q'] for m in net]}, alpha = {net[0]['alpha']}")
    print("    before learning, the last layer for the centred patterns:", recognise(net, [place(p) for p in patterns]).tolist())

    # ---- 2. Self-organisation without a teacher ----
    print("\n[2] learning without a teacher: 20 rounds, every pattern once per round at a random shift of up to 3 cells")
    self_organise(net, patterns, 20, np.random.default_rng(0))
    used = [int((m["b"] > 0).sum()) for m in net]
    print(f"    cell-planes that learned something: U_S1 {used[0]} of 24, U_S2 {used[1]} of 24, U_S3 {used[2]} of 24")
    print("    response of U_C3 to each centred pattern (only cells that respond):")
    for n, p in zip(names, patterns):
        top = run_network(place(p), net)[-1]["c"].reshape(-1)
        active = ", ".join(f"cell {k}: {top[k]:.3f}" for k in np.argsort(-top) if top[k] > 0.001)
        print(f"      {n}   {active}")

    # ---- 3. Shift in position ----
    print("\n[3] shift: every pattern at all 49 positions with dy, dx in -3..3")
    shifts = [[place(p, dy, dx) for dy in range(-3, 4) for dx in range(-3, 4)] for p in patterns]
    report = invariance_report(net, patterns, shifts)
    print(f"    cells of the centred patterns: {dict(zip(names, report['cells']))}, all different: {report['distinct']}")
    print("    share of the 49 shifted copies that reach the same cell: " + "  ".join(f"{n}: {s:.2f}" for n, s in zip(names, report["same"])))

    # ---- 4. Distortion, missing parts and noise ----
    print("\n[4] distorted copies, each at 5 positions (never shown during learning)")
    rng = np.random.default_rng(1)
    copies = distorted_copies(patterns, rng)
    print("    examples for the 4:")
    show_side_by_side([copies[k][2][1] for k in copies], ["bent", "taller", "wider", "gaps", "noise"])
    for kind, group in copies.items():
        same = invariance_report(net, patterns, group)["same"]
        print(f"    {kind:<20}" + "  ".join(f"{n}: {s:.1f}" for n, s in zip(names, same)))
    others = [[place(pattern(n), dy, dx) for dy, dx in SPOTS] for n in ("X", "L", "T")]
    print("    patterns it never saw (X, L, T) reach cells:", [sorted(set(recognise(net, g).tolist())) for g in others])

    # ---- 5. The selectivity trade-off ----
    print("\n[5] selectivity of the upper S-layers: telling patterns apart against tolerating distortion")
    print("    r (U_S1, U_S2, U_S3)     distinct cells   shift agreement   distortion agreement")
    for r in ((4.0, 1.5, 1.5), (4.0, 3.0, 1.5), (4.0, 5.0, 5.0)):
        trial = self_organise(new_network(r=r), patterns, 20, np.random.default_rng(0))
        rep = invariance_report(trial, patterns, [[place(p, dy, dx) for dy in (-3, -1, 1, 3) for dx in (-3, -1, 1, 3)] for p in patterns])
        dist = np.mean([np.mean(invariance_report(trial, patterns, g)["same"]) for g in distorted_copies(patterns, np.random.default_rng(1)).values()])
        note = "  (the paper's values)" if r == (4.0, 1.5, 1.5) else ""
        print(f"    {str(r):<25} {len(set(c for c in rep['cells'] if c >= 0))} of 5           {np.mean(rep['same']):.2f}              {dist:.2f}{note}")


if __name__ == "__main__":
    main()

