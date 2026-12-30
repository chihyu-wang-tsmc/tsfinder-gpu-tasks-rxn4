"""用 DFT 查 rxn4 的第一步：五配位矽的中間體是不是真的，從反應物走到那裡要爬多高。

在 tsfinder 資料夾裡執行，KIT 是這個檔案所在的資料夾：

    python KIT/first_step.py --check        核對檔案，不做 DFT，幾秒鐘
    python KIT/first_step.py                四項依序算完
    python KIT/first_step.py middle s5      只算這兩項，可以同時在別張卡上算別的
    python KIT/first_step.py --list         每一項算到哪裡、結果是什麼

中斷了就再執行同一行。每次受力和曲率都存在 out/<項目>/store/，算過的不會重算。33 個原子算曲率很吃顯示卡記憶體，請用
80 GB 的卡。

rxn4 的答案 s0 精修以後，往反應物那一側停在一個矽有五根鍵的結構，不是兩個分開的分子。四項各查一件事：

  middle        那個結構是不是真的中間體。從你精修時停下來的地方（tsfinder-gpu-tasks-refine 的 out/）放鬆到底，用原本
                的格點和更密的格點各數一次虛頻。兩次都沒有虛頻，才是中間體。
  s5            第一步的候選頂點。讀 tsfinder-gpu-tasks-model 的 out/ 裡 eSEN、UMA 放鬆過的 s5，加上任務包附的一個，
                從 DFT 能量最低的開始精修，再數虛頻、往兩側走到底。
  back          從中間體往回找頂點。把 O 和 Si 每次拉開 0.08 Å，其他全部放鬆，直到能量越過最高點，再從最高的那一點
                開始精修、數虛頻、往兩側走到底。就算 s5 接到的是別的構形，這樣找到的頂點也還是這個中間體的。
  middle_b3lyp  用專案以前的 DFT 設定（B3LYP-D3(BJ)/def2-TZVP）從同一個結構放鬆，看中間體還在不在。專案 7 月用這個
                設定查過，結論是沒有中間體。這一項只用來說明為什麼不一樣，不影響其他三項的結論。

精修的方法和標準與 tsfinder-gpu-tasks-refine 相同：只沿這一步的方向往上爬，其他方向全部往下放鬆，停下來的條件是受力小於
0.0005 Ha/Å，而且估計再放鬆也低不到 0.0005 eV。負的頻率全部算，不設門檻。多出來的方向就推開再精修，最多三輪。

判定規則事先定好：s5 和 back 要剛好 1 個虛頻，一側是反應物（O 和 Si 離開 2.6 Å 以上），另一側是五配位的中間體，而且
那裡沒有虛頻，才算通過。
"""
import argparse
import csv
import hashlib
import json
import os
import re
import sys
import threading
import time
import traceback
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np

try:
    import tsfind  # noqa: F401
except ImportError:
    sys.path.insert(0, os.getcwd())

HERE = Path(__file__).resolve().parent
LEVEL = dict(functional="wb97x", basis="6-311+g(d,p)", disp="d3bj", df=True)      # what the project certifies at
BEFORE = dict(functional="b3lyp", basis="def2-tzvp", disp="d3bj", df=True)        # what it used until August 2026
SAME_ENERGY = 0.002                             # eV; further off from the number we know, something is different
SETTLED, TO_GAIN = 0.0005, 0.0005               # Ha/A; eV that the quadratic model still sees below
SOFT, UP, DOWN, MOST = 0.001, 0.10, 0.20, 80    # Ha/A^2; A that an atom moves at most in one step; steps
CAREFUL = 0.05                                  # A, instead of DOWN, so as not to jump out of a shallow well
RENEW = 10                                      # steps on one exact Hessian
PUSHES, PUSH = 3, 0.25                          # rounds; A
EXPECTED = 0.003                                # Ha/A that the forces may be off after a step of full length
SIDE_STEP, SIDE_FMAX, SIDE_STEPS = 0.15, 0.002, 300     # A, Ha/A, steps
STRIDE, SPRING, FARTHEST = 0.08, 0.6, 3.2       # pulling O from Si: A per point; Ha/A^2; A
HOLD_FMAX, HOLD_STEPS, PAST = 0.002, 60, 2      # Ha/A; steps per point; points that must be lower than the highest
BONDED, INTACT, OPEN = 1.25, 1.10, 1.30         # multiples of the summed covalent radii; see place()
APART, GONE = 2.6, 3.0                          # A between O and Si: two molecules; no need to follow them further
PLACES = {"reactant": "反應物", "middle": "五配位的中間體", "product": "產物", None: "都不是"}
WORDS = {"pass": "通過", "fail": "不通過", None: "沒有結論"}
BEFORE_WORDS = {"pass": "也有中間體", "fail": "沒有中間體", None: "沒有結論"}     # middle_b3lyp is a question
ITEMS = ("middle", "s5", "back", "middle_b3lyp")
MODELS = {"esen": "eSEN", "uma": "UMA"}
MASS = {"H": 1.008, "C": 12.011, "O": 15.999, "Si": 28.085, "Cl": 35.45}
CM = 521.47                                     # sqrt(eV / A^2 / amu) -> cm^-1


class Arrived(Exception):
    """A side has come to the product: the bonds say so, and there is nothing left to follow."""


# --- the reaction and the structures to start from ----------------------------------------------

def lengths(job, x):
    p = np.asarray(x, float).reshape(-1, 3)
    return [float(np.linalg.norm(p[a - 1] - p[b - 1])) for a, b in job["rx"].changing]


def bonded(rx, x):
    """Every pair of atoms closer than 1.25 times the sum of their covalent radii."""
    p = np.asarray(x, float).reshape(-1, 3)
    d = np.linalg.norm(p[:, None] - p[None], axis=-1)
    return {frozenset((i, j)) for i in range(1, len(p) + 1) for j in range(i + 1, len(p) + 1)
            if d[i - 1, j - 1] < BONDED * rx.bond_scale((i, j))}


def place(job, x):
    """Where this structure is: 'reactant', 'middle' (silicon with five neighbours), 'product' or None.

    Before the hydrogen moves, C-Si and O-H are intact (below 1.10 times the covalent sum) and C-H is open (above 1.30
    times). Then the distance between O and Si decides: above 2.6 A two separate molecules, below 1.25 times the
    covalent sum (2.21 A) the intermediate, in between neither. At the product it is the other way round.
    """
    rx, d = job["rx"], lengths(job, x)
    scale = [rx.bond_scale(pair) for pair in rx.changing]
    if (bonded(rx, x) ^ job["bonds"]["reactant"]) - {frozenset(pair) for pair in rx.changing} - job["across"]:
        return None
    intact, opened = [r < INTACT * s for r, s in zip(d, scale)], [r > OPEN * s for r, s in zip(d, scale)]
    if intact[0] and intact[1] and opened[2]:
        return "reactant" if d[3] > APART else "middle" if d[3] < BONDED * scale[3] else None
    return "product" if intact[2] and intact[3] and (opened[0] or opened[1]) else None


def arrived(job, x):
    """Whether there is nothing left to find out further down: the product, or two molecules that far apart."""
    where = place(job, x)
    return where == "product" or where == "reactant" and lengths(job, x)[3] > GONE


def load(name, refined, models):
    """One item: the reaction, a structure whose energy we know, and the structures to start from. Files only; raises
    ValueError if they disagree or are not there."""
    from tsfind import reactions as R
    from tsfind.geometry import read_xyz
    from tsfind.reactions import _bond_map
    from tsfind.surfaces import REFERENCE_LEVEL

    if REFERENCE_LEVEL != LEVEL:
        raise ValueError(f"這份 tsfinder 的 DFT 設定是 {REFERENCE_LEVEL}，不是現在用的 {LEVEL}，請先換成 master")

    known = json.loads((HERE / "known.json").read_text(encoding="utf-8"))
    rx, level = R.load(known["reaction"]), BEFORE if name == "middle_b3lyp" else LEVEL
    ends = np.load(R.REPO_ROOT / "data" / "endpoints" / f"{rx.name}.npz")
    whole = {end: np.asarray(ends[key], float).reshape(-1)
             for end, key in (("reactant", "x_react"), ("product", "x_prod"))}
    job = dict(name=name, rx=rx, level=level, E_project=float(ends["e_react"]) if level == LEVEL else None,
               labels=["-".join(f"{rx.symbols[i - 1]}{i}" for i in pair) for pair in rx.changing],
               bonds={end: set(_bond_map(side)[0]) for end, side in zip(whole, rx.smiles.split(">>"))})
    # Close at an end without a bond between them.
    job["across"] = set().union(*(bonded(rx, y) - job["bonds"][end] for end, y in whole.items()))

    def ours(file):
        symbols, x = read_xyz(HERE / "start" / f"{file}.xyz")
        if tuple(symbols) != tuple(rx.symbols):
            raise ValueError(f"{file}：原子的種類或順序和 {rx.name} 不同")
        return np.asarray(x, float).reshape(-1)

    job["check"] = dict(known["check"][name], x=ours(known["check"][name]["file"]))
    for what, y, wanted in [(end, y, end) for end, y in whole.items()] + [("附的反應物", job["check"]["x"], "reactant")]:
        if place(job, y) != wanted:
            raise ValueError(f"{what} 沒有被認出來")
    if name == "s5":
        job["starts"] = {"附的": ours("rxn4_s5"), **from_models(job, models)}
        for what, y in job["starts"].items():
            if other_bonds(job, y):
                raise ValueError(f"s5 {what}結構的鍵和反應物不同，順序可能錯了")
    else:
        job["middle"] = middle_of(job, refined)
    return job


def other_bonds(job, x):
    """How many pairs of atoms are bonded differently than in the reactant, apart from the bonds that change."""
    changing = {frozenset(pair) for pair in job["rx"].changing}
    return len((bonded(job["rx"], x) ^ job["bonds"]["reactant"]) - changing - job["across"])


def from_models(job, models):
    """{model: structure} of s5 for the models whose result is in the out/ of tsfinder-gpu-tasks-model."""
    found = {}
    for model, title in MODELS.items():
        f = models / model / "rxn4_s5.json"
        q = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        if q.get("finished") and q.get("settled") and q.get("reaction") == job["rx"].name:
            x = np.asarray(q["end"]["x"], float).reshape(-1)
            if x.shape == job["check"]["x"].shape and not other_bonds(job, x):
                found[title] = x
    return found


def middle_of(job, refined):
    """Where the refinement of rxn4_s0 came to rest on the side of the reactant, as its result.json tells it."""
    f = refined / "rxn4_s0" / "result.json"
    if not f.exists():
        raise ValueError("找不到 rxn4_s0 的精修結果。請用 --refined 指到 tsfinder-gpu-tasks-refine 裡面的 out 資料夾")
    r = json.loads(f.read_text(encoding="utf-8"))
    if r.get("reaction") != job["rx"].name or r.get("dft") != LEVEL or r.get("verdict") != "pass":
        raise ValueError("rxn4_s0 的精修結果不是通過，或設定不同，不能從它開始")
    rest = [s for s in r["sides"].values() if s["settled"] and place(job, np.asarray(s["x"], float)) == "middle"]
    if len(rest) != 1:
        raise ValueError(f"rxn4_s0 的兩側有 {len(rest)} 側停在五配位的結構，應該剛好 1 側")
    return dict(x=np.asarray(rest[0]["x"], float).reshape(-1), E_Ha=rest[0]["E_Ha"])


# --- DFT, remembered on disk -------------------------------------------------------------------

def dft_surface(symbols, level):
    """What tsfind.surfaces.make_surface("dft", …) builds, at a level of our choice."""
    from atomistic_foundation.saddle.dft_pes import CachedDFTPES
    from ts_finder.method.backends import get_backend
    from ts_finder.method.config import MethodConfig

    return CachedDFTPES(tuple(symbols), MethodConfig(**level), get_backend("gpu"), max_cache=64)


@contextmanager
def denser_grid():
    """Every calculation started inside uses grid level 5 instead of 3, and for the response part of the Hessian level 3
    instead of the small SG1 grid."""
    from gpu4pyscf.dft import rks

    plain = rks.KohnShamDFT.__init__

    def denser(self, *args, **kwargs):
        plain(self, *args, **kwargs)
        self.grids.level = 5
        self.cphf_grids.prune, self.cphf_grids.atom_grid, self.cphf_grids.level = self.grids.prune, {}, 3

    rks.KohnShamDFT.__init__ = denser
    try:
        yield
    finally:
        rks.KohnShamDFT.__init__ = plain


class CardMemory:
    """The most GPU memory in use on this card, in GB, while the block runs. It is looked up five times a second."""

    def __enter__(self):
        self.most, self.over = 0.0, threading.Event()
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()
        return self

    def _watch(self):
        try:
            import cupy

            while not self.over.wait(0.2):
                free, total = cupy.cuda.runtime.memGetInfo()
                self.most = max(self.most, (total - free) / 1024 ** 3)
        except Exception:                       # only a number for planning, never a reason to stop
            pass

    def __exit__(self, *error):
        self.over.set()
        self.thread.join()


class Stored:
    """A surface that writes every result to disk and reads it back when the same structure is asked for again."""

    def __init__(self, symbols, level, folder, note, count, denser=False):
        self.raw, self.folder, self.note, self.count = dft_surface(symbols, level), folder, note, count
        self.around = denser_grid if denser else None
        level = dict(level, grid="denser") if denser else level
        self.salt = (json.dumps(level, sort_keys=True) + " ".join(symbols)).encode()
        folder.mkdir(parents=True, exist_ok=True)

    def _file(self, kind, x):
        # Rounded to 1e-9 A, so that a run picked up on another kind of CPU still finds what is stored; + 0.0 drops -0.
        same = (np.round(np.asarray(x, float), 9) + 0.0).tobytes()
        return self.folder / f"{kind}_{hashlib.sha1(self.salt + same).hexdigest()[:20]}.npz"

    def _run(self, kind, x, compute):
        path, t = self._file(kind, x), time.time()
        if path.exists():
            self.count["reused"] += 1
        else:
            if self.around:
                with self.around():
                    found = compute()
            else:
                found = compute()
            part = path.with_name(path.stem + ".part.npz")          # never leave a half-written file behind
            np.savez(part, x=np.asarray(x, float), **found)
            os.replace(part, path)
            self.count[f"{kind}s"] += 1
            self.count[f"{kind}_s"] += time.time() - t
        return np.load(path)

    def _get(self, x):
        d = self._run("gradient", x, lambda: dict(
            e=float(self.raw.energy(x)), g=np.asarray(self.raw.gradient(x), float).reshape(-1)))
        return float(d["e"]), d["g"]

    def energy(self, x):
        return self._get(x)[0]

    def gradient(self, x):
        return self._get(x)[1].copy()

    def hessian(self, x):
        def compute():
            self.note("  算曲率…")
            t = time.time()
            try:
                with CardMemory() as card:
                    H = np.asarray(self.raw.hessian(x), float)
            finally:
                self.count["hessian_GB"] = round(max(self.count["hessian_GB"], card.most), 1)
            self.note(f"  曲率算完，{time.time() - t:.0f} 秒，顯示卡最多用了 {card.most:.1f} GB")
            return dict(H=H)

        return self._run("hessian", x, compute)["H"]


# --- directions ----------------------------------------------------------------------------------

def largest_force(g):
    return float(np.linalg.norm(np.asarray(g).reshape(-1, 3), axis=1).max())


def directions(H, x):
    """(curvature, direction) of every way to change the shape, from the most downward one up; directions in columns."""
    from atomistic_foundation.saddle.refine import _projected_modes

    lam, V, Q = _projected_modes(H, x)
    return lam, Q @ V


def frequencies(H, x, symbols):
    """All vibrations in cm^-1, imaginary ones as negative numbers. Mass-weighted, without translation and rotation."""
    from tsfind.geometry import EV

    mass = np.array([MASS[s] for s in symbols])
    p, m = np.asarray(x, float).reshape(-1, 3), np.repeat(mass, 3) ** 0.5
    p = p - mass @ p / mass.sum()
    whole = np.array([np.tile(e, len(p)) for e in np.eye(3)] + [np.cross(e, p).reshape(-1) for e in np.eye(3)])
    rest = np.linalg.svd((whole * m).T)[0][:, 6:]
    w = np.linalg.eigvalsh(rest.T @ (H * EV / np.outer(m, m)) @ rest)
    return np.sign(w) * CM * np.sqrt(np.abs(w))


def stretch(x, pairs):
    """The distances of these pairs of atoms, and the matrix that turns a small step into the change of each."""
    p, (i, j), rows = np.asarray(x, float).reshape(-1, 3), pairs.T, np.arange(len(pairs))
    d = np.linalg.norm(p[i] - p[j], axis=1)
    B = np.zeros((len(pairs), len(p), 3))
    B[rows, i], B[rows, j] = (p[i] - p[j]) / d[:, None], (p[j] - p[i]) / d[:, None]
    return d, B.reshape(len(pairs), -1)


def silicon_oxygen(job):
    """The pair of atoms whose distance is the first step, counted from 0: the bond to silicon that forms."""
    return np.array([[i - 1 for i in job["rx"].changing[3]]])


def first_step_in(job, x, lam, U):
    """Which of these directions is the first step: the one that moves O along the line to Si most easily.

    How far the two get for a given force along one direction is its share squared over its curvature. If the surface
    curves downward along a direction with at least a quarter of the largest value, that one is meant.
    """
    share = (stretch(x, silicon_oxygen(job))[1] @ U).ravel()
    ease = share ** 2 / np.maximum(np.abs(lam), SOFT)
    falling = np.where(lam < 0, ease, 0.0)
    return int(np.argmax(falling if falling.max() > ease.max() / 4 else ease))


def fixed_pairs(job):
    """Pairs of atoms that are bonded at either end, or bonded to the same atom: their distances are stiff."""
    near = {frozenset(p) for p in job["bonds"]["reactant"] | job["bonds"]["product"]}
    near |= {a ^ b for a in near for b in near if len(a & b) == 1}
    return np.array(sorted(map(sorted, near))) - 1


def along_arcs(job, x, s):
    """x + s, with the parts of the molecule that turn going along arcs.

    On a straight line their bonds would stretch, and the stiff forces from that would drown the weak ones that matter
    here. So every distance between two atoms that are bonded, or bonded to the same atom, changes by what s means to
    first order and by nothing more.
    """
    pairs = fixed_pairs(job)
    d, B = stretch(x, pairs)
    want, y = d + B @ s, x + s
    for _ in range(30):
        d, B = stretch(y, pairs)
        fix = np.linalg.pinv(B, rcond=0.03) @ (want - d)
        y = y + fix
        if np.abs(fix).max() < 1e-7:
            break
    return y


def felt(job, H, g, x):
    """The curvature that steps along arcs feel: H without the part that comes from bonds under force turning."""
    pairs, p, H = fixed_pairs(job), np.asarray(x, float).reshape(-1, 3), H.copy()
    d, B = stretch(x, pairs)
    force = np.linalg.pinv(B, rcond=0.03).T @ g
    for (i, j), r, f in zip(pairs, d, force):
        u = (p[i] - p[j]) / r
        turn, a, b = f / r * (np.eye(3) - np.outer(u, u)), slice(3 * i, 3 * i + 3), slice(3 * j, 3 * j + 3)
        H[a, a] -= turn
        H[b, b] -= turn
        H[a, b] += turn
        H[b, a] += turn
    return H


# --- down to the bottom, or up to the top itself -------------------------------------------------

def tighten(pes, job, x, climbing, note, enough=lambda x: False, down=DOWN):
    """Relax completely: down along every direction, except up along the first step's own one if `climbing`.

    Whenever there is an exact Hessian, first_step_in() says which direction that is; between two of them it is the one
    that continues the last. All others go down, also where the surface curves downward. A refinement that goes up
    along every downward curve would climb to a higher kind of saddle point here. A small force is not enough where the
    molecule is soft, so it also asks how much the quadratic model could still gain. An exact Hessian every RENEW steps
    and at the end, Bofill updates from the forces in between; the steps get shorter when the forces are not what the
    quadratic model said. It also ends where `enough(x)` is true.
    Returns (x, the first step's direction there, steps, whether it settled).
    """
    from atomistic_foundation.saddle.refine import _bofill_update
    from tsfind.geometry import EV

    x = np.asarray(x, float).copy()
    (e, g), H, age, reach, step, follow = pes._get(x), pes.hessian(x), 0, 0.5, 0, None
    while True:
        lam, U = directions(felt(job, H, g, x), x)
        t, sinking = None, np.ones(len(lam), bool)
        if climbing:
            t = int(np.argmax(np.abs(U.T @ follow))) if age else first_step_in(job, x, lam, U)
            follow, sinking[t] = U[:, t], False
        q, k = U.T @ g, np.maximum(np.abs(lam), SOFT)
        left = float((q ** 2 / k).sum()) / 2 * EV
        if largest_force(g) < SETTLED and left < TO_GAIN and (t is None or lam[t] < 0):
            if not age:
                return x, follow, step, True
            H, age = pes.hessian(x), 0
            continue
        if step == MOST:
            return x, follow, step, False
        sink = U[:, sinking] @ (-q[sinking] / k[sinking])
        sink *= min(1.0, reach * down / max(largest_force(sink), 1e-12))
        climb = np.zeros_like(x) if t is None else follow * (q[t] / k[t])
        climb *= min(1.0, reach * UP / max(largest_force(climb), 1e-12))
        x1, step = along_arcs(job, x, sink + climb), step + 1
        s, (e1, g1) = x1 - x, pes._get(x1)
        climb = np.zeros_like(x) if t is None else follow * (follow @ s)
        got, off = (g + g1) @ (s - climb) / 2 * EV, largest_force(g1 - g - H @ s)
        note(f"  第 {step} 步：{(e1 - e) * EV:+.4f} eV，fmax {largest_force(g1):.5f}，走之前估計還有 {left:.4f} eV"
             + ("" if t is None else f"，這一步的方向，曲率 {lam[t]:+.4f}"))
        H = _bofill_update(H, s, g1 - g)
        shrink = min(1.5, max(0.5, (EXPECTED / max(off, 1e-12)) ** 0.5))
        if got > 5e-4:                          # it went up where it should go down: go back, a bit wiser
            reach *= 0.5
            if age > 1:
                H, age = pes.hessian(x), 0
            continue
        reach = min(1.0, reach * shrink)
        x, e, g, age = x1, e1, g1, age + 1
        if enough(x):
            return x, follow, step, True
        if age == RENEW:
            H, age = pes.hessian(x), 0


def moved(a, b):
    """RMSD in A between two structures of the same molecule after the best fit, every atom to itself."""
    a, b = (np.asarray(q, float).reshape(-1, 3) for q in (a, b))
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    turn = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return float(np.sqrt(((a @ turn - b) ** 2).sum(1).mean()))


def look(pes, job, x, follow, note):
    """The Hessian at x: every imaginary mode there is, how far from the top, and what is left to gain."""
    from tsfind.geometry import EV

    H, (e, g) = pes.hessian(x), pes._get(x)
    lam, U = directions(H, x)
    q, cm = U.T @ g, frequencies(H, x, job["rx"].symbols)
    found = dict(E_Ha=e, below_start_eV=(job["E_start"] - e) * EV, fmax=largest_force(g),
                 left_eV=float((q ** 2 / np.maximum(np.abs(lam), SOFT)).sum()) / 2 * EV,
                 n_negative=int((cm < 0).sum()), lowest_cm=cm[:8].tolist(), lowest_Ha_A2=lam[:8].tolist(),
                 slopes_Ha_A=q[:8].tolist(), moved_from_start_A=moved(job["x"], x),
                 bonds=dict(zip(job["labels"], lengths(job, x))), x=np.asarray(x).tolist())
    if job["E_project"] is not None:
        found["above_project_reactant_eV"] = (e - job["E_project"]) * EV
    extra = [i for i in range(len(lam)) if lam[i] < 0]
    if follow is not None:
        t = int(np.argmax(np.abs(U.T @ follow)))
        extra, follow = [i for i in extra if i != t], U[:, t]
        change = stretch(x, np.array(job["rx"].changing) - 1)[1] @ follow
        found.update(distance_from_top_A=float(-q[t] / lam[t]),
                     bond_changes_per_A=dict(zip(job["labels"], change.tolist())))
    note(f"  虛頻 {found['n_negative']} 個，最低的 6 個頻率 {np.array2string(cm[:6], precision=1)} cm-1；"
         f"fmax {found['fmax']:.5f}；比起點低 {found['below_start_eV']:.4f} eV")
    return found, follow, U[:, extra].T


def refine(pes, job, x, climbing, note, keep=lambda found: None, enough=lambda x: False, down=DOWN):
    """Tighten, count, push away from the imaginary modes that should not be there, and again.

    Returns (x, the first step's direction, what look() found or None if `enough(x)` ended it, whether it settled)."""
    for turn in range(PUSHES + 1):
        x, follow, steps, settled = tighten(pes, job, x, climbing, note, enough, down)
        if enough(x):
            return x, follow, None, True
        found, follow, extra = look(pes, job, x, follow, note)
        found = dict(steps=steps, settled=settled, **found)
        keep(found)
        if not settled or not len(extra) or turn == PUSHES:
            return x, follow, found, settled
        note(f"  有 {len(extra)} 個和這一步無關的方向還往下彎，推開再精修，第 {turn + 1} 輪")
        for v in extra:
            v = v * PUSH / largest_force(v)
            x = min((x + v, x - v), key=pes.energy)


# --- pulling the intermediate apart --------------------------------------------------------------

class Held:
    """The surface plus a stiff spring that holds O and Si at a given distance."""

    def __init__(self, pes, pair, length):
        self.pes, self.pair, self.length = pes, pair, length

    def energy(self, x):
        return self.pes.energy(x) + SPRING / 2 * float(stretch(x, self.pair)[0][0] - self.length) ** 2

    def gradient(self, x):
        d, B = stretch(x, self.pair)
        return self.pes.gradient(x) + SPRING * (d[0] - self.length) * B[0]


def downhill(surface, x, fmax, steps):
    """tsfinder's own minimiser, without its warning: whoever calls this looks at the forces."""
    from atomistic_foundation.saddle.minimize import fire_minimize

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fire_minimize(surface, x, fmax_tol=fmax, max_iter=steps).x


def pull_apart(pes, job, x, report):
    """O a little further from Si at every point, everything else relaxed, until the energy has passed its highest point.

    Returns the highest structure, or None if there is no top between the intermediate and FARTHEST."""
    from tsfind.geometry import EV

    pair, rows = silicon_oxygen(job), []
    (si, o), length = pair[0], float(stretch(x, pair)[0][0])
    silanol, more = set(), {int(o) + 1}
    while more:                                 # everything bonded to O before the reaction, counted from 1
        silanol |= more
        more = set().union(*(set(b) for b in job["bonds"]["reactant"] if set(b) & silanol)) - silanol
    silanol = np.array(sorted(silanol)) - 1
    while True:
        e, g = pes._get(x)
        rows.append(dict(E_Ha=e, eV=(e - (rows[0]["E_Ha"] if rows else e)) * EV, fmax=largest_force(g),
                         bonds=dict(zip(job["labels"], lengths(job, x))), x=x.tolist()))
        report.keep(scan=rows)
        report.note(f"  拉開第 {len(rows) - 1} 點：{rows[-1]['eV']:+.4f} eV，"
                    + "  ".join(f"{n} {d:.3f}" for n, d in rows[-1]["bonds"].items()))
        energies = [row["E_Ha"] for row in rows]
        top = int(np.argmax(energies))
        if len(rows) - 1 - top >= PAST and (energies[top] - energies[-1]) * EV > 0.005:
            return np.array(rows[top]["x"]) if top else None
        target = length + STRIDE * len(rows)
        if target > FARTHEST:
            return None
        p = x.reshape(-1, 3).copy()
        p[silanol] += STRIDE * (p[o] - p[si]) / np.linalg.norm(p[o] - p[si])
        x = downhill(Held(pes, pair, target), p.reshape(-1), HOLD_FMAX, HOLD_STEPS)


# --- the two sides -------------------------------------------------------------------------------

class Recorded:
    """The surface, writing one line and one frame per structure the minimiser asks about."""
    def __init__(self, pes, job, side, folder, note):
        self.pes, self.job, self.side, self.note = pes, job, side, note
        self.rows, self.last = [], None
        self.table = open(folder / f"steps_{side}.csv", "w", newline="", encoding="utf-8")
        self.path = open(folder / f"path_{side}.xyz", "w", encoding="utf-8")
        self.write = csv.writer(self.table)
        self.write.writerow(["step", "E_Ha", "eV_vs_TS", "fmax_Ha_per_A", *job["labels"]])

    def energy(self, x):
        return self.pes.energy(x)

    def gradient(self, x):
        e, g = self.pes._get(x)
        if self.last is None or not np.array_equal(x, self.last):
            self.last = np.array(x, float)
            self._record(e, g)
        return g.copy()

    def _record(self, e, g):
        from tsfind.geometry import EV

        job, step = self.job, len(self.rows)
        row = dict(step=step, E_Ha=e, eV_vs_TS=(e - job["E_ts"]) * EV, fmax=largest_force(g),
                   bonds=dict(zip(job["labels"], lengths(job, self.last))))
        self.rows.append(row)
        self.write.writerow([step, f"{e:.8f}", f"{row['eV_vs_TS']:.4f}", f"{row['fmax']:.6f}",
                             *[f"{d:.4f}" for d in row["bonds"].values()]])
        text = (f"{self.side} {step:3d}  {row['eV_vs_TS']:+.4f} eV  fmax {row['fmax']:.5f}  "
                + "  ".join(f"{n} {d:.3f}" for n, d in row["bonds"].items()))
        self.path.write(xyz(job["rx"].symbols, self.last, text))
        self.table.flush()
        self.path.flush()
        self.note("  " + text)
        if row["eV_vs_TS"] < 0 and place(job, self.last) == "product":
            raise Arrived

    def close(self):
        self.table.close()
        self.path.close()


def xyz(symbols, x, title):
    return f"{len(symbols)}\n{title}\n" + "".join(
        f"{s:2s} {a[0]:14.8f} {a[1]:14.8f} {a[2]:14.8f}\n" for s, a in zip(symbols, np.reshape(x, (-1, 3))))


def pushed(pes, job, x, way):
    """A little down from the top along `way`: 0.15 A, or half or a quarter of it if that is already past the bottom and
    up the wall on the other side, as it can be where the well is close to the top."""
    for share in (1, 2, 4):
        y = along_arcs(job, x, SIDE_STEP / share / largest_force(way) * way)
        if pes.energy(y) < job["E_ts"]:
            break
    return y


def relax(pes, job, side, start, folder, note):
    """Follow one side down until the forces are small. Unless it has arrived() by then, on to the very bottom in small
    steps, and count what is imaginary there."""
    from tsfind.geometry import EV

    surface = Recorded(pes, job, side, folder, note)
    found, settled = None, True
    try:
        x = downhill(surface, start, SIDE_FMAX, SIDE_STEPS)
        if not arrived(job, x):
            note(f"  {side}：第 {len(surface.rows) - 1} 步，{PLACES[place(job, x)]}，再放鬆到底")
            x, _, found, settled = refine(pes, job, x, False, note, enough=lambda y: arrived(job, y), down=CAREFUL)
            if found is None and place(job, x) == "reactant":
                x = downhill(surface, x, SIDE_FMAX, SIDE_STEPS)
    except Arrived:
        x = surface.last
    surface.close()
    where, (e, g) = place(job, x), pes._get(x)
    s = dict(steps=len(surface.rows) - 1 + (found or {}).get("steps", 0), settled=settled, place=where, E_Ha=e,
             below_TS_eV=(job["E_ts"] - e) * EV, fmax=largest_force(g), bonds=dict(zip(job["labels"], lengths(job, x))),
             x=x.tolist())
    if found:
        s.update(n_negative=found["n_negative"], lowest_cm=found["lowest_cm"])
    note(f"  {side}：{'' if settled else '還沒停，'}{PLACES[where]}，比頂點{'低' if s['below_TS_eV'] > 0 else '高'} "
         f"{abs(s['below_TS_eV']):.3f} eV" + (f"，虛頻 {s['n_negative']} 個" if "n_negative" in s else ""))
    return s


def judge(sides):
    """('pass' | 'fail' | None, reason). None means that the calculation did not settle it."""
    for side, s in sides.items():
        if s["below_TS_eV"] <= 0:
            return None, f"{side} 停下來的地方比頂點還高"
        if not s["settled"]:
            return None, f"{side} 還沒放鬆到底"
        if s["place"] is None:
            return None, f"{side} 停在反應物、中間體和產物以外的地方"
        if s.get("n_negative"):
            return None, f"{side} 停下來的地方還有 {s['n_negative']} 個虛頻"
    places = {s["place"] for s in sides.values()}
    if places == {"reactant", "middle"}:
        return "pass", "一側是反應物，一側是五配位的中間體"
    if len(places) == 1:
        return "fail", f"兩側都是{PLACES[places.pop()]}"
    return "fail", "一側是" + "，一側是".join(PLACES[p] for p in PLACES if p in places)


# --- one item from start to finish ---------------------------------------------------------------

def recount(pes, job, x, report):
    """The imaginary modes at x once more, with everything the DFT integrates numerically on a denser grid.

    An extra: if it fails, the rest stands without it. Returns the number of imaginary modes, or None."""
    note = report.note
    note("  換更密的格點，再數一次虛頻")
    try:
        dense = report.surface(job, denser=True)
        (e, g), H, usual = dense._get(x), dense.hessian(x), pes.hessian(x)
    except Exception as exc:
        report.keep(denser_grid=dict(error=clean(exc)))
        note(f"  這一步沒算成，先用原本的格點判斷：{clean(exc)}")
        return None
    cm, before = (frequencies(h, x, job["rx"].symbols) for h in (H, usual))
    note(f"  最低的 6 個頻率：原本的格點 {np.array2string(before[:6], precision=1)}，"
         f"更密的格點 {np.array2string(cm[:6], precision=1)} cm-1")
    report.keep(denser_grid=dict(E_Ha=e, fmax=largest_force(g), n_negative=int((cm < 0).sum()),
                                 lowest_cm=cm[:8].tolist(), usual_grid_cm=before[:8].tolist()))
    return int((cm < 0).sum())


def reproduced(what, e, known, report):
    """Say whether an energy is the one we know."""
    from tsfind.geometry import EV

    off = (e - known) * EV
    same = abs(off) <= SAME_ENERGY
    report.note(f"  {what}：{e:.6f} Ha，{'相符' if same else '不符'}（能量差 {off:+.5f} eV）")
    return dict(E_Ha=e, known_Ha=known, off_eV=off, same=same)


def write(report, job, x, found):
    (report.folder / f"{job['name']}_refined.xyz").write_text(xyz(job["rx"].symbols, x, (
        f"{job['name']}, {found['E_Ha']:.8f} Ha, fmax {found['fmax']:.5f} Ha/A, {found['n_negative']} imaginary")),
        encoding="utf-8")


def still_moving(found):
    return f"走了 {MOST} 步還沒停：fmax {found['fmax']:.5f}，估計還能低 {found['left_eV']:.4f} eV"


def run(job, report):
    pes, check = report.surface(job), job["check"]
    start = reproduced("附的反應物，和我們算的", pes.energy(check["x"]), check["E_Ha"], report)
    report.keep(start=start, rounds=[], refined=None)
    if not start["same"]:
        return report.finish(None, "附的反應物算出來和我們的不符，請先停下來告訴我們")
    return (bottom if "middle" in job["name"] else top)(job, pes, report)


def bottom(job, pes, report):
    """Is there an intermediate? Relax completely from where the refinement of rxn4_s0 came to rest, and count."""
    from tsfind.geometry import EV

    x = job["middle"]["x"]
    e = pes.energy(x)
    if job["level"] == LEVEL:
        report.keep(record=reproduced("五配位的結構，和你精修 rxn4_s0 的紀錄", e, job["middle"]["E_Ha"], report))
        if not report.result["record"]["same"]:
            return report.finish(None, "五配位的結構算出來和精修的紀錄不符，請先停下來告訴我們")
    job.update(x=x, E_start=e)
    x, _, found, settled = refine(pes, job, x, False, report.note, report.round, lambda y: arrived(job, y), CAREFUL)
    if found is None:
        e, where = pes.energy(x), place(job, x)
        report.keep(slid=dict(E_Ha=e, place=where, bonds=dict(zip(job["labels"], lengths(job, x))), x=x.tolist()))
        down = (job["E_start"] - e) * EV
        return report.finish("fail", f"一路往下滑到{PLACES[where]}，低了 {down:.3f} eV，這裡沒有中間體")
    write(report, job, x, found)
    if not settled:
        return report.finish(None, still_moving(found))
    dense, where = recount(pes, job, x, report), place(job, x)
    said = f"停在{PLACES[where]}，虛頻 {found['n_negative']} 個，更密的格點"
    said += "沒算成" if dense is None else f" {dense} 個"
    said += f"，比起點低 {found['below_start_eV']:.4f} eV"
    if where in ("reactant", "product"):
        return report.finish("fail", f"{said}，這裡沒有中間體")
    return report.finish("pass" if where == "middle" and not found["n_negative"] and not dense else None, said)


def top(job, pes, report):
    """The pass of the first step: from s5 as the models have it, or from the highest point on the way back."""
    note = report.note
    if job["name"] == "s5":
        energy = {what: pes.energy(y) for what, y in job["starts"].items()}
        first = min(energy, key=energy.get)
        note("  " + "，".join(f"{what} {e:.6f} Ha" for what, e in energy.items()) + f"。從{first}結構開始")
        x = job["starts"][first]
    else:
        first, x = "拉開時最高的", pull_apart(pes, job, job["middle"]["x"], report)
        if x is None:
            energies = [row["E_Ha"] for row in report.result["scan"]]
            way = "一拉開能量就往下" if energies[0] == max(energies) else "能量還在往上"
            return report.finish(None, f"把 O 和 Si 拉開了 {len(energies) - 1} 次，{way}，找不到最高點")
        note("  從最高的那一點開始精修")
    report.keep(start_from=first)
    job.update(x=x, E_start=pes.energy(x))
    x, follow, found, settled = refine(pes, job, x, True, note, report.round)
    write(report, job, x, found)
    if not settled:
        return report.finish(None, still_moving(found))
    job["E_ts"], sides = found["E_Ha"], {}
    for sign, side in ((+1.0, "fwd"), (-1.0, "rev")):
        sides[side] = relax(pes, job, side, pushed(pes, job, x, sign * follow), report.folder, note)
        report.keep(sides=sides)
    recount(pes, job, x, report)
    said = f"比專案的反應物高 {found['above_project_reactant_eV']:.3f} eV"
    if found["n_negative"] != 1:
        return report.finish("fail", f"虛頻有 {found['n_negative']} 個，不是 1 個；{said}")
    verdict, why = judge(sides)
    return report.finish(verdict, f"剛好 1 個虛頻，{why}；{said}")


# --- the items one after the other ---------------------------------------------------------------

def versions():
    from importlib.metadata import PackageNotFoundError, version

    found = {}
    for package in ("pyscf", "gpu4pyscf-cuda12x", "gpu4pyscf-cuda11x", "cupy-cuda12x", "cutensor-cu12", "numpy",
                    "scipy"):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            pass
    try:
        import cupy

        found["gpu"] = cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()
        found["gpu_GB"] = round(cupy.cuda.runtime.memGetInfo()[1] / 1024 ** 3, 1)
    except Exception:
        found["gpu"] = "unknown"
    return found


def words(name):
    return BEFORE_WORDS if name == "middle_b3lyp" else WORDS


def clean(exc):
    """The error in one line, without the paths of this machine: check_results.py shows it on the screen."""
    return re.sub(r"[^\s'\"]*[/\\][^\s'\"]*", "…", " ".join(f"{type(exc).__name__}: {exc}".split()))[:300]


def trail(exc):
    """The last calls before the error, the innermost one last: file names and functions, no paths."""
    return [f"{Path(f.filename).name}:{f.lineno} {f.name}" for f in traceback.extract_tb(exc.__traceback__)[-14:]]


class Report:
    """The folder of one item: log.txt gets every line that is printed, result.json is rewritten after every step."""

    def __init__(self, job, folder):
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self.count = dict(gradients=0, hessians=0, reused=0, gradient_s=0.0, hessian_s=0.0, hessian_GB=0.0)
        if (folder / "result.json").exists():   # picked up again: what it has cost so far still counts
            self.count.update(json.loads((folder / "result.json").read_text(encoding="utf-8")).get("cost", {}))
        self.result = dict(item=job["name"], reaction=job["rx"].name, dft=job["level"], versions=versions(),
                           finished=False, verdict=None, why="")
        self.note(f"{job['name']}（{len(job['rx'].symbols)} 個原子），{self.result['versions']}")
        self.keep()

    def surface(self, job, denser=False):
        return Stored(job["rx"].symbols, job["level"], self.folder / "store", self.note, self.count, denser)

    def round(self, found):
        self.result["rounds"].append(found)
        self.keep(refined=found, settled=found["settled"])

    def note(self, text):
        line = f"{time.strftime('%m-%d %H:%M:%S')}  {text}"
        print(line, flush=True)
        with open(self.folder / "log.txt", "a", encoding="utf-8") as log:
            print(line, file=log)

    def keep(self, **new):
        self.result.update(new, cost=self.count)
        part = self.folder / "result.json.part"
        part.write_text(json.dumps(self.result, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(part, self.folder / "result.json")

    def finish(self, verdict, why):
        self.keep(finished=True, verdict=verdict, why=why)
        self.note(f"=== {self.result['item']} {words(self.result['item'])[verdict]}：{why} ===")
        return verdict


def attempt(job, out):
    """One item. An error in it does not stop the ones after it, and what was computed stays stored."""
    report = Report(job, out / job["name"])
    try:
        return run(job, report)
    except Exception as exc:
        traceback.print_exc()                   # on the screen only: it shows the paths of this machine
        report.keep(error=clean(exc), error_trail=trail(exc))
        report.note(f"=== {job['name']} 中途出錯，先跳過：{clean(exc)} ===")
        if "out of memory" in str(exc).lower():
            report.note("  顯示卡記憶體不夠。先看卡上有沒有別的程式，沒有的話請換 80 GB 以上的卡，再執行同一行")
        return None


def state(out, name):
    """One line on how far an item has come."""
    f = out / name / "result.json"
    if not f.exists():
        return "還沒開始"
    result = json.loads(f.read_text(encoding="utf-8"))
    if result["finished"]:
        return f"{words(name)[result['verdict']]}：{result['why']}"
    return (f"中途出錯（{result['error']}）" if "error" in result else "算到一半") + "，再執行一次就會接著算"


def main() -> int:
    beside = HERE.parent
    ap = argparse.ArgumentParser(description="用 DFT 查 rxn4 的第一步，說明在檔案開頭")
    ap.add_argument("names", nargs="*", metavar="項目", help=f"{'、'.join(ITEMS)}；可以一次給好幾個，不給就是全部")
    ap.add_argument("--refined", type=Path, default=beside / "tsfinder-gpu-tasks-refine" / "out", metavar="OUT",
                    help="rxn4_s0 的精修結果在哪裡，預設是旁邊的 tsfinder-gpu-tasks-refine/out")
    ap.add_argument("--models", type=Path, default=beside / "tsfinder-gpu-tasks-model" / "out", metavar="OUT",
                    help="模型放鬆過的結構在哪裡，預設是旁邊的 tsfinder-gpu-tasks-model/out")
    ap.add_argument("--check", action="store_true", help="只核對檔案，不做 DFT")
    ap.add_argument("--list", action="store_true", help="每一項算到哪裡")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="結果放哪裡，預設是這個檔案旁邊的 out/")
    a = ap.parse_args()
    if unknown := [name for name in a.names if name not in ITEMS]:
        ap.error(f"沒有這一項：{'、'.join(unknown)}。可以用的有：{'、'.join(ITEMS)}")
    if a.list:
        for name in ITEMS:
            print(f"{name:13s} {state(a.out, name)}")
        return 0
    try:
        jobs = [load(name, a.refined, a.models) for name in (a.names or ITEMS)]
    except ValueError as exc:
        print(exc)
        return 2
    if a.check:
        for job in jobs:
            for what, y in job.get("starts", {"你精修 rxn4_s0 時停下來的": job.get("middle", {}).get("x")}).items():
                bonds = "  ".join(f"{n} {d:.2f}" for n, d in zip(job["labels"], lengths(job, y)))
                print(f"{job['name']:13s} {bonds}  {what}結構")
            if job["name"] == "s5" and (lost := len(MODELS) + 1 - len(job["starts"])):
                print(f"              模型放鬆過的 s5 少了 {lost} 個。可以照樣開始，也可以用 --models 指過去")
        print(f"{len(jobs)} 項的結構都核對過了")
        return 0
    return 0 if all([attempt(job, a.out) for job in jobs]) else 3


if __name__ == "__main__":
    sys.exit(main())
