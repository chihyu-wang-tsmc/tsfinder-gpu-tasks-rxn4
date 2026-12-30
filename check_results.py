"""核對 first_step.py 算完的結果。只讀 out/，不做 DFT，不用顯示卡，也不影響正在跑的工作，幾秒鐘就好。

用跑 first_step.py 的同一個 Python 執行，KIT 是這個檔案所在的資料夾：

    python KIT/check_results.py                   逐項核對，再把每一項的數字和 rxn4 的能量排在一起
    python KIT/check_results.py --out 路徑/out     out/ 不在這個檔案旁邊的時候

除了 numpy，不需要別的套件，也沒有用到 first_step.py 的程式：能量和受力從存檔重新讀，虛頻用存下來的曲率重新數，停在哪裡
用鍵長重新判斷。兩邊算出來一樣，才會印「相符」。最後的結論照事先定好的規則。畫面上不會出現電腦名稱、帳號或路徑。
"""
import argparse
import hashlib
import json
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LEVEL = dict(functional="wb97x", basis="6-311+g(d,p)", disp="d3bj", df=True)
BEFORE = dict(functional="b3lyp", basis="def2-tzvp", disp="d3bj", df=True)
PACKAGES = {"pyscf": "2.13.1", "gpu4pyscf-cuda12x": "1.7.4", "cupy-cuda12x": "14.1.1"}     # uv.lock of tsfinder
SAME_EV = 0.002                                 # further from the numbers we know, something differs
SETTLED, TO_GAIN, SOFT = 0.0005, 0.0005, 0.001  # Ha/A; eV that relaxing further could still gain; Ha/A^2
ALIKE, ALIKE_EV = 0.12, 0.003                   # A, eV: two structures closer than this are the same one
RADIUS = {"H": 0.31, "C": 0.76, "O": 0.66, "Si": 1.11, "Cl": 1.02}      # covalent, A
MASS = {"H": 1.008, "C": 12.011, "O": 15.999, "Si": 28.085, "Cl": 35.45}
EV, CM, HALF = 27.211386245988, 521.47, 0.5 * 1.239842e-4      # Ha -> eV; sqrt(eV/A^2/amu) -> cm^-1; cm^-1 -> eV, halved
WORD = {"pass": "通過", "fail": "不通過", None: "沒有結論"}
BEFORE_WORD = {"pass": "也有中間體", "fail": "沒有中間體", None: "沒有結論"}      # middle_b3lyp is a question, not a test
MIDDLE, REACTANT, PRODUCT = "五配位的中間體", "反應物", "產物"
LABELS = ("C1-Si10", "O13-H18", "C1-H18", "Si10-O13")
MINIMA, PASSES = ("middle", "middle_b3lyp"), ("s5", "back")


# --- reading what is on the disk ----------------------------------------------------------------

def read_xyz(f):
    lines = f.read_text(encoding="utf-8").split("\n")
    rows = [line.split() for line in lines[2:2 + int(lines[0])]]
    return [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows]).ravel()


class Item:
    """One folder of an out/: what result.json says, and what is stored for a structure."""

    def __init__(self, name, folder, level=LEVEL, known=None, symbols=None):
        self.name, self.folder, self.level, self.known, self.symbols = name, folder / name, level, known, symbols
        f = self.folder / "result.json"
        r = self.result = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        self.done, self.verdict = bool(r.get("finished")), r.get("verdict")
        self.end, self.sides, self.cost = r.get("slid") or r.get("refined"), r.get("sides", {}), r.get("cost", {})
        words = BEFORE_WORD if name == "middle_b3lyp" else WORD
        self.state = words[self.verdict] if self.done else "中途出錯" if "error" in r else "算到一半" if r else "還沒開始"

    def stored(self, kind, x, denser=False):
        """What was kept for exactly this structure, or None. The name is a hash of level, atoms and x."""
        level = dict(self.level, grid="denser") if denser else self.level
        salt = (json.dumps(level, sort_keys=True) + " ".join(self.symbols)).encode()
        same = (np.round(np.asarray(x, float), 9) + 0.0).tobytes()
        f = self.folder / "store" / f"{kind}_{hashlib.sha1(salt + same).hexdigest()[:20]}.npz"
        return np.load(f) if f.exists() else None


# --- the same quantities, worked out again ------------------------------------------------------

def modes(symbols, x, H):
    """(curvatures in Ha/A^2, their directions, frequencies in cm^-1), lowest first, without the motion of the molecule
    as a whole: taken out of the plain Hessian for the curvatures and of the mass-weighted one for the frequencies."""
    m, p, H = np.array([MASS[s] for s in symbols]), np.asarray(x, float).reshape(-1, 3), (H + H.T) / 2

    def inner(weight, centre):                  # an orthonormal basis of everything but shifts and turns
        shifts = [np.tile(e, (len(p), 1)) for e in np.eye(3)]
        turns = [np.cross(e, p - centre) for e in np.eye(3)]
        whole = np.array([(weight[:, None] * v).ravel() for v in shifts + turns]).T
        return np.linalg.svd(whole, full_matrices=True)[0][:, 6:]

    Q = inner(np.ones(len(p)), p.mean(0))
    curvature, V = np.linalg.eigh(Q.T @ H @ Q)
    P, w = inner(np.sqrt(m), m @ p / m.sum()), np.repeat(m, 3) ** -0.5
    lam = np.linalg.eigvalsh(P.T @ (H * EV * np.outer(w, w)) @ P)
    return curvature, Q @ V, np.sign(lam) * CM * np.sqrt(np.abs(lam))


def lengths(x):
    """The four bonds that change, C1-Si10 and O13-H18 (break), C1-H18 and Si10-O13 (form), in A."""
    p = np.asarray(x, float).reshape(-1, 3)
    return [float(np.linalg.norm(p[a - 1] - p[b - 1])) for a, b in ((1, 10), (13, 18), (1, 18), (10, 13))]


def where(x):
    """What the four changing bonds alone say about a structure."""
    d = lengths(x)
    stretch = [r / (RADIUS[a] + RADIUS[b]) for r, (a, b) in zip(d, (("C", "Si"), ("O", "H"), ("C", "H"), ("Si", "O")))]
    if max(stretch[:2]) < 1.10 and stretch[2] > 1.30:
        return REACTANT if d[3] > 2.6 else MIDDLE if stretch[3] < 1.25 else "都不是"
    return PRODUCT if max(stretch[2:]) < 1.10 and max(stretch[:2]) > 1.30 else "都不是"


def distances(symbols, x):
    """All distances between atoms, sorted within each pair of elements: the same for two structures that differ only
    in which of several equal atoms is which, or that are mirror images."""
    p = np.asarray(x, float).reshape(-1, 3)
    i, j = np.triu_indices(len(p), 1)
    d = np.linalg.norm(p[i] - p[j], axis=1)
    pair = np.array(["-".join(sorted((symbols[a], symbols[b]))) for a, b in zip(i, j)])
    return np.concatenate([np.sort(d[pair == q]) for q in sorted(set(pair))])


def alike(symbols, a, b):
    """(largest difference between the distances in A, difference in energy in eV, whether that is the same place)."""
    apart = float(np.abs(distances(symbols, a["x"]) - distances(symbols, b["x"])).max())
    eV = (a["E_Ha"] - b["E_Ha"]) * EV
    return apart, eV, apart < ALIKE and abs(eV) < ALIKE_EV


def again(c):
    """What result.json says about a finished item, recomputed from the store. None if the files are not there."""
    here, curved = c.stored("gradient", c.end["x"]), c.stored("hessian", c.end["x"])
    ends = {name: (s, c.stored("gradient", s["x"])) for name, s in c.sides.items()}
    slid = "slid" in c.result
    if here is None or (curved is None and not slid) or any(end is None for _, end in ends.values()):
        return None
    E, g = float(here["e"]), here["g"]
    a = dict(E=E, fmax=float(np.linalg.norm(g.reshape(-1, 3), axis=1).max()), sides={})
    if slid:
        return dict(a, n=None, settled=True, verdict="fail" if where(c.end["x"]) in (REACTANT, PRODUCT) else None)
    lam, U, cm = modes(c.symbols, c.end["x"], curved["H"])
    left = float(((U.T @ g) ** 2 / np.maximum(np.abs(lam), SOFT)).sum()) / 2 * EV
    a.update(n=int((cm < 0).sum()), cm=cm, settled=a["fmax"] < SETTLED and left < TO_GAIN)
    dense = c.stored("hessian", c.end["x"], denser=True)
    a["dense"] = None if dense is None else modes(c.symbols, c.end["x"], dense["H"])[2]
    if c.name in MINIMA:
        place, fine = where(c.end["x"]), a["n"] == 0 and (a["dense"] is None or a["dense"][0] > 0)
        return dict(a, verdict="fail" if place in (REACTANT, PRODUCT) else "pass" if place == MIDDLE and fine else None)
    for name, (s, end) in ends.items():
        H = c.stored("hessian", s["x"])
        a["sides"][name] = dict(place=where(s["x"]), below=E - float(end["e"]), apart=lengths(s["x"])[3],
                                cm=None if H is None else modes(c.symbols, s["x"], H["H"])[2])
    two = list(a["sides"].values())
    fine = (a["n"] == 1 and sorted(s["place"] for s in two) == sorted((REACTANT, MIDDLE))
            and all(s["below"] > 0 for s in two)
            and all(s["cm"] is not None and s["cm"][0] > 0 for s in two if s["apart"] < 3.0))
    return dict(a, verdict="pass" if fine else "fail" if a["n"] != 1 else "not a pass")


# --- printing -----------------------------------------------------------------------------------

def row(*cells):
    """(text, width) pairs, a Chinese character being two wide; a negative width aligns to the right."""
    out = []
    for text, width in cells:
        gap = " " * (abs(width) - sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text))
        out.append(text + gap if width > 0 else gap + text)
    print(" ".join(out).rstrip())


def line(title, checked, good, bad="不符"):
    """One line of the list. `checked` maps an item to True, False or None (nothing stored to compare with).

    `good` is what the line says if all agree; the names of those that do not are put in front of a `good` that ends
    in a bracket, because that one holds the numbers."""
    wrong = [n for n, ok in checked.items() if ok is False]
    lost = [n for n, ok in checked.items() if ok is None]
    word, text = (bad, "、".join(wrong) + (f"：{good}" if good.endswith("）") else "")) if wrong else ("相符", good)
    if len(lost) == len(checked):
        word, text = "還不能查", "找不到存檔（out/<項目>/store）" if checked else "要查的還沒算完"
    elif lost:
        word, text = word if wrong else "沒查完", text + f"（{'、'.join(lost)} 找不到存檔）"
    row((title, 12), (word, 8), (text, 1))
    return not wrong and not lost


def checks(done, r, start):
    """The list, one line each. True if everything that should agree does."""
    def each(test, among):
        return {c.name: bool(test(c, r[c.name])) if r[c.name] else None for c in among}

    def counted(c, a):
        """Every number of imaginary modes in the record: at the end, on the denser grid and on the two sides."""
        said = [] if a["n"] is None else [(c.end, a["cm"])]
        if a.get("dense") is not None:
            said.append((c.result["denser_grid"], a["dense"]))
        said += [(c.sides[name], s["cm"]) for name, s in a["sides"].items() if "n_negative" in c.sides[name]]
        return all(cm is not None and q["n_negative"] == int((cm < 0).sum())
                   and np.abs(cm[:6] - np.array(q["lowest_cm"][:6])).max() < 0.5 for q, cm in said)

    def numbers(c, a):
        off = [a["E"] - c.end["E_Ha"], a["fmax"] - c.end.get("fmax", a["fmax"])]
        off += [a["E"] - s["below"] - c.sides[name]["E_Ha"] for name, s in a["sides"].items()]
        off += [r - q for end in (c.end, *c.sides.values()) for r, q in zip(lengths(end["x"]), end["bonds"].values())]
        return max(map(abs, off)) < 1e-7

    off = {c.name: (c.result["start"]["E_Ha"] - c.known["E_Ha"]) * EV for c in done}
    settled = [c for c in done if c.verdict]
    middle = [c for c in done if c.name == "middle" and "record" in c.result]
    fine = [
        line("DFT 設定", {c.name: c.result["dft"] == c.level for c in done},
             "都是 wB97X + D3(BJ) / 6-311+G(d,p)，middle_b3lyp 是 B3LYP + D3(BJ) / def2-TZVP"),
        line("附的結構", {c.name: c.stored("gradient", start[c.known["file"]]) is not None for c in done},
             "每一項都先算過任務包附的反應物"),
        line("附的能量", {name: abs(eV) <= SAME_EV for name, eV in off.items()},
             f"和我們算的最多差 {max(map(abs, off.values()), default=0):.5f} eV"),
        line("精修的紀錄", {c.name: abs(c.result["record"]["off_eV"]) <= SAME_EV for c in middle},
             "五配位的結構，能量和精修 rxn4_s0 時一樣"),
        line("能量和鍵長", each(numbers, done), "能量、受力和四根鍵用存檔重算，和紀錄一樣"),
        line("虛頻個數", each(counted, done), "用存下來的曲率重新數，和紀錄一樣"),
        line("放鬆到底", each(lambda c, a: a["settled"], settled),
             f"受力小於 {SETTLED} Ha/Å，估計再放鬆也低不到 {TO_GAIN} eV"),
        line("通過或不通過", each(lambda c, a: (a["verdict"] == "pass") == (c.verdict == "pass"), settled),
             "用虛頻和鍵長重新判斷，和紀錄一樣")]
    locked = tuple(PACKAGES.values())
    used = {c.name: tuple(c.result["versions"].get(p, "沒有") for p in PACKAGES) for c in done}
    line("套件版本", {name: v == locked for name, v in used.items()},
         "pyscf {}、gpu4pyscf {}、cupy {}".format(*locked), bad="不同")
    for v in sorted(set(used.values()) - {locked}):
        print("             用的是 pyscf {}、gpu4pyscf {}、cupy {}。不一定有問題，請一起告訴我們".format(*v))
    return all(fine)


def four(values):
    return " ".join(f"{v:.0f}" for v in values[:4])


def table(some):
    """One line per item, and under each pass its two sides."""
    row(("項目", 13), ("判定", 10), ("能量，Ha", -13), ("受力，Ha/Å", -10), ("虛頻", -4), ("最低 4 個頻率", -18),
        ("更密的格點", -18), *((n, -9) for n in LABELS), ("分鐘", -4))
    for c in some:
        minutes, end = (c.cost.get("gradient_s", 0) + c.cost.get("hessian_s", 0)) / 60, c.end or {}
        dense = (c.result.get("denser_grid") or {}).get("lowest_cm")
        row((c.name, 13), (c.state, 10), (f"{end['E_Ha']:.6f}" if end else "", -13),
            (f"{end['fmax']:.5f}" if "fmax" in end else "", -10), (str(end.get("n_negative", "")), -4),
            (four(end.get("lowest_cm", [])), -18), (four(dense or []), -18),
            *((f"{d:.3f}", -9) for d in (lengths(end["x"]) if end else [])), (f"{minutes:.0f}" if minutes else "", -4))
        for name, s in c.sides.items():
            cm, down = f"，最低頻率 {four(s['lowest_cm'])}" if "lowest_cm" in s else "", (end["E_Ha"] - s["E_Ha"]) * EV
            print(f"    {name} 停在{where(s['x'])}，比頂點低 {down:.3f} eV，{s['E_Ha']:.6f} Ha{cm}　"
                  + " ".join(f"{d:.3f}" for d in lengths(s["x"])))
    for c in some:
        if scan := c.result.get("scan"):
            print("back 拉開 O 和 Si，Å 和 eV：" + "　".join(f"{lengths(q['x'])[3]:.2f} {q['eV']:+.3f}" for q in scan))


def zero_point(c, end):
    """Half a quantum in every real vibration, eV, or None if the Hessian is not stored."""
    H = c.stored("hessian", end["x"])
    if H is None:
        return None
    cm = modes(c.symbols, end["x"], H["H"])[2]
    return float(cm[cm > 0].sum()) * HALF


def profile(some, refined, separated, joined):
    """The energies of rxn4 in one table: what was refined before, and the first step. `joined` names the passes that
    lead to the intermediate. Returns {place: energy in eV} and {place: zero-point energy in eV or None}."""
    passed = {c.name: c for c in some if c.done and c.verdict == "pass"}
    for name, atoms in {**separated, "rxn4_reactant": None, "rxn4_s0": None}.items():
        c = Item(name, refined, symbols=atoms.split() if atoms else some[0].symbols)
        if c.done and c.verdict == "pass":
            passed[name] = c
    e, zero = {}, {}
    for title, names in (("分開的反應物", list(separated)), ("靠在一起的反應物", ["rxn4_reactant"]),
                         ("第一步的頂點 s5", ["s5"]), ("第一步的頂點 back", ["back"]), (MIDDLE, ["middle"]),
                         ("第二步的頂點 s0", ["rxn4_s0"])):
        if all(name in passed for name in names):
            e[title] = sum(passed[name].end["E_Ha"] for name in names) * EV
            parts = [zero_point(passed[name], passed[name].end) for name in names]
            zero[title] = None if None in parts else sum(parts)

    def above(title, start):
        """'0.123（0.120）': without, and in brackets with, the zero-point energy."""
        if start not in e:
            return ""
        up, both = e[title] - e[start], None not in (zero[title], zero[start])
        return f"{up:.3f}" + (f"（{up + zero[title] - zero[start]:.3f}）" if both else "")

    if len(e) < 2:
        return e, zero
    row(("能量，eV", 20), ("從分開的反應物算起", -20), ("從靠在一起的算起", -20), ("括號裡加上了零點能", -22))
    for title in e:
        row((title, 20), (above(title, "分開的反應物"), -20), (above(title, "靠在一起的反應物"), -20))
    if MIDDLE in e:
        tops = [t for t in e if "頂點" in t and (t.split()[-1] in joined or t.startswith("第二步"))]
        ways = [f"往{'回' if '一' in t else '前'}到 {t.split()[-1]} 要爬 {above(t, MIDDLE)} eV" for t in tops]
        print("從中間體" + "，".join(ways) if ways else "還不知道從中間體要爬多高")
    return e, zero


def same_places(some, symbols):
    """Whether the passes end in the intermediate that s0 comes from. Returns the names of those that do."""
    passed, joined = {c.name: c for c in some if c.done and c.verdict == "pass"}, []

    def compare(title, a, b):
        apart, eV, same = alike(symbols, a, b)
        print(f"{title}{'是同一個' if same else '不是同一個'}（原子間的距離最多差 {apart:.2f} Å，能量差 {eV:+.4f} eV）")
        return same

    for name in PASSES:
        if name in passed and "middle" in passed:
            halfway = next(s for s in passed[name].sides.values() if where(s["x"]) == MIDDLE)
            if compare(f"{name} 走到的中間體和 middle ", halfway, passed["middle"].end):
                joined.append(name)
    if all(name in passed for name in PASSES):
        compare("s5 和 back 的頂點", *(passed[name].end for name in PASSES))
    return joined


def remarks(some):
    for c in some:
        if c.verdict != "pass" and (why := c.result.get("error") or c.result.get("why")):
            print(f"{c.name} {c.state}：{why}"[:150])
        for step in c.result.get("error_trail", [])[-3:]:
            print(f"    {step}")
        if "error" in (c.result.get("denser_grid") or {}):
            print(f"{c.name} 更密的格點沒算成：{c.result['denser_grid']['error']}"[:150])
    n, s, m, t = (sum(c.cost.get(what, 0) for c in some) for what in ("gradients", "gradient_s", "hessians", "hessian_s"))
    if n and m:
        most = max(c.cost.get("hessian_GB", 0) for c in some)
        print(f"一次受力平均 {s / n:.0f} 秒（{n} 次），一次曲率 {t / m:.0f} 秒（{m} 次），顯示卡記憶體最多 {most:.0f} GB")


def conclusion(some, joined, e, zero):
    """What middle, s5 and back say together, by the rule in the README."""
    at = {c.name: c for c in some}
    if not all(at[name].done for name in ("middle", *PASSES)):
        return "middle、s5、back 還沒全部算完，先不下結論"
    if at["middle"].verdict != "pass":
        return "middle 沒有通過，還不能說那是中間體"
    if not joined:
        found = any(at[name].verdict == "pass" for name in PASSES)
        return "中間體是真的，但是" + ("第一步的頂點接到的是另一個構形，還差一段" if found else "還沒有找到第一步的頂點")
    text = f"rxn4 分兩步，先走到五配位的中間體，再過 s0（{'、'.join(joined)} 把反應物接到這個中間體）"
    first, last = min((f"第一步的頂點 {name}" for name in joined), key=e.get), "第二步的頂點 s0"
    if last in e:
        text += "\n　　　" + (f"第一步比 s0 低 {e[last] - e[first]:.3f} eV，能障還是看 s0" if e[first] < e[last] else
                            f"第一步比 s0 高 {e[first] - e[last]:.3f} eV，能障要改看第一步")
    if None not in (zero[first], zero[MIDDLE]):
        left = e[first] - e[MIDDLE] + zero[first] - zero[MIDDLE]
        said = f"還要爬 {left:.3f} eV" if left > 0 else "就沒有山了，實際上接近一步走完"
        text += f"\n　　　加上零點能，中間體往回{said}"
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description="核對 first_step.py 的結果，說明在檔案開頭")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="結果在哪裡，預設是這個檔案旁邊的 out/")
    ap.add_argument("--refined", type=Path, default=HERE.parent / "tsfinder-gpu-tasks-refine" / "out", metavar="OUT",
                    help="精修的結果在哪裡，預設是旁邊的 tsfinder-gpu-tasks-refine/out")
    a = ap.parse_args()
    if not (HERE / "start").is_dir() or not (HERE / "known.json").exists():
        ap.error("旁邊沒有 start 資料夾或 known.json。請把這個檔案留在任務包裡執行，結果在別的地方就用 --out 指過去")
    known = json.loads((HERE / "known.json").read_text(encoding="utf-8"))
    separated, known = known["separated"], known["check"]
    start = {q["file"]: read_xyz(HERE / "start" / f"{q['file']}.xyz") for q in known.values()}
    symbols, start = start["rxn4_reactant"][0], {name: x for name, (_, x) in start.items()}
    some = [Item(name, a.out, BEFORE if name == "middle_b3lyp" else LEVEL, q, symbols) for name, q in known.items()]
    if not any(c.result for c in some):
        ap.error("找不到結果。請用 --out 指到 first_step.py 存結果的那個 out 資料夾")
    done = [c for c in some if c.done and c.end]
    r = {c.name: again(c) for c in done}
    cards = sorted({c.result["versions"].get("gpu", "unknown") for c in some if c.result})
    print(f"rxn4 第一步核對　{time.strftime('%m-%d %H:%M')}　算完 {len(done)} 項，共 {len(some)} 項　{'、'.join(cards)}")
    good = checks(done, r, start)
    print()
    table(some)
    print()
    joined = same_places(some, symbols)
    e, zero = profile(some, a.refined, separated, joined)
    remarks(some)
    left = f"，還有 {len(some) - len(done)} 項沒算完" if len(done) < len(some) else ""
    print("核對：" + ("還沒有算完的，看不出來" if not done else f"該相符的都相符{left}" if good else
                    "有「不符」或查不到的，請把整個畫面告訴我們"))
    print("結論：" + (conclusion(some, joined, e, zero) if good else "核對沒有全部相符，先不下結論"))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
