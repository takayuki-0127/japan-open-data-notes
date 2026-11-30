"""共通：フォント・保存先"""
from pathlib import Path
import logging, warnings
import matplotlib.pyplot as plt
from matplotlib import font_manager
warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSans-CJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ROOT = Path(__file__).resolve().parents[1]
DATA, SQL, FIG, RES = ROOT / "data", ROOT / "src", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---- 企画76「組み合わせテストの落とし穴」の共通の場（KBRIEF_ALL.md「追加：企画74〜76」のとおり） ----
import itertools
import numpy as np

FIELD_SEED = 1701                  # 共通の場の種（企画の最初の記事番号）
LEVELS = [3] * 8 + [2] * 2         # 項目1〜8 は3通り、項目9・10 は2通り（コードの中では値を0から数える）
N_CAND = 50                        # 組をそろえる作り方の候補の数（既定）
FORBID = [((0, 2), (1, 2)), ((4, 0), (8, 1))]   # 組み合わせてはいけない組（項目1=3と項目2=3、項目5=1と項目9=2）


def n_all(levels=LEVELS):
    return int(np.prod(levels))


def n_tuples(t, levels=LEVELS):
    """t 個ずつの値の組の数（式どおり）"""
    return int(sum(np.prod([levels[i] for i in c]) for c in itertools.combinations(range(len(levels)), t)))


class Tuples:
    """t 個ずつの値の組を、1本の番号の並びで持つ（組ごとの番号＝項目の組の始まり＋値の並びの番号）"""

    def __init__(self, t, levels=LEVELS):
        self.t, self.levels = t, list(levels)
        self.combos = list(itertools.combinations(range(len(levels)), t))
        self.C = np.array(self.combos, dtype=np.int64)
        M, off, s = [], [], 0
        for c in self.combos:
            lv = [levels[i] for i in c]
            m = [int(np.prod(lv[k + 1:])) for k in range(t)]
            M.append(m); off.append(s); s += int(np.prod(lv))
        self.M = np.array(M, dtype=np.int64)
        self.off = np.array(off, dtype=np.int64)
        self.size = s
        self.kind = np.concatenate([np.full(int(np.prod([levels[i] for i in c])),
                                            int(np.prod([levels[i] for i in c]))) for c in self.combos])

    def codes(self, tests):
        """テスト（件数×項目）ごとに、含む組の番号（件数×項目の組の数）"""
        tests = np.atleast_2d(np.asarray(tests, dtype=np.int64))
        return self.off + (tests[:, self.C] * self.M).sum(-1)

    def covered(self, tests):
        """含む組の印（長さ size の真偽）"""
        cov = np.zeros(self.size, bool)
        if len(tests):
            cov[self.codes(tests).ravel()] = True
        return cov


def build_cover(rng, levels=LEVELS, t=2, n_cand=N_CAND, tup=None):
    """組をそろえる作り方：でたらめな候補 n_cand 件（項目1から順に rng.integers(0, 通り数, n_cand) を引いて並べる。
    重なってもよい）のうち、まだ含まない組をいちばん多く含む1件を加える（同じ数なら先の候補）。
    どれも新しい組を含まないときは、加えずに候補を引き直す。全部の組を含んだら止める。値は0から"""
    tup = tup or Tuples(t, levels)
    unc = np.ones(tup.size, bool)
    left = tup.size
    tests = []
    while left > 0:
        cand = np.stack([rng.integers(0, lv, n_cand) for lv in levels], axis=1)
        cd = tup.codes(cand)
        score = unc[cd].sum(1)
        j = int(np.argmax(score))
        if score[j] == 0:
            continue
        tests.append(cand[j].copy())
        new = np.unique(cd[j][unc[cd[j]]])
        unc[new] = False
        left -= new.size
    return np.array(tests, dtype=np.int64)


def _hit(d, f):
    return all(d.get(i) == v for i, v in f)


def _has_forbid(d):
    return any(_hit(d, ab) for ab in FORBID)


def make_faults(rng, levels=LEVELS):
    """場の手順1〜3：1つの値の不具合10件 → 2項目20件 → 3項目5件（引き直しの決まりは KBRIEF のとおり）"""
    k = len(levels)
    singles = []
    while len(singles) < 10:
        i = int(rng.integers(0, k))
        v = int(rng.integers(0, levels[i]))
        if (i, v) not in singles:
            singles.append((i, v))

    def draw(m):
        its = sorted(int(x) for x in rng.choice(k, m, replace=False))
        return tuple((i, int(rng.integers(0, levels[i]))) for i in its)

    def ok(f, have, lower):
        d = dict(f)
        return (f not in have and not any(x in singles for x in f) and not _has_forbid(d)
                and not any(_hit(d, p) for p in lower))

    pairs = []
    while len(pairs) < 20:
        f = draw(2)
        if ok(f, pairs, []):
            pairs.append(f)
    triples = []
    while len(triples) < 5:
        f = draw(3)
        if ok(f, triples, pairs):
            triples.append(f)
    return singles, pairs, triples


def make_field():
    """共通の場（種1701）：不具合 → 基本のテスト（同じ生成器で続けて作る）"""
    rng = np.random.default_rng(FIELD_SEED)
    singles, pairs, triples = make_faults(rng)
    base = build_cover(rng)
    return {"singles": singles, "pairs": pairs, "triples": triples, "base": base}


def found(tests, fault):
    tests = np.atleast_2d(np.asarray(tests))
    m = np.ones(len(tests), bool)
    for i, v in fault:
        m &= tests[:, i] == v
    return bool(m.any())


def decode(idx, levels=LEVELS):
    """組み合わせの番号（項目1を上の桁）→ 値の並び（0から）"""
    r = np.asarray(idx, dtype=np.int64).copy()
    out = np.zeros((r.size, len(levels)), dtype=np.int64)
    for i in range(len(levels) - 1, -1, -1):
        out[:, i] = r % levels[i]
        r //= levels[i]
    return out


def field_check(f):
    base = f["base"]
    allc = decode(np.arange(n_all()))
    bad = np.zeros(len(allc), bool)
    for (a, b) in FORBID:
        bad |= (allc[:, a[0]] == a[1]) & (allc[:, b[0]] == b[1])
    t2, t3 = Tuples(2), Tuples(3)
    return {"n_all": n_all(), "pairs": n_tuples(2), "triples": n_tuples(3), "quads": n_tuples(4),
            "allowed_all": int((~bad).sum()), "allowed_pairs": int(t2.covered(allc[~bad]).sum()),
            "singles_1based": [[i + 1, v + 1] for i, v in f["singles"]],
            "base_tests": int(len(base)),
            "base_triple_faults_found": int(sum(found(base, x) for x in f["triples"])),
            "base_triples_covered": int(t3.covered(base).sum())}


FIELD_EXPECTED = {"n_all": 26244, "pairs": 352, "triples": 2616, "quads": 12726,
                  "allowed_all": 19440, "allowed_pairs": 350,
                  "singles_1based": [[10, 1], [1, 1], [9, 2], [4, 1], [4, 3], [5, 1], [3, 2], [7, 3], [5, 2], [6, 2]],
                  "base_tests": 20, "base_triple_faults_found": 4, "base_triples_covered": 1738}


def fault_text(f):
    return " & ".join(f"項目{i + 1}={v + 1}" for i, v in f)
