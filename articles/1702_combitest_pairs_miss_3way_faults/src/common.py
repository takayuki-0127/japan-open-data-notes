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


# ---- 企画76「組み合わせテストの落とし穴」の共通の場（KBRIEF_ALL.md の決まりどおり） ----
import itertools
import numpy as np
import pandas as pd

FIELD_SEED = 1701                       # 共通の場を作る乱数の種（企画の最初の記事番号）
LEVELS = [3] * 8 + [2] * 2              # 項目1〜8 は3通り、項目9・10 は2通り（コードでは値を0から数える）
N_CAND = 50                             # 2つずつの組をそろえる作り方の候補の数
# 組み合わせてはいけない組（場面4だけで使う。場では不具合を引き直す決まりに使う）：(項目, 値) は0から数える
FORBID = [((0, 2), (1, 2)), ((4, 0), (8, 1))]


def n_all(levels=LEVELS):
    """全部の組み合わせの数（式どおり）"""
    return int(np.prod(levels))


def n_tuples(levels=LEVELS, t=2):
    """t 個ずつの値の組の数（式どおり）"""
    return int(sum(np.prod([levels[i] for i in c]) for c in itertools.combinations(range(len(levels)), t)))


def _has_forbid(d):
    return any(d.get(a[0]) == a[1] and d.get(b[0]) == b[1] for a, b in FORBID)


def make_faults(rng, levels=LEVELS):
    """場の手順1〜3：1つの値の不具合10件 → 2項目の不具合20件 → 3項目の不具合5件（この順で引く）"""
    k = len(levels)
    singles = []
    while len(singles) < 10:
        i = int(rng.integers(0, k))
        v = int(rng.integers(0, levels[i]))
        if (i, v) not in singles:
            singles.append((i, v))

    def ok(f, lower):
        d = dict(f)
        if any(x in singles for x in f) or _has_forbid(d):
            return False
        return not any(all(d.get(i) == v for i, v in p) for p in lower)

    def draw(m):
        its = sorted(int(x) for x in rng.choice(k, m, replace=False))
        return tuple((i, int(rng.integers(0, levels[i]))) for i in its)

    pairs = []
    while len(pairs) < 20:
        f = draw(2)
        if f not in pairs and ok(f, []):
            pairs.append(f)
    triples = []
    while len(triples) < 5:
        f = draw(3)
        if f not in triples and ok(f, pairs):
            triples.append(f)
    return singles, pairs, triples


def build_cover(rng, levels=LEVELS, t=2, n_cand=N_CAND):
    """組をそろえる作り方：でたらめな候補 n_cand 件（項目1から順に値を引いて並べる）のうち、
    まだ含まない組をいちばん多く含む1件を加える（同じ数なら先の候補）。どれも新しい組を含まなければ
    加えずに候補を引き直す。全部の組を含んだら止める。返すのは（件数×項目）の配列（値は0から）"""
    k = len(levels)
    combos = list(itertools.combinations(range(k), t))
    unc = {c: np.ones([levels[i] for i in c], bool) for c in combos}
    left = sum(u.size for u in unc.values())
    tests = []
    while left > 0:
        cand = np.stack([rng.integers(0, levels[i], n_cand) for i in range(k)], axis=1)
        score = np.zeros(n_cand, dtype=np.int64)
        for c, u in unc.items():
            score += u[tuple(cand[:, i] for i in c)]
        j = int(np.argmax(score))
        if score[j] == 0:
            continue
        row = cand[j]
        tests.append(row.copy())
        for c, u in unc.items():
            idx = tuple(row[i] for i in c)
            if u[idx]:
                u[idx] = False
                left -= 1
    return np.array(tests, dtype=np.int64)


def make_field():
    """共通の場（種1701）：不具合 → 基本のテスト（同じ生成器で続けて作る）"""
    rng = np.random.default_rng(FIELD_SEED)
    singles, pairs, triples = make_faults(rng)
    base = build_cover(rng)
    return {"singles": singles, "pairs": pairs, "triples": triples, "base": base}


def decode(idx, levels=LEVELS):
    """組み合わせの番号（項目1を上の桁）→ 値の配列（0から）"""
    idx = np.asarray(idx, dtype=np.int64)
    out = np.zeros((idx.size, len(levels)), dtype=np.int64)
    r = idx.copy()
    for i in range(len(levels) - 1, -1, -1):
        out[:, i] = r % levels[i]
        r //= levels[i]
    return out


def fails(tests, fault):
    """不具合の値（組）を全部含むテストは落ちる（いつも落ちる）"""
    tests = np.asarray(tests)
    if isinstance(fault[0], (int, np.integer)):   # 1つの値の不具合は (項目, 値) のまま渡してよい
        fault = (fault,)
    m = np.ones(len(tests), bool)
    for i, v in fault:
        m &= tests[:, i] == v
    return m


def found(tests, fault):
    return bool(fails(tests, fault).any())


def covered_tuples(tests, levels=LEVELS, t=2):
    """テストが含む t 個ずつの値の組の数"""
    tests = np.asarray(tests)
    n = 0
    for c in itertools.combinations(range(len(levels)), t):
        mult = np.cumprod([1] + [levels[i] for i in c[:0:-1]])[::-1]
        code = sum(tests[:, i] * int(mm) for i, mm in zip(c, mult))
        n += np.unique(code).size
    return int(n)


def pair_hits(tests, levels=LEVELS):
    """2つずつの値の組ごとに、それを含むテストの件数（表：項目i・値a・項目j・値b・件数。番号は1から）"""
    tests = np.asarray(tests)
    rows = []
    for i, j in itertools.combinations(range(len(levels)), 2):
        for a in range(levels[i]):
            for b in range(levels[j]):
                rows.append((i + 1, a + 1, j + 1, b + 1, int(((tests[:, i] == a) & (tests[:, j] == b)).sum())))
    return pd.DataFrame(rows, columns=["item_i", "value_a", "item_j", "value_b", "tests"])


def one_based(f):
    return [[i + 1, v + 1] for i, v in f]


def field_check(f):
    base = f["base"]
    return {"n_all": n_all(), "pairs": n_tuples(t=2), "triples": n_tuples(t=3), "quads": n_tuples(t=4),
            "singles_1based": one_based(f["singles"]), "base_tests": int(len(base)),
            "base_triple_faults_found": int(sum(found(base, x) for x in f["triples"])),
            "base_triples_covered": covered_tuples(base, t=3)}


FIELD_EXPECTED = {"n_all": 26244, "pairs": 352, "triples": 2616, "quads": 12726,
                  "singles_1based": [[10, 1], [1, 1], [9, 2], [4, 1], [4, 3], [5, 1], [3, 2], [7, 3], [5, 2], [6, 2]],
                  "base_tests": 20, "base_triple_faults_found": 4, "base_triples_covered": 1738}


def forbid_check():
    """組み合わせてはいけない組を含まない組み合わせの数と、含めるべき2つずつの組の数（式どおりの数え上げ）"""
    allc = decode(np.arange(n_all()))
    bad = np.zeros(len(allc), bool)
    for a, b in FORBID:
        bad |= (allc[:, a[0]] == a[1]) & (allc[:, b[0]] == b[1])
    return {"allowed_all": int((~bad).sum()), "allowed_pairs": covered_tuples(allc[~bad], t=2)}


def write_field_data(f):
    """data/ に場の不具合と基本のテストを書く（値は1から）"""
    rows = []
    for kind, lst in (("1つの値", f["singles"]), ("2項目", f["pairs"]), ("3項目", f["triples"])):
        for n, x in enumerate(lst, 1):
            xs = (x,) if isinstance(x[0], (int, np.integer)) else x
            rows.append({"kind": kind, "no": n, "fault": " & ".join(f"項目{i + 1}={v + 1}" for i, v in xs),
                         "found_by_base": int(found(f["base"], x)), "failing_base_tests": int(fails(f["base"], x).sum())})
    pd.DataFrame(rows).to_csv(DATA / "faults.csv", index=False, encoding="utf-8")
    pd.DataFrame(f["base"] + 1, columns=[f"item{i + 1}" for i in range(len(LEVELS))]).rename_axis("test").rename(
        index=lambda x: x + 1).to_csv(DATA / "base_tests.csv", encoding="utf-8")
