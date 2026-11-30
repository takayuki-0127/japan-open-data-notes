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

FIELD_SEED = 1701                  # 共通の場の種（企画の最初の記事番号）
LEVELS = [3] * 8 + [2] * 2         # 項目1〜8 は3通り、項目9・10 は2通り（コードでは値を0から数える）
N_CAND = 50                        # 組をそろえる作り方の候補の数
FORBID = [((0, 2), (1, 2)), ((4, 0), (8, 1))]   # 組み合わせてはいけない組（0から数えた (項目, 値)）


def _has_forbid(d):
    return any(d.get(a[0]) == a[1] and d.get(b[0]) == b[1] for a, b in FORBID)


def make_faults(rng, levels=LEVELS):
    """場の手順1〜3：1つの値10件 → 2項目20件 → 3項目5件（この順に引く。決まりに当たれば引き直す）"""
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

    def bad(f, existing, lower):
        d = dict(f)
        if f in existing or any(x in singles for x in f) or _has_forbid(d):
            return True
        return any(all(d.get(i) == v for i, v in p) for p in lower)

    pairs, triples = [], []
    while len(pairs) < 20:
        f = draw(2)
        if not bad(f, pairs, []):
            pairs.append(f)
    while len(triples) < 5:
        f = draw(3)
        if not bad(f, triples, pairs):
            triples.append(f)
    return singles, pairs, triples


def build_cover(rng, levels=LEVELS, t=2, n_cand=N_CAND, start=None):
    """組をそろえる作り方：でたらめな候補 n_cand 件（項目1から順に値を引いて並べる）のうち、まだ含まない
    t 個ずつの組をいちばん多く含む1件を加える（同じ数なら先の候補）。どれも新しい組を含まなければ加えずに
    引き直す。全部の組を含んだら止める。start を渡すと、そのテストを先に入れた状態から足す"""
    k = len(levels)
    unc = {c: np.ones([levels[i] for i in c], bool) for c in itertools.combinations(range(k), t)}
    tests = []
    if start is not None:
        for row in np.asarray(start):
            for c, u in unc.items():
                u[tuple(row[i] for i in c)] = False
            tests.append(np.array(row, np.int64))
    left = sum(int(u.sum()) for u in unc.values())
    while left > 0:
        cand = np.stack([rng.integers(0, levels[i], n_cand) for i in range(k)], axis=1)
        score = np.zeros(n_cand, np.int64)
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
    return np.array(tests, np.int64)


def make_field():
    """共通の場（種1701）：不具合を引いたあと、同じ生成器で続けて基本のテストを作る"""
    rng = np.random.default_rng(FIELD_SEED)
    singles, pairs, triples = make_faults(rng)
    base = build_cover(rng)
    return {"singles": singles, "pairs": pairs, "triples": triples, "base": base}


def all_combos(levels=LEVELS):
    """全部の組み合わせ（行の番号＝項目1を上の桁にした組み合わせの番号、値は0から）"""
    idx = np.arange(int(np.prod(levels)), dtype=np.int64)
    out = np.zeros((idx.size, len(levels)), np.int64)
    r = idx.copy()
    for i in range(len(levels) - 1, -1, -1):
        out[:, i] = r % levels[i]
        r //= levels[i]
    return out


def n_tuples(levels=LEVELS, t=2):
    return int(sum(np.prod([levels[i] for i in c]) for c in itertools.combinations(range(len(levels)), t)))


def as_tuple(f):
    return (f,) if isinstance(f[0], (int, np.integer)) else tuple(f)


def fails(tests, fault):
    """不具合の値（組）を全部含むテストは落ちる（いつも落ちる）"""
    tests = np.asarray(tests)
    m = np.ones(len(tests), bool)
    for i, v in as_tuple(fault):
        m &= tests[:, i] == v
    return m


def covered(tests, levels=LEVELS, t=2):
    tests = np.asarray(tests)
    n = 0
    for c in itertools.combinations(range(len(levels)), t):
        code = np.zeros(len(tests), np.int64)
        for i in c:
            code = code * levels[i] + tests[:, i]
        n += np.unique(code).size
    return int(n)


def fault_name(f):
    return " & ".join(f"項目{i + 1}={v + 1}" for i, v in as_tuple(f))


def field_check(f):
    """共通の場の確かめの値（KBRIEF_ALL.md に書かれた値と比べる）"""
    allc = all_combos()
    bad = np.zeros(len(allc), bool)
    for a, b in FORBID:
        bad |= (allc[:, a[0]] == a[1]) & (allc[:, b[0]] == b[1])
    got = {"n_all": int(len(allc)), "pairs": n_tuples(t=2), "triples": n_tuples(t=3), "quads": n_tuples(t=4),
           "allowed_all": int((~bad).sum()), "allowed_pairs": covered(allc[~bad], t=2),
           "singles_1based": [[i + 1, v + 1] for i, v in f["singles"]], "base_tests": int(len(f["base"])),
           "base_triple_faults_found": int(sum(fails(f["base"], x).any() for x in f["triples"])),
           "base_triples_covered": covered(f["base"], t=3)}
    expected = {"n_all": 26244, "pairs": 352, "triples": 2616, "quads": 12726, "allowed_all": 19440,
                "allowed_pairs": 350,
                "singles_1based": [[10, 1], [1, 1], [9, 2], [4, 1], [4, 3], [5, 1], [3, 2], [7, 3], [5, 2], [6, 2]],
                "base_tests": 20, "base_triple_faults_found": 4, "base_triples_covered": 1738}
    got["matches_expected"] = bool(got == {**got, **expected})
    return got
