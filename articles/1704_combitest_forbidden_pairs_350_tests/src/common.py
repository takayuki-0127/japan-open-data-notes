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


# ---- 企画76「組み合わせテストの落とし穴」の共通の場（KBRIEF_ALL.md の「追加：企画74〜76」のとおり） ----
import itertools
import numpy as np
import pandas as pd

FIELD_SEED = 1701                  # 共通の場を作る乱数の種（企画の最初の記事番号）
LEVELS = [3] * 8 + [2] * 2         # 項目1〜8 は3通り、項目9・10 は2通り（コードの値は0から、本文と図は1から）
N_CAND = 50                        # 組をそろえる作り方の候補の数
# 組み合わせてはいけない組（場面4だけ）：項目1の値3と項目2の値3、項目5の値1と項目9の値2（0から数えて書く）
FORBID = (((0, 2), (1, 2)), ((4, 0), (8, 1)))
FIELD_EXPECTED = {"n_all": 26244, "pairs": 352, "triples": 2616, "quads": 12726,
                  "allowed_all": 19440, "allowed_pairs": 350,
                  "singles": [[10, 1], [1, 1], [9, 2], [4, 1], [4, 3], [5, 1], [3, 2], [7, 3], [5, 2], [6, 2]],
                  "base_tests": 20, "base_triple_found": 4, "base_triples_covered": 1738}


def n_all(levels=LEVELS):
    return int(np.prod(levels))


def n_tuples(levels=LEVELS, t=2):
    """t 個ずつの値の組の数（式どおり）"""
    return int(sum(np.prod([levels[i] for i in c]) for c in itertools.combinations(range(len(levels)), t)))


def has_forbid(d, forbid):
    return any(d.get(a[0]) == a[1] and d.get(b[0]) == b[1] for a, b in forbid)


def make_faults(rng, levels=LEVELS, forbid=FORBID):
    """場の手順1〜3（この順で引く）"""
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

    def bad(f, lower):
        d = dict(f)
        if any(x in singles for x in f) or has_forbid(d, forbid):
            return True
        return any(all(d.get(i) == v for i, v in p) for p in lower)

    pairs, triples = [], []
    while len(pairs) < 20:
        f = draw(2)
        if f not in pairs and not bad(f, []):
            pairs.append(f)
    while len(triples) < 5:
        f = draw(3)
        if f not in triples and not bad(f, pairs):
            triples.append(f)
    return singles, [list(x) for x in pairs], [list(x) for x in triples]


def decode(idx, levels=LEVELS):
    """組み合わせの番号（項目1を上の桁）→ 値（0から）"""
    idx = np.asarray(idx, dtype=np.int64)
    out = np.zeros((idx.size, len(levels)), dtype=np.int64)
    r = idx.copy()
    for i in range(len(levels) - 1, -1, -1):
        out[:, i] = r % levels[i]
        r //= levels[i]
    return out


def forbid_mask(tests, forbid):
    """組み合わせてはいけない組を含むテストに True"""
    tests = np.asarray(tests)
    m = np.zeros(len(tests), bool)
    for a, b in forbid:
        m |= (tests[:, a[0]] == a[1]) & (tests[:, b[0]] == b[1])
    return m


def needed_pairs(levels=LEVELS, forbid=()):
    """含めるべき2つずつの組（組み合わせてはいけない組を含まない組み合わせのどれかに入る組）を、全部の組み合わせを数え上げて出す"""
    allc = decode(np.arange(n_all(levels)), levels)
    allc = allc[~forbid_mask(allc, forbid)]
    need = {}
    for i, j in itertools.combinations(range(len(levels)), 2):
        u = np.zeros((levels[i], levels[j]), bool)
        u[allc[:, i], allc[:, j]] = True
        need[(i, j)] = u
    return need, len(allc)


def build_cover(rng, levels=LEVELS, n_cand=N_CAND, forbid=(), need=None, init=None):
    """2つずつの組をそろえる作り方：でたらめな候補 n_cand 件（項目1から順に rng.integers(0, 通り数, n_cand)）のうち、
    まだ含まない組をいちばん多く含む1件を加える（同じ数なら先の候補）。どれも新しい組を含まなければ加えずに引き直す。
    forbid があるときは、組み合わせてはいけない組を含む候補を捨てて残りから選ぶ（0件なら引き直す）。
    init を渡すと、そのテストを先に入れたものとして続きを作る。"""
    k = len(levels)
    if need is None and forbid:
        need = needed_pairs(levels, forbid)[0]
    if need is None:
        need = {(i, j): np.ones((levels[i], levels[j]), bool) for i, j in itertools.combinations(range(k), 2)}
    unc = {c: u.copy() for c, u in need.items()}
    tests = []
    for r in ([] if init is None else list(np.asarray(init))):
        tests.append(np.array(r))
        for (i, j), u in unc.items():
            u[r[i], r[j]] = False
    left = sum(int(u.sum()) for u in unc.values())
    while left > 0:
        cand = np.stack([rng.integers(0, levels[i], n_cand) for i in range(k)], axis=1)
        if forbid:
            cand = cand[~forbid_mask(cand, forbid)]
            if len(cand) == 0:
                continue
        score = np.zeros(len(cand), dtype=np.int64)
        for (i, j), u in unc.items():
            score += u[cand[:, i], cand[:, j]]
        j = int(np.argmax(score))
        if score[j] == 0:
            continue
        row = cand[j].copy()
        tests.append(row)
        for (a, b), u in unc.items():
            if u[row[a], row[b]]:
                u[row[a], row[b]] = False
                left -= 1
    return np.array(tests, dtype=np.int64)


def fails(tests, fault):
    tests = np.asarray(tests)
    fault = [fault] if isinstance(fault[0], (int, np.integer)) else fault
    m = np.ones(len(tests), bool)
    for i, v in fault:
        m &= tests[:, i] == v
    return m


def found(tests, fault):
    return bool(fails(tests, fault).any())


def covered_tuples(tests, levels=LEVELS, t=2):
    tests = np.asarray(tests)
    n = 0
    for c in itertools.combinations(range(len(levels)), t):
        code = np.zeros(len(tests), dtype=np.int64)
        for i in c:
            code = code * levels[i] + tests[:, i]
        n += np.unique(code).size
    return int(n)


def make_field():
    """共通の場（種1701）：不具合 → 基本のテスト（同じ生成器で続けて作る）"""
    rng = np.random.default_rng(FIELD_SEED)
    singles, pairs, triples = make_faults(rng)
    base = build_cover(rng)
    return {"singles": singles, "pairs": pairs, "triples": triples, "base": base}


def field_check(f):
    need, n_ok = needed_pairs(forbid=FORBID)
    got = {"n_all": n_all(), "pairs": n_tuples(t=2), "triples": n_tuples(t=3), "quads": n_tuples(t=4),
           "allowed_all": n_ok, "allowed_pairs": int(sum(u.sum() for u in need.values())),
           "singles": [[i + 1, v + 1] for i, v in f["singles"]], "base_tests": int(len(f["base"])),
           "base_triple_found": int(sum(found(f["base"], x) for x in f["triples"])),
           "base_triples_covered": covered_tuples(f["base"], t=3)}
    got["all_match"] = all(got[k] == v for k, v in FIELD_EXPECTED.items())
    return got


def fault_text(x):
    x = [x] if isinstance(x[0], (int, np.integer)) else x
    return " & ".join(f"項目{i + 1}={v + 1}" for i, v in x)


def write_field_data(f):
    """data/ に場の不具合と基本のテストを書く（値は1から）"""
    rows = []
    for kind, lst in (("1つの値", f["singles"]), ("2項目", f["pairs"]), ("3項目", f["triples"])):
        for n, x in enumerate(lst, 1):
            rows.append({"kind": kind, "no": n, "fault": fault_text(x), "found_by_base": int(found(f["base"], x))})
    pd.DataFrame(rows).to_csv(DATA / "field_faults.csv", index=False)
    df = pd.DataFrame(f["base"] + 1, columns=[f"item{i + 1}" for i in range(len(LEVELS))])
    df.insert(0, "test", np.arange(1, len(df) + 1))
    df.to_csv(DATA / "field_base_tests.csv", index=False)
