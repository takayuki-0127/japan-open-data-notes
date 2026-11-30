"""共通：フォント・保存先・企画75の共通の場（架空の倉庫・品・注文）・道のり・まとめ方・回り方"""
from pathlib import Path
import logging, warnings
import numpy as np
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


# ---- 企画75の共通の場 ----
FIELD_SEED = 1689          # 共通の場を作る乱数（企画の最初の記事番号）
N_ITEMS = 400
N_AISLES, AISLE_LEN, AISLE_GAP, CELLS = 10, 20.0, 3.0, 20
DAYS, PER_DAY = 20, 800
N_ORDERS = DAYS * PER_DAY
EXPONENT = 0.8             # 順位 r の品の出る割合は r の −0.8 乗に比例
LINE_CAP = 40              # 1回の品数（行の数）の上限
FIELD_EXPECTED = {"rank_of_item1": 184, "lam_of_item1": 10, "lines_mean": 3.0114, "lines_max": 10,
                  "qty_mean": 5.5364, "per_order_k1": 93.1964, "per_order_k10": 24.4208, "trips_k10": 1612}


def shares(rank, exponent=EXPONENT):
    """品番 n（0始まりの添字 n−1）の出る割合：順位の −exponent 乗に比例、合計1"""
    w = rank.astype(float) ** (-exponent)
    return w / w.sum()


def choice_noreplace(rng, k, p):
    """rng.choice(400, k, replace=False, p=p) と同じ引き方（同じ乱数を同じ順に使う）を、入力の確かめを省いて速くしたもの。
    場の注文を作り直して一致することを check_field で確かめる"""
    found = np.empty(k, dtype=np.int64)
    n = 0
    pp = None
    while n < k:
        x = rng.random(k - n)
        if n > 0:
            if pp is None:
                pp = p.copy()
            pp[found[:n]] = 0
            cdf = np.cumsum(pp)
        else:
            cdf = np.cumsum(p)
        cdf /= cdf[-1]
        new = cdf.searchsorted(x, side="right")
        _, ui = np.unique(new, return_index=True)
        ui.sort()
        new = new.take(ui)
        found[n:n + new.size] = new
        n += new.size
    return found


def gen_orders(rng, p, lam, n_orders=N_ORDERS, fast=False):
    """来た順に1件ずつ：品数（1＋ポアソン平均2）→ 品（出る割合に比例、重ならない）→ 品ごとの個数（1＋ポアソン平均 λ−1）
    返り値：ptr（件ごとの行の始まり、長さ n_orders+1）、items（品番1〜400）、qty。
    fast=True は品の引き方に choice_noreplace を使う（結果は同じ）"""
    ptr = np.zeros(n_orders + 1, dtype=np.int64)
    items, qty = [], []
    for i in range(n_orders):
        k = 1 + int(rng.poisson(2))
        it = choice_noreplace(rng, k, p) if fast else rng.choice(N_ITEMS, k, replace=False, p=p)
        q = 1 + rng.poisson(lam[it] - 1)
        items.append(it + 1); qty.append(q)
        ptr[i + 1] = ptr[i] + k
    return ptr, np.concatenate(items), np.concatenate(qty)


def make_field():
    """種1689で、品の順位 → 品ごとの λ → 16,000件の注文 の順に引く"""
    rng = np.random.default_rng(FIELD_SEED)
    rank = rng.permutation(N_ITEMS) + 1          # 品番 n の順位は rank[n-1]
    lam = rng.integers(1, 11, N_ITEMS)
    p = shares(rank)
    ptr, items, qty = gen_orders(rng, p, lam)
    return {"rank": rank, "lam": lam, "p": p, "ptr": ptr, "items": items, "qty": qty}


# ---- 置き場所（区画の位置：通路の番号 1〜、y） ----
def layout_by_number(n_aisles=N_AISLES, cells=CELLS):
    """品番の順：品番 n を通路 ⌈n÷(2×cells)⌉、t=(n−1) mod (2×cells) が cells 未満なら左側・以上なら右側、区画 (t mod cells)+1"""
    per = 2 * cells
    n = np.arange(1, N_ITEMS + 1)
    aisle = (n - 1) // per + 1
    t = (n - 1) % per
    cell = t % cells + 1
    return aisle, cell - 0.5


def slot_order(n_aisles=N_AISLES, cells=CELLS, gap=AISLE_GAP):
    """区画を出口からの道のり x＋y の短い順に（同じなら通路の番号の小さい順、同じ通路なら左側が先）"""
    rows = []
    for a in range(1, n_aisles + 1):
        for side in (0, 1):
            for j in range(1, cells + 1):
                rows.append((gap * (a - 1) + j - 0.5, a, side, j))
    rows.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
    return np.array([r[1] for r in rows]), np.array([r[3] - 0.5 for r in rows])


def layout_by_score(score, n_aisles=N_AISLES, cells=CELLS, gap=AISLE_GAP):
    """score の大きい品から、出口に近い区画（slot_order の順）へ置く。同じ score なら品番の小さい品が先"""
    sa, sy = slot_order(n_aisles, cells, gap)
    order = np.lexsort((np.arange(N_ITEMS), -np.asarray(score, dtype=float)))
    aisle = np.empty(N_ITEMS, dtype=np.int64); y = np.empty(N_ITEMS)
    aisle[order] = sa; y[order] = sy
    return aisle, y


# ---- 道のり ----
def walk(a1, y1, a2, y2, gap=AISLE_GAP, length=AISLE_LEN):
    """同じ通路は |y1−y2|、違う通路は |x1−x2|＋min(y1＋y2, 2L−y1−y2)。出口は通路1・y＝0"""
    if a1 == a2:
        return abs(y1 - y2)
    return gap * abs(a1 - a2) + min(y1 + y2, 2 * length - y1 - y2)


# ---- まとめ方 ----
def batch_fifo(ptr, k, cap=LINE_CAP, per_day=PER_DAY):
    """来た順に k 件まで。次の注文で行の数が cap を超えるならその注文から次の回。日をまたがない。
    返り値：件ごとの回の番号"""
    n = len(ptr) - 1
    lines = np.diff(ptr)
    bid = np.empty(n, dtype=np.int64)
    b = -1; cnt = 0; ln = 0
    for i in range(n):
        if i % per_day == 0 or cnt >= k or ln + lines[i] > cap:
            b += 1; cnt = 0; ln = 0
        bid[i] = b; cnt += 1; ln += lines[i]
    return bid


# ---- 回り方 ----
def trip_lengths(bid_lines, aisle_lines, y_lines, n_trips, n_aisles=N_AISLES, gap=AISLE_GAP,
                 length=AISLE_LEN, route="s"):
    """回ごとの道のり。route="s"：品のある通路を全部通り抜ける（m が奇数なら最後の通路は奥の品まで行って戻る）
    route="return"：品のある通路ごとに手前から奥の品まで行って戻る"""
    deep = np.full((n_trips, n_aisles), -1.0)
    np.maximum.at(deep, (bid_lines, aisle_lines - 1), y_lines)
    has = deep >= 0
    m = has.sum(axis=1)
    last = n_aisles - 1 - np.argmax(has[:, ::-1], axis=1)       # いちばん右の通路（0始まり）
    xm = gap * last
    if route == "s":
        deep_last = deep[np.arange(n_trips), last]
        return np.where(m % 2 == 0, 2 * xm + length * m, 2 * xm + length * (m - 1) + 2 * deep_last)
    return 2 * xm + 2 * np.where(has, deep, 0).sum(axis=1)


def per_order_distance(ptr, items, aisle_of, y_of, bid, route="s", n_aisles=N_AISLES, length=AISLE_LEN):
    """1件あたりの道のり（全部の回の道のりの合計÷件数）と回ごとの道のり"""
    lines = np.diff(ptr)
    bl = np.repeat(bid, lines)
    n_trips = int(bid.max()) + 1
    tl = trip_lengths(bl, aisle_of[items - 1], y_of[items - 1], n_trips, n_aisles=n_aisles,
                      length=length, route=route)
    return float(tl.sum() / (len(ptr) - 1)), tl


def check_field(f):
    lines = np.diff(f["ptr"])
    a, y = layout_by_number()
    k1, _ = per_order_distance(f["ptr"], f["items"], a, y, batch_fifo(f["ptr"], 1))
    b10 = batch_fifo(f["ptr"], 10)
    k10, _ = per_order_distance(f["ptr"], f["items"], a, y, b10)
    got = {"rank_of_item1": int(f["rank"][0]), "lam_of_item1": int(f["lam"][0]),
           "lines_mean": round(float(lines.mean()), 4), "lines_max": int(lines.max()),
           "qty_mean": round(float(f["qty"].mean()), 4), "per_order_k1": round(k1, 4),
           "per_order_k10": round(k10, 4), "trips_k10": int(b10.max()) + 1}
    ok = all(abs(got[k] - FIELD_EXPECTED[k]) < 1e-9 for k in FIELD_EXPECTED)
    # 速い引き方で場の注文を作り直し、同じになることも確かめる
    rng = np.random.default_rng(FIELD_SEED)
    rank = rng.permutation(N_ITEMS) + 1
    lam = rng.integers(1, 11, N_ITEMS)
    ptr, items, qty = gen_orders(rng, shares(rank), lam, fast=True)
    got["fast_draw_same"] = bool(np.array_equal(ptr, f["ptr"]) and np.array_equal(items, f["items"])
                                 and np.array_equal(qty, f["qty"]))
    return got, ok and got["fast_draw_same"]
