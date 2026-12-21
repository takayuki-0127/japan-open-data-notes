"""共通：フォント・保存先・企画146の共通の場（場の種2541）"""
from pathlib import Path
import logging, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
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

# ---------------- 企画146 共通の場（場の種2541） ----------------
# 架空の畑のゲーム。日は1日目〜30日目。畑はマス（既定24）。作物は記号 A〜F の6種（場面3だけ G を足す）。
# 収穫は「個」で数える（ゲームの中のお金・売値は使わない）。
FIELD_SEED = 2541
DAYS = 30                      # 30日（30日目の終わりで数えるのを打ち切る。育ちかけは数えない）
TILES = 24                     # 畑のマスの数
PLANT_CAP = 8                  # 1日に植えられる数の上限（手間）
N_PLAYERS = 100                # 遊ぶ人100人
MAX_PLANT = 31                 # 1マスに植える回数の上限（乱数を前もって引く数。育つ日数1日でも30日で30回まで）
CROPS = ("A", "B", "C", "D", "E", "F", "G")
GROW = np.array([2, 3, 4, 6, 8, 12, 8])       # 植えてから取れるまでの日数（G は最初の育ち）
YIELD = np.array([1, 2, 4, 5, 7, 10, 3])      # 1回の収穫（個）
REGROW = np.array([0, 0, 0, 0, 0, 0, 3])      # 0＝1回取ったら終わり。G は取ったあと3日ごとにまた取れる
N_BASE = 6                                    # 共通の場で使う作物は A〜F の6種（G は場面3だけ）
BASE_PLAN = np.repeat(np.arange(6), 4)        # 基本の畑：マス1〜4 が A、5〜8 が B、…、21〜24 が F（早く育つ順）

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_146.md の「共通の場の確かめの値」）
    "base_total": 484, "base_daily_first10": [0, 0, 4, 8, 4, 16, 12, 20, 4, 24],
    "base_by_crop": [56, 72, 112, 80, 84, 80], "base_plantings": 180, "base_lost": 24,
    "type_first10": [1, 1, 0, 1, 1, 0, 1, 1, 1, 1], "offset_first10": [0, 1, 1, 0, 0, 0, 1, 0, 1, 1],
    "k_first10": [3, 2, 1, 1, 3, 3, 3, 3, 1, 2], "fav_first3": [["A", "E", "F"], ["A", "F"], ["A"]],
    "choice_p1_tile1_first5": ["E", "A", "F", "F", "F"], "n_daily": 48,
    "players_total_first5": [399, 360, 224, 112, 437], "players_mean_total": 410.73,
    "players_mean_daily_type": 470.229, "players_mean_2day_type": 355.808,
    "players_plantings_by_crop": [3012, 2387, 2324, 2058, 1444, 1567],
    "players_planters_by_crop": [37, 35, 35, 32, 27, 32], "players_late_tile_days_mean": 11.01,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_players(seed=FIELD_SEED, n=N_PLAYERS, tiles=TILES, max_plant=MAX_PLANT):
    """遊ぶ人 n 人を作る。乱数を引く順番（この順）：
    ① 来方 vtype：整数 0〜1 を n 個（0 毎日来る・1 2日に1回来る）
    ② 2日に1回の人の来る日 offset：整数 0〜1 を n 個（0 なら奇数日 1,3,5,…、1 なら偶数日 2,4,…。毎日来る人も引く）
    ③ 好きな作物の数 k：整数 1〜3 を n 個
    ④ 好きな作物の順：一様 0〜1 を (n, 6) 引き、人ごとに小さい順に並べた作物の番号（argsort、stable）。
       好きな作物＝その先頭 k 種
    ⑤ 植えるときに選ぶ乱数：一様 0〜1 を (n, tiles, max_plant) 引く。マス i に j 回目（0始まり）に植える作物＝
       好きな作物の floor(u[人, i, j]×k) 番目
    返り値 dict：vtype, offset, k, fav（(n,6) の並び）, choice（(n, tiles, max_plant) の作物の番号）"""
    rng = np.random.default_rng(seed)
    vtype = rng.integers(0, 2, n)
    offset = rng.integers(0, 2, n)
    k = rng.integers(1, 4, n)
    fav = np.argsort(rng.random((n, N_BASE)), axis=1, kind="stable")
    u = rng.random((n, tiles, max_plant))
    pick = np.floor(u * k[:, None, None]).astype(int)
    choice = np.take_along_axis(fav[:, None, :].repeat(tiles, axis=1), pick, axis=2)
    return dict(vtype=vtype, offset=offset, k=k, fav=fav, choice=choice)


def visits(vtype, offset, days=DAYS):
    """来る日の表 (n, days)。毎日来る人は全部 True。2日に1回の人は offset 0 なら奇数日、1 なら偶数日"""
    vtype = np.atleast_1d(vtype); offset = np.atleast_1d(offset)
    d = np.arange(1, days + 1)[None, :]
    every = np.ones((len(vtype), days), bool)
    alt = (d % 2) == np.where(offset == 0, 1, 0)[:, None]
    return np.where((vtype == 1)[:, None], alt, every)


def plan_choice(plan, n=1, max_plant=MAX_PLANT):
    """マスごとに決まった作物 plan（長さ＝マスの数）を、毎回同じ作物を植える choice (n, tiles, max_plant) にする"""
    plan = np.asarray(plan)
    return np.broadcast_to(plan[None, :, None], (n, len(plan), max_plant)).copy()


def grow(choice, visit, plant_cap=PLANT_CAP, work_cap=None, days=DAYS, grow_days=GROW, yields=YIELD,
         regrow=REGROW, last_plant_day=None, plant_days=None, tile_start=None):
    """畑を days 日回す（n 枚の畑を同時に）。choice (n, tiles, max_plant)：マス i の j 回目に植える作物。
    visit (n, days)：来る日。1日の進め方（来た日だけ、この順）：
      ① 取る：取れる日（植えた日＋育つ日数、G は以後3日ごと）がその日以前のマスを、マスの番号順に全部取る
         （work_cap があれば、取る数を work_cap まで。work_cap は場面7だけ）。1回で終わる作物のマスは空になる。
         取れる日より遅れて取ったら、遅れた日数を「取り遅れの日」に足す
      ② 植える：空いたマスに、マスの番号順に、plant_cap まで植える（work_cap があれば、植えかえ＝そのマスの
         2回目からの植え付けは、①で取った数と合わせて work_cap まで。そのマスの最初の植え付けは work_cap に数えない）。
         その日に取って空いたマスにもその日に植えられる（植えかえ）。
         last_plant_day があれば、その日より後は植えない。plant_days (n, days) があれば、True の日だけ植える。
         tile_start（長さ tiles、または (n, tiles)）があれば、マス i にはその日より前に植えない（植える日をずらす場面用）
    取れる日：植えた日 d、育つ日数 g なら d＋g 日目（その日に来れば取れる）。days 日目の終わりで打ち切る。
    返り値 dict：total (n)、daily (n, days)、by_crop (n, 7)、plantings (n, 7)（植えた回数）、
    lost (n, 7)（打ち切りの時に育ちかけ・取り残しだった数）、late (n)（取り遅れの日の合計、マス×日。
    取ったときに「取った日−取れる日」を足す。打ち切りの時に取り残しだった分は足さない）、
    late_n (n)（取れる日より遅れて取った回数）、
    harvests (n, tiles)（マスごとの取った回数）、cum (n, days)（累計）"""
    choice = np.asarray(choice)
    n, T, M = choice.shape
    crop = np.full((n, T), -1)            # 今植わっている作物（−1 空き）
    ripe = np.full((n, T), 10**6)         # 取れる日
    jn = np.zeros((n, T), int)            # これまでに植えた回数
    daily = np.zeros((n, days)); by_crop = np.zeros((n, 7)); plantings = np.zeros((n, 7), int)
    late = np.zeros(n); late_n = np.zeros(n, int); harvests = np.zeros((n, T), int)
    ts = None if tile_start is None else np.broadcast_to(np.asarray(tile_start), (n, T))
    rows = np.arange(n)[:, None]
    for d in range(1, days + 1):
        v = visit[:, d - 1][:, None]
        # ① 取る
        can = v & (crop >= 0) & (ripe <= d)
        if work_cap is not None:
            can = can & (np.cumsum(can, axis=1) <= work_cap)
        nh = can.sum(axis=1)
        if can.any():
            c = np.where(can, crop, 0)
            amt = np.where(can, yields[c], 0)
            daily[:, d - 1] = amt.sum(axis=1)
            np.add.at(by_crop, (np.broadcast_to(rows, c.shape)[can], c[can]), amt[can])
            late += np.where(can, d - ripe, 0).sum(axis=1)
            late_n += (can & (ripe < d)).sum(axis=1)
            harvests += can
            rg = regrow[c]
            again = can & (rg > 0)
            ripe = np.where(again, d + rg, ripe)
            done = can & (rg == 0)
            crop = np.where(done, -1, crop); ripe = np.where(done, 10**6, ripe)
        # ② 植える
        cap = np.full(n, plant_cap)
        ok = v[:, 0].copy()   # 来た日だけ植える
        if last_plant_day is not None and d > last_plant_day:
            ok[:] = False
        if plant_days is not None:
            ok &= plant_days[:, d - 1]
        empty = (crop < 0) & ok[:, None] & (jn < M)
        if ts is not None:
            empty &= ts <= d
        if work_cap is not None:          # 植えかえ（2回目からの植え付け）は、取った数と合わせて work_cap まで
            re = empty & (jn > 0)
            empty = (empty & (jn == 0)) | (re & (np.cumsum(re, axis=1) <= (work_cap - nh)[:, None]))
        sel = empty & (np.cumsum(empty, axis=1) <= cap[:, None])
        if sel.any():
            newc = np.take_along_axis(choice, np.minimum(jn, M - 1)[:, :, None], axis=2)[:, :, 0]
            crop = np.where(sel, newc, crop)
            ripe = np.where(sel, d + grow_days[np.where(sel, newc, 0)], ripe)
            np.add.at(plantings, (np.broadcast_to(rows, newc.shape)[sel], newc[sel]), 1)
            jn += sel
    lost = np.zeros((n, 7), int)
    has = crop >= 0
    np.add.at(lost, (np.broadcast_to(rows, crop.shape)[has], crop[has]), 1)
    return dict(total=daily.sum(axis=1), daily=daily, by_crop=by_crop, plantings=plantings, lost=lost,
                late=late, late_n=late_n, harvests=harvests, cum=np.cumsum(daily, axis=1))


def base_field(plan=BASE_PLAN, vtype=0, offset=0, **kw):
    """基本の畑：24マス（plan）、毎日来る、1日に植えるのは8マスまで、30日"""
    days = kw.pop("days", DAYS)
    return grow(plan_choice(plan, max_plant=days + 1), visits([vtype], [offset], days), days=days, **kw)


def rate_per_day(c):
    """式どおりの「1日あたりの収穫」＝1回の収穫÷育つ日数（G は長く続けたときの 1回の収穫÷3）"""
    return YIELD[c] / (REGROW[c] if REGROW[c] > 0 else GROW[c])


def field_check():
    """共通の場の確かめの値"""
    b = base_field()
    P = make_players()
    r = grow(P["choice"], visits(P["vtype"], P["offset"]))
    tot = r["total"]
    got = {
        "base_total": int(b["total"][0]),
        "base_daily_first10": [int(x) for x in b["daily"][0, :10]],
        "base_by_crop": [int(x) for x in b["by_crop"][0, :6]],
        "base_plantings": int(b["plantings"][0].sum()),
        "base_lost": int(b["lost"][0].sum()),
        "type_first10": [int(x) for x in P["vtype"][:10]],
        "offset_first10": [int(x) for x in P["offset"][:10]],
        "k_first10": [int(x) for x in P["k"][:10]],
        "fav_first3": [[CROPS[c] for c in P["fav"][i, :P["k"][i]]] for i in range(3)],
        "choice_p1_tile1_first5": [CROPS[c] for c in P["choice"][0, 0, :5]],
        "n_daily": int((P["vtype"] == 0).sum()),
        "players_total_first5": [int(x) for x in tot[:5]],
        "players_mean_total": round_half_up(tot.mean(), 3),
        "players_mean_daily_type": round_half_up(tot[P["vtype"] == 0].mean(), 3),
        "players_mean_2day_type": round_half_up(tot[P["vtype"] == 1].mean(), 3),
        "players_plantings_by_crop": [int(x) for x in r["plantings"][:, :6].sum(axis=0)],
        "players_planters_by_crop": [int(x) for x in (r["plantings"][:, :6] > 0).sum(axis=0)],
        "players_late_tile_days_mean": round_half_up(r["late"].mean(), 3),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
