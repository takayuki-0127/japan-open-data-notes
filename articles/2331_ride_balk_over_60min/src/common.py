"""共通：フォント・保存先・企画128の共通の場（場の種2325）"""
from pathlib import Path
from collections import deque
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


# ---------------- 企画128 共通の場 ----------------
FIELD_SEED = 2325
DAYS = 60                       # 60日
HOURS = 10                      # 9:00〜19:00 に来る（時刻は 9:00 からの秒、整数）
OPEN_S = HOURS * 3600           # 36,000秒。来るのはこの前まで。乗せるのは列が空になるまで続ける
RATE_BASE = np.array([120, 180, 240, 280, 280, 250, 210, 180, 140, 120], dtype=float)   # 時間帯ごとに来る人（人/時、9時台〜18時台、平均200）
SIZE_P_BASE = (0.10, 0.40, 0.15, 0.30, 0.05)   # 組の人数1〜5人の割合（平均2.8人）
ROWS = 4                        # 1台8席＝2席×4列
SEATS_PER_ROW = 2
CAR_INTERVAL = 120              # 2分おきに出る（9:02 が最初）
SKIP_MAX = 10                   # 席を埋めるとき、入らない組は飛ばして後ろの組を見る。飛ばすのは1台・1つの列で10組まで（0なら前の組を抜かさない）

FIELD_EXPECTED = {
    "day1_groups": 720, "day1_people": 1998, "day1_first3_t": [16, 109, 143], "day1_first3_size": [5, 2, 4],
    "total_groups": 42907, "total_people": 119892, "mean_wait_min": 29.057, "mean_daymax_min": 60.969,
    "max_daymax_min": 103.05, "waste_per_car": 0.825, "cars_per_day": 302.917, "over_8x_cars": 1.213,
}


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def mean_size(size_p=SIZE_P_BASE):
    return float(np.dot(np.arange(1, 6), size_p))


def sizes_from_u(u_size, size_p=SIZE_P_BASE):
    """組の人数：u_size を累積の割合と比べて 1〜5 人にする（u が累積の境ちょうどなら上の人数）"""
    cum = np.cumsum(size_p); cum[-1] = 1.0
    return (np.searchsorted(cum, u_size, side="right") + 1).astype(np.int64)


def make_field(seed=FIELD_SEED, days=DAYS, rates=RATE_BASE, size_p=SIZE_P_BASE, day_factor=None):
    """場：日ごとに来る組を作る（この順で引く）。
    1日ごとに ①時間帯10個の組の数 n_h ～ でたらめに起きる回数の分布（平均＝来る人/時×f÷組の人数の平均）
    ②時間帯の中の位置 t_frac（一様、N個）③u_size（一様、N個）④u_pri（一様、N個）⑤u_single（一様、N個）
    到着の秒＝floor((h＋t_frac)×3600)。時刻の順に並べ（同じ秒は引いた順）、③〜⑤も同じ並べ方で並べる。
    day_factor：日ごとの倍率の配列（None なら全日1）"""
    rng = np.random.default_rng(seed)
    mg = mean_size(size_p)
    rates = np.asarray(rates, dtype=float)
    out = []
    for d in range(days):
        f = 1.0 if day_factor is None else float(day_factor[d])
        n_h = rng.poisson(rates * f / mg)
        N = int(n_h.sum())
        t_frac = rng.random(N); u_size = rng.random(N); u_pri = rng.random(N); u_single = rng.random(N)
        hour = np.repeat(np.arange(len(rates)), n_h)
        t = np.floor((hour + t_frac) * 3600).astype(np.int64)
        o = np.argsort(t, kind="stable")
        out.append({"t": t[o], "hour": hour[o], "u_size": u_size[o], "u_pri": u_pri[o], "u_single": u_single[o]})
    return out


def dispatch_times(slow=None, interval=CAR_INTERVAL, n_max=2000):
    """出る時刻：0秒から interval ずつ（最初は120秒＝9:02）。slow=(a, b, s) なら、時刻 a 以上 b 未満から出る台の次の間隔を s 秒にする"""
    ts, t = [], 0
    for _ in range(n_max):
        step = interval
        if slow is not None and slow[0] <= t < slow[1]:
            step = slow[2]
        t += step
        ts.append(t)
    return np.array(ts, dtype=np.int64)


def simulate_day(day, size_p=SIZE_P_BASE, p_pri=0.0, pri_rows=ROWS, q_single=0.0, single_line=False,
                 balk_people=None, times=None, skip_max=SKIP_MAX, row_rule=True):
    """1日を動かす。
    組：sizes_from_u(u_size)。優先の券：u_pri＜p_pri（p_pri は数か時間帯10個の配列）。
    ひとり乗り：single_line のとき、優先でない組で u_single＜q_single の組は、人がばらばらにひとり乗りの列へ並ぶ。
    台ごとの乗せ方（時刻 T の台。到着が T 以下の組はこの台の前に列に入る）：
      ① 優先の列を前から見て、入る組から乗せる（入らない組は飛ばす。飛ばすのは skip_max 組まで）。
         優先の組が使った列が pri_rows 列に届いたら止める（届く前なら、その組で pri_rows を超えてもよい）
      ② ふつうの列を前から見て、残りの列に入る組から乗せる（同じく skip_max 組まで飛ばす）
      ③ まだ列が空いていれば、優先の列をもう一度見る（列の数の上限なし）
      ④ 残った席（奇数の組の隣の席と空いた列の席）に、ひとり乗りの列の前から1人ずつ乗せる
    組は ceil(人数/2) 列を使い、ほかの組と同じ列に座らない（row_rule=False なら列を使わず席の数だけで数える）。
    balk_people：ふつうの列に並ぶ組は、着いたときにふつうの列に並んでいる人数がこの数を超えていたら並ばずに帰る。
    返り値：groups（size, line 0=ふつう/1=優先/2=ひとり乗り, t, board 乗った時刻（ひとり乗りは最後の人）, wait_person_sum 人ごとの待ちの合計秒, balk）
            cars（T, riders, empty, left 乗せたあと列に残った人数（3つの列の合計））"""
    t = day["t"]; N = len(t)
    size = sizes_from_u(day["u_size"], size_p)
    hour = day["hour"]
    pp = np.asarray(p_pri, dtype=float)
    pp_g = pp[hour] if pp.ndim == 1 else np.full(N, float(pp))
    pri = day["u_pri"] < pp_g
    single = (~pri) & (day["u_single"] < q_single) if single_line else np.zeros(N, dtype=bool)
    line = np.where(pri, 1, np.where(single, 2, 0)).astype(np.int64)
    if row_rule:
        need = (size + 1) // 2
        cap_units = ROWS
    else:
        need = size.copy()
        cap_units = ROWS * SEATS_PER_ROW
    board = np.full(N, -1, dtype=np.int64)
    wsum = np.zeros(N, dtype=np.int64)
    balk = np.zeros(N, dtype=bool)
    left_single = size.copy()
    times = dispatch_times() if times is None else times
    qn, qp, qs = deque(), deque(), deque()     # qs は (組, 着いた秒) を1人ずつ
    n_people_normal = 0
    cars_T, cars_r, cars_e, cars_l = [], [], [], []
    i = 0
    for T in times:
        T = int(T)
        while i < N and t[i] <= T:
            if line[i] == 0:
                if balk_people is not None and n_people_normal > balk_people:
                    balk[i] = True
                else:
                    qn.append(i); n_people_normal += size[i]
            elif line[i] == 1:
                qp.append(i)
            else:
                for _ in range(size[i]):
                    qs.append(i)
            i += 1
        free = cap_units
        half = 0          # 奇数の組の隣で空いた席
        riders = 0

        def scan(q, limit):
            nonlocal free, half, riders
            used = 0
            k = 0
            while k < len(q) and free > 0 and used < limit:
                g = q[k]
                if need[g] <= free:
                    del q[k]
                    free -= need[g]; used += need[g]
                    riders += size[g]
                    board[g] = T; wsum[g] = (T - t[g]) * size[g]
                    if row_rule and size[g] % 2 == 1:
                        half += 1
                else:
                    k += 1          # 飛ばした組の数
                    if k > skip_max:
                        break
            return used

        scan(qp, pri_rows if row_rule else pri_rows * SEATS_PER_ROW)
        before = riders
        scan(qn, cap_units)
        n_people_normal -= riders - before
        if free > 0:
            scan(qp, cap_units)
        seats_free = (free * SEATS_PER_ROW + half) if row_rule else free
        while seats_free > 0 and qs:
            g = qs.popleft()
            seats_free -= 1; riders += 1
            wsum[g] += T - t[g]
            left_single[g] -= 1
            if left_single[g] == 0:
                board[g] = T
        left = n_people_normal + sum(int(size[g]) for g in qp) + len(qs)
        cars_T.append(T); cars_r.append(riders); cars_e.append(SEATS_PER_ROW * ROWS - riders); cars_l.append(left)
        if i >= N and not qn and not qp and not qs and T >= OPEN_S:
            break
    else:
        raise RuntimeError("出る時刻が足りない")
    # 最後に人を乗せた台までを残す
    cars_r = np.array(cars_r); last = int(np.nonzero(cars_r > 0)[0][-1]) if (cars_r > 0).any() else -1
    cars = {"T": np.array(cars_T[:last + 1]), "riders": cars_r[:last + 1], "empty": np.array(cars_e[:last + 1]),
            "left": np.array(cars_l[:last + 1])}
    groups = {"size": size, "line": line, "t": t, "board": board, "wait_person_sum": wsum, "balk": balk}
    return groups, cars


def run_field(field, **kw):
    """場の全日を simulate_day で動かし、(groups, cars) の list を返す"""
    return [simulate_day(d, **kw) for d in field]


def line_stats(res, line=0, sizes=None):
    """列ごとの待ち（分）：
    mean＝乗った人の人ごとの待ちの平均（全日まとめて、人の数で重みづけ）
    max_mean＝1日の最長の待ち（その列で乗った組の待ちの最大）の全日平均、max_max＝その最大
    people＝乗った人の数の1日平均、balk＝並ばずに帰った人の数の1日平均（ふつうの列）"""
    W = P = 0; MX = []; B = []
    for g, c in res:
        ok = (g["board"] >= 0) & (g["line"] == line)
        if sizes is not None:
            ok &= np.isin(g["size"], sizes)
        W += int(g["wait_person_sum"][ok].sum()); P += int(g["size"][ok].sum())
        if ok.any():
            MX.append(float((g["board"] - g["t"])[ok].max()) / 60)
        B.append(int(g["size"][g["balk"]].sum()))
    return {"mean": W / P / 60 if P else float("nan"), "max_mean": float(np.mean(MX)) if MX else float("nan"),
            "max_max": float(np.max(MX)) if MX else float("nan"), "people": P / len(res), "balk": float(np.mean(B))}


def seat_stats(res):
    """席：waste_per_car＝列に人が残ったまま出た台（left＞0）の空いた席の平均、waste_per_day＝その空いた席の1日の合計の平均、
    cars＝1日に出た台の数の平均（最初の台から最後に人を乗せた台まで）、riders＝1日に乗った人の平均、
    empty_all_per_day＝出た台すべての空いた席の1日の合計の平均、over＝8×出た台の数÷乗った人（全日の合計どうし）"""
    wsum = wn = 0; cars = []; riders = []; eall = []
    for g, c in res:
        m = c["left"] > 0
        wsum += int(c["empty"][m].sum()); wn += int(m.sum())
        cars.append(len(c["T"])); riders.append(int(c["riders"].sum())); eall.append(int(c["empty"].sum()))
    return {"waste_per_car": wsum / wn, "waste_per_day": wsum / len(res), "cars": float(np.mean(cars)),
            "riders": float(np.mean(riders)), "empty_all_per_day": float(np.mean(eall)),
            "over": SEATS_PER_ROW * ROWS * sum(cars) / sum(riders)}


def field_check():
    """共通の場の確かめの値を出す（場の種2325、60日、基準の乗せ方：優先なし・ひとり乗りなし・帰る人なし）。
    返す値は四捨五入（round half up）したもの。raw に丸める前の値"""
    F = make_field()
    d1 = F[0]
    size1 = sizes_from_u(d1["u_size"])
    res = run_field(F)
    ls = line_stats(res); ss = seat_stats(res)
    raw = {"day1_groups": len(d1["t"]), "day1_people": int(size1.sum()),
           "day1_first3_t": [int(v) for v in d1["t"][:3]], "day1_first3_size": [int(v) for v in size1[:3]],
           "total_groups": int(sum(len(d["t"]) for d in F)), "total_people": int(sum(sizes_from_u(d["u_size"]).sum() for d in F)),
           "mean_wait_min": ls["mean"], "mean_daymax_min": ls["max_mean"], "max_daymax_min": ls["max_max"],
           "waste_per_car": ss["waste_per_car"], "cars_per_day": ss["cars"], "over_8x_cars": ss["over"]}
    got = {k: (round_half_up(v, 3) if isinstance(v, float) else v) for k, v in raw.items()}
    return got, raw
