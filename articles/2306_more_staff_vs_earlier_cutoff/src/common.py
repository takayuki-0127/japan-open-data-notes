"""共通：フォント・保存先・企画126の共通の場（場の種2301）"""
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


# ---------------- 企画126 共通の場 ----------------
FIELD_SEED = 2301
WARM_DAYS = 7                  # 助走の7日（数えない）。場の0〜6日目
DAYS = 90                      # 数える90日。場の7〜96日目（1日目＝月曜）
FIELD_DAYS = WARM_DAYS + DAYS  # 注文の来る日：97日
TAIL_DAYS = 3                  # 注文の来ない後ろの3日（最後の日の注文を片づけきるため。数えない）
MAXN = 8000                    # 1日ごとに引く注文の乱数の数（その日の件数 N のうち先頭 N 件を使う）
BASE_ORDERS = 3000             # 1日の注文の基準の件数（企画案の6,000件から変えた）
WEEK = (1.35, 1.15, 1.00, 0.93, 0.88, 0.80, 0.89)   # 曜日の倍率（月〜日、合計7で平均1）
DAY_SD = 0.10                  # 日の振れ：exp(0.10×zd − 0.10²÷2)
NOON_W, NOON_MU, NOON_SD = 0.35, 720.0, 90.0   # 昼の山：12:00 中心、標準偏差90分
EVE_W, EVE_MU, EVE_SD = 0.40, 1260.0, 90.0     # 夜の山：21:00 中心、標準偏差90分（残り0.25は0〜24時に一様）
ITEM_Q = 4.0 / 9.0             # 品の数＝1＋floor(ln(1−uk)/ln(4/9))（2品目以降の平均0.8、品の数の平均1.8）
T_BASE, T_ITEM, T_SD = 1.2, 1.0, 0.3            # 1件の時間（分）＝(1.2＋1.0×品の数)×exp(0.3×zt − 0.3²÷2)、平均3.0分
PEOPLE = 20                    # 作業の人数（8:00〜12:00 と 13:00〜17:00 は20人、12:00〜13:00 は16人）
WORK_START, WORK_END = 480, 1020   # 作業は8:00〜17:00
LUNCH_START, LUNCH_END, LUNCH_RATIO = 720, 780, 0.8   # 12:00〜13:00 は交代で休むので人数の0.8倍
CUTOFF = 840                   # 締め時刻 14:00（分）
TRUCK = 1020                   # トラック 17:00（分）
MIN_DAY = 1440

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_126.md の 3. の表の値。2026-12-16 レビューで古い値から直した）
    "day1_first3_tod_s": [105, 131, 181], "day1_first3_items": [2, 1, 2], "day1_first3_proc_s": [167, 124, 152],
    "n_day1to7": [4379, 3233, 2853, 2665, 3215, 2298, 2784], "n_total90": 270396,
    "items_mean": 1.802, "proc_mean_min": 3.001, "pre_share_pct": 47.295,
    "rate_pre_pct": 95.813, "rate_all_pct": 45.314, "days_pre_lt70": 2, "days_left": 19, "left_total": 5355,
    "pile9_mean": 1578.722, "clear_mean_min": 785.1, "days_not_cleared": 0,
}


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def hhmm(minute):
    """1日の中の分（0〜1440、小数可）を "H:MM" に（切り捨て）"""
    m = int(np.floor(minute))
    return f"{m // 60}:{m % 60:02d}"


def draw_field(seed=FIELD_SEED, days=FIELD_DAYS, maxn=MAXN):
    """場の乱数：1日ずつ zd（1個）、uc・za・uf・uk・zt（MAXN 個ずつ）をこの順に引く"""
    rng = np.random.default_rng(seed)
    zd = np.empty(days); uc = np.empty((days, maxn)); za = np.empty((days, maxn))
    uf = np.empty((days, maxn)); uk = np.empty((days, maxn)); zt = np.empty((days, maxn))
    for d in range(days):
        zd[d] = rng.standard_normal()
        uc[d] = rng.random(maxn); za[d] = rng.standard_normal(maxn); uf[d] = rng.random(maxn)
        uk[d] = rng.random(maxn); zt[d] = rng.standard_normal(maxn)
    return dict(zd=zd, uc=uc, za=za, uf=uf, uk=uk, zt=zt)


def day_counts(fld, base=BASE_ORDERS, week=WEEK, day_sd=DAY_SD):
    """その日の注文の件数 N＝floor(基準×曜日の倍率×exp(0.10×zd − 0.10²÷2)＋0.5)"""
    days = len(fld["zd"])
    wk = np.array([week[d % 7] for d in range(days)])
    return np.floor(base * wk * np.exp(day_sd * fld["zd"] - day_sd ** 2 / 2) + 0.5).astype(np.int64)


def make_orders(fld, base=BASE_ORDERS, week=WEEK, noon_mu=NOON_MU, eve_mu=EVE_MU,
                extra_items=None, tod_override=None):
    """注文の表を作る（来た時刻の順）。
    来た時刻（その日の0時からの分）：uc＜0.35 なら 昼の山 noon_mu＋90×za、0.35≦uc＜0.75 なら 夜の山 eve_mu＋90×za、
    それ以外は 1440×uf。1440で割った余りにし（同じ日のうちに折り返す）、秒の整数 floor(分×60) にする。
    1件の時間（秒の整数）＝floor((1.2＋1.0×品の数)×exp(0.3×zt − 0.045)×60＋0.5)。
    extra_items：(日, MAXN) の整数を品の数に足す（場面5など）。tod_override：(日, MAXN) の分（NaN は置きかえない）。
    返り値：day（来た日）、arr_s（場の0日目0時からの秒）、tod_s（その日の0時からの秒）、items、proc_s（秒）、pool（その日の何番目の乱数か）"""
    n = day_counts(fld, base, week)
    if n.max() > fld["uc"].shape[1]:
        raise RuntimeError("乱数が足りない")
    days = len(n)
    D, TOD, IT, PR, POOL = [], [], [], [], []
    for d in range(days):
        k = int(n[d])
        uc, za, uf, uk, zt = (fld[x][d, :k] for x in ("uc", "za", "uf", "uk", "zt"))
        tod = np.where(uc < NOON_W, noon_mu + NOON_SD * za,
                       np.where(uc < NOON_W + EVE_W, eve_mu + EVE_SD * za, 1440.0 * uf))
        if tod_override is not None:
            o = tod_override[d, :k]
            tod = np.where(np.isnan(o), tod, o)
        tod = np.mod(tod, 1440.0)
        items = 1 + np.floor(np.log(1.0 - uk) / np.log(ITEM_Q)).astype(np.int64)
        if extra_items is not None:
            items = items + extra_items[d, :k]
        proc = np.floor((T_BASE + T_ITEM * items) * np.exp(T_SD * zt - T_SD ** 2 / 2) * 60 + 0.5).astype(np.int64)
        D.append(np.full(k, d)); TOD.append(np.floor(tod * 60).astype(np.int64)); IT.append(items); PR.append(proc)
        POOL.append(np.arange(k))
    day = np.concatenate(D); tod_s = np.concatenate(TOD)
    arr_s = day * 86400 + tod_s
    o = np.argsort(arr_s, kind="stable")
    return dict(day=day[o], arr_s=arr_s[o], tod_s=tod_s[o], items=np.concatenate(IT)[o],
                proc_s=np.concatenate(PR)[o], pool=np.concatenate(POOL)[o])


def staff_minutes(people=PEOPLE, start=WORK_START, end=WORK_END, lunch=(LUNCH_START, LUNCH_END),
                  lunch_ratio=LUNCH_RATIO, extra=()):
    """1日の分ごとの手の量（人・秒）。作業の時間は people×60、昼休みの時間は floor(people×0.8×60＋0.5)。
    extra：((始め分, 終わり分, 人数), …) をその時間に置きかえる（場面7の夕方など）"""
    c = np.zeros(MIN_DAY, dtype=np.int64)
    c[start:end] = people * 60
    if lunch is not None:
        c[lunch[0]:lunch[1]] = int(np.floor(people * lunch_ratio * 60 + 0.5))
    for a, b, p in extra:
        c[a:b] = int(np.floor(p * 60 + 0.5))
    return c


def simulate(od, cutoff=CUTOFF, truck=TRUCK, cap_day=None, rule="arrival", cap_days=None):
    """出荷の作業を1分刻みで進める。
    ・締め時刻より前に来た注文（tod_s＜cutoff×60）は、来た分の次の分から作業できる。締めたあとの注文は翌日から（翌日の扱い）。
    ・作業の人の手を1つにまとめ、並んでいる注文に1分ごとに手の量（人・秒）を順に当てる（1件を何人かで分けて進められると見なす）。
    ・rule="arrival"：来た順（前の日までの残りが先）。rule="today_first"：その日に来た締めまでの注文を先に、前の日までの残りはあと。
    ・その日の truck（分）までに詰め終わった注文はその日のトラックで出る（分 m の終わりに終わった注文は m＜truck なら当日）。
      それより後に終わった注文は翌日のトラック。
    cap_day：1日の分ごとの手の量（既定 staff_minutes()）。cap_days：日ごとに変えるときの (日数, 1440) の配列。
    返り値：done_min（場の0日目0時からの分。その分の終わりに詰め終わった。終わらなければ −1）、ship_day（出た日、出なければ −1）、
    same（来た日に出た）、pre（締めより前に来た）"""
    if cap_day is None:
        cap_day = staff_minutes()
    n = len(od["day"])
    total_days = int(od["day"].max()) + 1 + TAIL_DAYS
    arr_min = od["arr_s"] // 60
    pre = od["tod_s"] < cutoff * 60
    done = np.full(n, -1, dtype=np.int64)
    rem = od["proc_s"].astype(np.int64).copy()
    start_of = np.searchsorted(od["day"], np.arange(total_days + 1), side="left")
    low = np.empty(0, dtype=np.int64)            # 前の日までの残り（来た順）
    for D in range(total_days):
        cap = cap_days[D] if cap_days is not None else cap_day
        a0, a1 = (start_of[D], start_of[D + 1]) if D < len(start_of) - 1 else (n, n)
        today = np.arange(a0, a1)
        hi = today[pre[a0:a1]]                   # その日に来た締めまでの注文
        post = today[~pre[a0:a1]]
        el = (arr_min[hi] - D * MIN_DAY + 1).astype(np.int64)
        spill = el >= MIN_DAY                    # 23:59 台に来て当日に作業できない注文は翌日の残りへ
        hi_ok, hi_sp = hi[~spill], hi[spill]
        el = el[~spill]
        a_hi = np.bincount(el, weights=rem[hi_ok], minlength=MIN_DAY).astype(np.int64)
        if rule == "arrival":
            first, second = ("low", "hi")
        elif rule == "today_first":
            first, second = ("hi", "low")
        else:
            raise ValueError(rule)
        W = {"low": int(rem[low].sum()), "hi": 0}
        S = {"low": np.zeros(MIN_DAY, dtype=np.int64), "hi": np.zeros(MIN_DAY, dtype=np.int64)}
        s_low = s_hi = 0
        capl = cap.tolist(); ahl = a_hi.tolist()
        for m in range(MIN_DAY):
            c = capl[m]
            W["hi"] += ahl[m]
            for q in (first, second):
                if c <= 0:
                    break
                s = W[q] if W[q] < c else c
                W[q] -= s; c -= s
                if q == "low":
                    s_low += s
                else:
                    s_hi += s
            S["low"][m] = s_low; S["hi"][m] = s_hi
        for q, idx in (("low", low), ("hi", hi_ok)):
            if len(idx) == 0:
                continue
            pos = np.cumsum(rem[idx])
            Sq = S[q]
            m_done = np.searchsorted(Sq, pos, side="left")
            fin = m_done < MIN_DAY
            done[idx[fin]] = D * MIN_DAY + m_done[fin]
            left = idx[~fin]
            if len(left):
                rem[left] = np.minimum(rem[left], pos[~fin] - Sq[-1])
            rem[idx[fin]] = 0
        new_low = np.concatenate([low[done[low] < 0], hi_ok[done[hi_ok] < 0], hi_sp, post])
        low = np.sort(new_low, kind="stable")    # 表は来た順なので、番号の順＝来た順
    dm = done % MIN_DAY
    ship = np.where(done < 0, -1, np.where(dm < truck, done // MIN_DAY, done // MIN_DAY + 1))
    same = ship == od["day"]
    return dict(done_min=done, ship_day=ship, same=same, pre=pre)


def daily(od, res, days=range(WARM_DAYS, FIELD_DAYS)):
    """数える日ごと：n_all（その日に来た件数）、n_pre（締めまでに来た件数）、n_same（その日に出た件数）、
    rate_pre＝n_same÷n_pre（締めまでの注文に対する当日の割合）、rate_all＝n_same÷n_all（その日の注文全部に対する割合）、
    left＝n_pre−n_same（締めまでの注文の積み残し）"""
    d = od["day"]
    nd = int(FIELD_DAYS)
    n_all = np.bincount(d, minlength=nd)[list(days)]
    n_pre = np.bincount(d, weights=res["pre"], minlength=nd)[list(days)].astype(np.int64)
    n_same = np.bincount(d, weights=res["same"], minlength=nd)[list(days)].astype(np.int64)
    return dict(n_all=n_all, n_pre=n_pre, n_same=n_same, rate_pre=n_same / n_pre, rate_all=n_same / n_all,
                left=n_pre - n_same)


def morning_pile(od, res, at=540, days=range(WARM_DAYS, FIELD_DAYS)):
    """その日の at 分（既定9:00）の時点で残っている注文：at より前に来て、at までに詰め終わっていない注文。
    件数 pile と、その山の最後の1件が終わった時刻 clear（その日の0時からの分。分 m の終わり＝m＋1。
    その日の17:00までに終わらなければ NaN）を返す"""
    piles, clears = [], []
    for D in days:
        t0 = D * MIN_DAY + at
        inpile = (od["arr_s"] < t0 * 60) & ((res["done_min"] >= t0) | (res["done_min"] < 0))
        piles.append(int(inpile.sum()))
        dm = res["done_min"][inpile]
        if len(dm) == 0:
            clears.append(float(at))
        elif (dm < 0).any() or dm.max() >= D * MIN_DAY + TRUCK:
            clears.append(np.nan)
        else:
            clears.append(float(dm.max() - D * MIN_DAY + 1))
    return np.array(piles), np.array(clears)


def summary(od, res):
    """90日の主な値：当日の割合2通り（合計どうしの比）など"""
    dl = daily(od, res)
    piles, clears = morning_pile(od, res)
    return dict(rate_pre=dl["n_same"].sum() / dl["n_pre"].sum(), rate_all=dl["n_same"].sum() / dl["n_all"].sum(),
                days_pre_lt70=int((dl["rate_pre"] < 0.7).sum()), days_left=int((dl["left"] > 0).sum()),
                left_total=int(dl["left"].sum()), pile9_mean=float(piles.mean()),
                clear_mean=float(np.nanmean(clears)), days_not_cleared=int(np.isnan(clears).sum()))


def field_check_raw():
    """共通の場の確かめの値（丸める前）。既定の置き方：3,000件、20人、締め14:00、トラック17:00、来た順"""
    fld = draw_field()
    od = make_orders(fld)
    n = day_counts(fld)
    d1 = od["day"] == WARM_DAYS
    res = simulate(od)
    s = summary(od, res)
    cnt = od["day"] >= WARM_DAYS
    return dict(
        day1_first3_tod_s=[int(v) for v in od["tod_s"][d1][:3]],
        day1_first3_items=[int(v) for v in od["items"][d1][:3]],
        day1_first3_proc_s=[int(v) for v in od["proc_s"][d1][:3]],
        n_day1to7=[int(v) for v in n[WARM_DAYS:WARM_DAYS + 7]],
        n_total90=int(cnt.sum()),
        items_mean=float(od["items"][cnt].mean()),
        proc_mean_min=float(od["proc_s"][cnt].mean() / 60),
        pre_share_pct=float(res["pre"][cnt].mean() * 100),
        rate_pre_pct=float(s["rate_pre"] * 100), rate_all_pct=float(s["rate_all"] * 100),
        days_pre_lt70=s["days_pre_lt70"], days_left=s["days_left"], left_total=s["left_total"],
        pile9_mean=s["pile9_mean"], clear_mean_min=s["clear_mean"], days_not_cleared=s["days_not_cleared"])


def field_check():
    """共通の場の確かめの値（小数は四捨五入で3桁）。FIELD_EXPECTED と照らす"""
    raw = field_check_raw()
    return {k: (round_half_up(v, 3) if isinstance(v, float) else v) for k, v in raw.items()}


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("一致" if got == FIELD_EXPECTED else "不一致")
    print("sec", round(time.time() - t0, 2))
