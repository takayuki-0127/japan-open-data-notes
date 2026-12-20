"""共通：フォント・保存先・企画130の共通の場（場の種2349）"""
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


# ---------------- 企画130 共通の場 ----------------
FIELD_SEED = 2349
EVENTS = 200                   # 催し200回
N = 3000                       # 走る人3,000人（記号 0〜2999）
KM = 10                        # コース10km、1kmごとの10区間（区間 k は k〜k+1 km）
PACE_MEAN = 6.0                # 本当の速さ：1kmあたりの分。平均6.0分
PACE_LSD = 0.18                # 本当の速さ＝6.0×exp(0.18z−0.18²/2)
KM_LSD = 0.05                  # 1kmごとの振れ：その km の速さ＝本当の速さ×exp(0.05w)
DECL_LSD = 0.08                # 申し込みの速さ＝本当の速さ×exp(0.08e)
LINE_RATE = 4.0                # スタートの線を越える人：1秒に4人（0.25秒に1人）
NARROW_KM = 4                  # 狭い区間：4〜5km（区間4）。中では追い越せない
NARROW_GAP = 0.5               # 狭い区間の出口を続けて出る間は0.5秒以上（1秒に2人まで）
GRID_S = 10                    # 位置は10秒ごと（合図から0,10,20,…秒）
BASE = dict(groups=3, interval_min=5.0, fast_first=True, split="count")   # 基本の置き方

FIELD_EXPECTED = {   # field_check_rounded() の値（KBRIEF_130.md の「共通の場の確かめの値」と同じ）
    "ev1_pace_first3": [4.732386, 6.082127, 5.962143], "ev1_decl_first3": [4.646705, 5.899781, 5.870846], "ev1_u_first3": [0.785045, 0.725284, 0.451884],
    "ev1_pace_mean": 6.006, "ev1_one_overtakes": 1737833, "ev1_one_peak": 1512,
    "ev1_one_delay_min": 10210.018, "ev1_one_last_finish_min": 107.858, "ev1_base_overtakes": 831593,
    "ev1_base_peak": 919, "ev1_base_delay_min": 3916.546, "ev1_base_last_finish_min": 111.095,
    "mean_one_ot": 1722339.295, "mean_one_peak": 1493.105, "mean_one_delay": 10099.872,
    "mean_one_last": 119.474, "mean_one_line": 12.496, "mean_base_ot": 839605.315,
    "mean_base_peak": 869.015, "mean_base_delay": 3497.601, "mean_base_last": 124.345,
    "mean_base_line": 14.162,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def iter_field(seed=FIELD_SEED, events=EVENTS):
    """場：催し1回ずつ (z, e, u, w) を返す。この順で引く。
    z：N 個の標準正規（本当の速さ）、e：N 個の標準正規（申し込みの誤差）、
    u：N 個の0〜1の一様（並ぶ順のくじ）、w：N×10 の標準正規（1kmごとの振れ、行が人・列が区間）"""
    rng = np.random.default_rng(seed)
    for _ in range(events):
        z = rng.standard_normal(N)
        e = rng.standard_normal(N)
        u = rng.random(N)
        w = rng.standard_normal((N, KM))
        yield z, e, u, w


def paces(z, e, w, pace_mean=PACE_MEAN, pace_lsd=PACE_LSD, km_lsd=KM_LSD, decl_lsd=DECL_LSD):
    """本当の速さ p（分/km）、申し込みの速さ d、区間ごとの速さ pk（N×10、分/km）"""
    p = pace_mean * np.exp(pace_lsd * z - pace_lsd ** 2 / 2)
    d = p * np.exp(decl_lsd * e)
    pk = p[:, None] * np.exp(km_lsd * w)
    return p, d, pk


def make_groups(d, groups=3, split="count"):
    """組の番号（0＝申し込みの速さがいちばん速い組）。
    split="count"：申し込みの速さの順に並べ、人数を均等に分ける（3,000÷組の数）。
    split="width"：申し込みの速さのいちばん速い値〜いちばん遅い値を等しい幅に分ける（境ちょうどは遅い側の組）"""
    n = len(d)
    if split == "count":
        g = np.empty(n, dtype=np.int64)
        g[np.argsort(d, kind="stable")] = np.arange(n) * groups // n
        return g
    lo, hi = d.min(), d.max()
    edges = lo + (hi - lo) * np.arange(1, groups) / groups
    return np.searchsorted(edges, d, side="right").astype(np.int64)


def line_cross(g, u, groups, interval_min=5.0, fast_first=True, line_rate=LINE_RATE):
    """スタートの線を越える時刻（秒、合図＝0）。
    出る順：fast_first なら組0から、そうでなければ組 groups−1 から。j 番目に出る組の合図は j×間隔。
    並ぶ順：出る順の組ごとに、組の中は u の小さい順。線は1本の列で、1秒に line_rate 人まで：
    t[i]＝max(その人の組の合図, 前に並んだ人の t＋1/line_rate)（最初の人は自分の組の合図）"""
    rank = g if fast_first else (groups - 1 - g)
    order = np.lexsort((u, rank))                      # 並ぶ順
    sig = rank[order] * interval_min * 60.0
    h = 1.0 / line_rate
    idx = np.arange(len(g)) * h
    t_ord = idx + np.maximum.accumulate(sig - idx)
    t = np.empty(len(g)); t[order] = t_ord
    return t


def run_course(t0, pk, narrow_km=NARROW_KM, narrow_gap=NARROW_GAP, no_pass=True):
    """km ごとの通過時刻 T（N×11、秒）と、狭い区間の入り a・出 b・追い越せない遅れ delay（秒）を返す。
    区間 k（narrow_km 以外）は自分の速さで走る：T[:,k+1]＝T[:,k]＋pk[:,k]×60。
    狭い区間：入った順（T[:,narrow_km] の小さい順）に1列で、自分の速さで出る時刻 f と、
    前に入った人の出口の時刻＋narrow_gap 秒の遅い方で出る（b＝i×gap＋cummax(f−i×gap)）。
    no_pass=False（確かめ用）なら狭い区間でも自分の速さで走り追い越せる（入り・出は記録し、遅れは0）。"""
    n = len(t0)
    T = np.empty((n, KM + 1)); T[:, 0] = t0
    a = b = delay = None
    for k in range(KM):
        free = T[:, k] + pk[:, k] * 60.0
        if narrow_km is not None and k == narrow_km and no_pass:
            o = np.argsort(T[:, k], kind="stable")
            idx = np.arange(n) * narrow_gap
            b_ord = idx + np.maximum.accumulate(free[o] - idx)
            b = np.empty(n); b[o] = b_ord
            a = T[:, k].copy(); delay = b - free
            T[:, k + 1] = b
        else:
            T[:, k + 1] = free
            if narrow_km is not None and k == narrow_km:      # 追い越せると置いた確かめ：入り・出だけ記録
                a = T[:, k].copy(); b = free.copy(); delay = np.zeros(n)
    return T, a, b, delay


def inversions(x_before, x_after):
    """前の地点で x_before の小さい順（先にいる順）に並べたとき、後の地点 x_after で順が入れかわった組の数
    （追い越しの数。1区間の中は速さが一定なので、1組が入れかわるのは多くて1回）"""
    seq = np.asarray(x_after)[np.argsort(x_before, kind="stable")]
    r = np.empty(len(seq), dtype=np.int64); r[np.argsort(seq, kind="stable")] = np.arange(len(seq))
    n = len(r); m = 1
    while m < n:
        m *= 2
    arr = np.concatenate([r, np.arange(n, m)])          # 後ろに大きい値を足しても数は変わらない
    total, s = 0, 1
    while s < m:
        A = arr.reshape(-1, 2, s)
        L, R = A[:, 0, :], A[:, 1, :]
        off = (np.arange(A.shape[0]) * (2 * m))[:, None]
        pos = np.searchsorted((L + off).ravel(), (R + off).ravel(), side="right")
        pos = pos.reshape(R.shape) - (np.arange(A.shape[0]) * s)[:, None]
        total += int((s - pos).sum())
        arr = np.sort(A.reshape(-1, 2 * s), axis=1).ravel()
        s *= 2
    return total


def overtakes(T, skip_km=NARROW_KM):
    """区間ごとの追い越しの数（長さ10の配列。狭い区間は作りで0）"""
    out = np.zeros(KM, dtype=np.int64)
    for k in range(KM):
        if skip_km is not None and k == skip_km:
            continue
        out[k] = inversions(T[:, k], T[:, k + 1])
    return out


def narrow_count(a, b, grid_s=GRID_S):
    """10秒ごとの、狭い区間にいる人数（a≦t＜b の人数）。返り値：時刻の配列と人数の配列"""
    t = np.arange(0, np.ceil(b.max() / grid_s) * grid_s + grid_s, grid_s)
    c = np.searchsorted(np.sort(a), t, side="right") - np.searchsorted(np.sort(b), t, side="right")
    return t, c


def simulate(z, e, u, w, groups=3, interval_min=5.0, fast_first=True, split="count", decl_lsd=DECL_LSD,
             narrow_km=NARROW_KM, narrow_gap=NARROW_GAP, line_rate=LINE_RATE, use_true_pace=False, no_pass=True):
    """催し1回分。返り値：dict（p・d・g・t0・T・a・b・delay・ot（区間ごとの追い越し）・peak（狭い区間の山）・
    peak_t（山の時刻、最初に山になった10秒の時刻）・last_finish（最後の人のゴール、秒））"""
    p, d, pk = paces(z, e, w, decl_lsd=decl_lsd)
    g = make_groups(p if use_true_pace else d, groups, split)
    t0 = line_cross(g, u, groups, interval_min, fast_first, line_rate)
    T, a, b, delay = run_course(t0, pk, narrow_km, narrow_gap, no_pass)
    ot = overtakes(T, narrow_km if no_pass else None)
    out = dict(p=p, d=d, g=g, t0=t0, T=T, a=a, b=b, delay=delay, ot=ot, last_finish=float(T[:, -1].max()))
    if a is not None:
        tt, c = narrow_count(a, b)
        out.update(peak=int(c.max()), peak_t=float(tt[int(np.argmax(c))]))
    return out


def field_check():
    """共通の場の確かめの値（丸める前の値）を出す。一斉（1組）と基本の置き方（3組・5分・速い組から）"""
    got = {}
    acc = {"one": {"ot": [], "peak": [], "delay": [], "last": [], "line": []},
           "base": {"ot": [], "peak": [], "delay": [], "last": [], "line": []}}
    for r, (z, e, u, w) in enumerate(iter_field()):
        for key, kw in (("one", dict(groups=1, interval_min=0.0)), ("base", dict(BASE))):
            s = simulate(z, e, u, w, **kw)
            acc[key]["ot"].append(int(s["ot"].sum())); acc[key]["peak"].append(s["peak"])
            acc[key]["delay"].append(float(s["delay"].sum() / 60)); acc[key]["last"].append(s["last_finish"] / 60)
            acc[key]["line"].append(float(s["t0"].max() / 60))
            if r == 0:
                if key == "one":
                    got.update(ev1_pace_first3=[float(v) for v in s["p"][:3]], ev1_decl_first3=[float(v) for v in s["d"][:3]],
                               ev1_u_first3=[float(v) for v in u[:3]], ev1_pace_mean=float(s["p"].mean()))
                got[f"ev1_{key}_overtakes"] = int(s["ot"].sum())
                got[f"ev1_{key}_peak"] = s["peak"]
                got[f"ev1_{key}_delay_min"] = float(s["delay"].sum() / 60)
                got[f"ev1_{key}_last_finish_min"] = s["last_finish"] / 60
    for key in acc:
        for m, v in acc[key].items():
            got[f"mean_{key}_{m}"] = float(np.mean(v))
    return got


def field_check_rounded(got=None):
    """field_check() の値を四捨五入（round half up）でそろえる：速さ・くじは小数6桁、ほかの小数は3桁、整数はそのまま"""
    got = field_check() if got is None else got
    out = {}
    for k, v in got.items():
        nd = 6 if k.endswith("first3") else 3
        if isinstance(v, list):
            out[k] = [round_half_up(x, nd) for x in v]
        elif isinstance(v, float):
            out[k] = round_half_up(v, nd)
        else:
            out[k] = v
    return out
