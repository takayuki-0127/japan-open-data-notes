"""共通：フォント・保存先・企画171の共通の場（場の種2841）"""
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


# ---------------- 企画171 共通の場（場の種2841） ----------------
# 架空の長い距離の催し。参加5,000人（記号）、40km、制限時間6時間、関門5か所、催し200回。
FIELD_SEED = 2841
N_ENTRY, N_EVENT, DIST = 5000, 200, 40.0
PACE_MEAN, PACE_SIG = 7.0, 0.18   # 1kmあたりの時間（分）の平均と、右に長い山の幅
WALK_SD = 0.01                    # 1kmごとに、前の1kmから1%ほど上下する（少しずつ動く）
SLOW_SHARE = 0.2                  # 20〜40km のどこかで遅くなり始める人の割合
SLOW_FROM = 20.0                  # ここから先で、1kmごとに同じ割合で遅くなり始める
SLOW_LO, SLOW_HI = 1.2, 1.6       # 遅くなった先の1kmあたりの時間の倍率
LIMIT_MIN = 360.0                 # ゴールの制限時間（分）
LINE_GAP = 0.12                   # 場面5だけ：スタートの線を1人が越える間（秒）。5,000人で600秒


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def even_gates(n=5, dist=DIST):
    """関門 n か所を、スタートからゴールまでを n+1 等分する所に置く（km）"""
    return dist * np.arange(1, n + 1) / (n + 1)


def flat_close(pos, dist=DIST, limit_min=LIMIT_MIN):
    """一定の速さの締め時刻（秒）＝制限時間×位置÷距離。四捨五入で秒の整数"""
    return np.floor(limit_min * 60 * np.asarray(pos, dtype=float) / dist + 0.5).astype(np.int64)


def draw(r, seed=FIELD_SEED, n=N_ENTRY, km=40):
    """催し r（0始まり）の乱数。配列ごとに別の流れ default_rng([seed, r, k])：
    k＝0 z 速さ standard_normal(n)／k＝1 w 1kmごとの上下 standard_normal((km, n))（km を増やしても前の分は同じ）／
    k＝2 e 遅くなり始める所のもと standard_exponential(n)／k＝3 v 遅くなる倍率のもと random(n)／
    k＝4 u 列の並びのもと random(n)（場面5だけが使う）"""
    g = lambda k: np.random.default_rng([seed, r, k])
    return {"z": g(0).standard_normal(n), "w": g(1).standard_normal((km, n)), "e": g(2).standard_exponential(n),
            "v": g(3).random(n), "u": g(4).random(n)}


def pass_times(d, pos, pace_mean=PACE_MEAN, pace_sig=PACE_SIG, walk_sd=WALK_SD, slow_share=SLOW_SHARE,
               slow_from=SLOW_FROM, slow_span=20.0, slow_lo=SLOW_LO, slow_hi=SLOW_HI, detail=False):
    """位置 pos（km）を通る時刻（秒の整数、四捨五入）、形は（位置, 人）。関門がなく全員が最後まで行ったとしたときの時刻。
    k 番目の1km にかかる時間＝pace_mean×exp(pace_sig z−pace_sig²÷2)×exp(walk_sd×(w_1＋…＋w_k)) 分。
    遅くなり始める所 D＝slow_from＋e÷λ km、λ＝−log(1−slow_share)÷slow_span（slow_from から slow_span km の間に
    slow_share の人が遅くなり始める）。D より先は1km あたりの時間が m 倍（m＝slow_lo〜slow_hi の一様）"""
    km = d["w"].shape[0]
    p = pace_mean * 60 * np.exp(pace_sig * d["z"] - pace_sig ** 2 / 2)
    seg = p * np.exp(walk_sd * np.cumsum(d["w"], axis=0))
    cum = np.vstack([np.zeros(len(p)), np.cumsum(seg, axis=0)])

    def at(x):
        x = np.broadcast_to(np.asarray(x, dtype=float), p.shape)
        i = np.minimum(x.astype(np.int64), km - 1); j = np.arange(len(p))
        return cum[i, j] + (x - i) * seg[i, j]

    lam = -np.log(1 - slow_share) / slow_span if slow_share > 0 else 0.0
    D = slow_from + d["e"] / lam if lam > 0 else np.full(len(p), np.inf)
    m = slow_lo + (slow_hi - slow_lo) * d["v"]
    tD = at(np.minimum(D, km))
    out = np.empty((len(pos), len(p)), dtype=np.int64)
    for a, x in enumerate(pos):
        t = at(x)
        out[a] = np.floor(t + (m - 1) * np.maximum(0, t - tD) + 0.5)
    return (out, D, m, p) if detail else out


def judge(T, close):
    """T は（関門…, ゴール）を通る時刻、close は（関門…, ゴール）の締め時刻（秒）。締め時刻ちょうどは通れる。
    返り値：人ごとの、最初に締めを過ぎた所の番号。0〜関門の数−1 は途中で止められた関門、
    関門の数 はゴールの制限時間に遅れた人、関門の数＋1 は制限時間内にゴールした人"""
    late = T > np.asarray(close)[:, None]
    return np.where(late.any(axis=0), late.argmax(axis=0), len(close))


def base_setting():
    """既定の関門（5か所、等間隔）とゴールの位置・締め時刻"""
    pos = np.append(even_gates(5), DIST)
    return pos, flat_close(pos)


def field_check(raw=False):
    """共通の場の確かめの値"""
    R = (lambda x, n=4: float(x)) if raw else (lambda x, n=4: round_half_up(x, n))
    pos, close = base_setting()
    cnt = []; goal = []; slow = []; mp = []; first = {}
    for r in range(N_EVENT):
        T, D, m, p = pass_times(draw(r), pos, detail=True)
        s = judge(T, close)
        cnt.append(np.bincount(s, minlength=7)); goal.append(T[-1].mean() / 60); slow.append((D < DIST).mean() * 100); mp.append(p.mean() / 60)
        if r == 0:
            first = {"e1_pace_first3_min": [R(x / 60, 4) for x in p[:3]], "e1_gate1_first3_s": [int(x) for x in T[0, :3]],
                     "e1_goal_first3_s": [int(x) for x in T[-1, :3]], "e1_counts": [int(x) for x in cnt[0]]}
    c = np.mean(cnt, axis=0)
    return {**first, "gate_km": [R(x, 4) for x in pos], "close_s": [int(x) for x in close],
            "mean_pace_min": R(np.mean(mp)), "slow_share_pct": R(np.mean(slow)), "mean_goal_all_min": R(np.mean(goal)),
            "mean_counts": [R(x) for x in c], "stopped_mid": R(c[:5].sum()), "late_goal": R(c[5]), "finish_pct": R(c[6] / N_ENTRY * 100)}


FIELD_EXPECTED = {              # field_check() の値（企画の詳しい決まり の「共通の場の確かめの値」）
    "e1_pace_first3_min": [7.7372, 5.539, 9.4789], "e1_gate1_first3_s": [3073, 2290, 3763],
    "e1_goal_first3_s": [18622, 15066, 22479], "e1_counts": [366, 18, 7, 42, 42, 61, 4464],
    "gate_km": [6.6667, 13.3333, 20.0, 26.6667, 33.3333, 40.0], "close_s": [3600, 7200, 10800, 14400, 18000, 21600],
    "mean_pace_min": 7.0001, "slow_share_pct": 19.9955, "mean_goal_all_min": 286.1114,
    "mean_counts": [347.06, 17.215, 13.44, 27.105, 50.175, 62.525, 4482.48],
    "stopped_mid": 454.995, "late_goal": 62.525, "finish_pct": 89.6496,
}


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("raw", json.dumps(field_check(raw=True), ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
