"""共通：フォント・保存先・企画132の共通の場（場の種2373）"""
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


# ---------------- 企画82 共通の場 ----------------
FIELD_SEED = 1773

# ---------------- 企画132 共通の場（場の種2373） ----------------
# 架空の跳ぶ競技（バーを越える高さを競う）。跳ぶ人24人（記号 J01〜J24）。単位は cm。
FIELD_SEED = 2373
N_JUMPERS = 24
MEETS = 1000                   # 大会1,000回
MAX_ATT = 100                  # 1人1大会で引く「毎回の振れ」の数（試す回数の上限。超えたら止める）
POWER_MEAN, POWER_SD = 200.0, 6.0   # 本当の力 b（調子0・疲れ0で、1回の試しで越えられる割合が5割の高さ）
FORM_SD = 2.0                  # その日の調子 d（大会ごと・人ごと）
TRY_SD = 3.0                   # 毎回の振れ（1回の試しごと）
FATIGUE = 0.3                  # 試すたびに越えにくくなる幅（その大会でそれまでに試した回数×0.3cm）
START = 180                    # 始まりの高さ
STEP = 3                       # 既定の刻み
TRIES_PER_HEIGHT = 3           # 1つの高さで試せる回数
OUT_CONSEC = 3                 # 続けてこの回数失敗で終わり
H_MAX = 300                    # 高さの並びの上限（届く人はいない）

FIELD_EXPECTED = {             # field_check() の値（KBRIEF_132.md の「共通の場の確かめの値」）
    "b_first3": [198.358, 198.502, 204.066], "b_mean": 199.015,
    "meet1_d_first3": [1.695, 2.009, 0.696], "meet1_e_J01_first3": [0.163, 5.14, 2.577],
    "meet1_rec_first5": [201.0, 198.0, 204.0, 198.0, 189.0], "meet1_att_first5": [13, 12, 12, 11, 10],
    "meet1_att_total": 259, "mean_rec": 197.505, "mean_rec_minus_b": -1.516, "no_rec_n": 10,
    "mean_att_per_jumper": 10.646, "mean_att_total_per_meet": 255.509, "mean_winner_rec": 209.535,
    "mean_pair_agree": 0.8724, "max_att_used": 20,
}


def q_inv(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    return np.quantile(np.asarray(x), q, method="inverted_cdf")


def round_half_up(x, nd):
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def make_field(seed=FIELD_SEED, meets=MEETS, n=N_JUMPERS, max_att=MAX_ATT):
    """場を作る。乱数を引く順番：
    ① 本当の力 b：標準正規を n 個 → b = 200 + 6z（J01〜J24 の順）
    ② 大会ごとに（1回目から順に）：その日の調子の標準正規 n 個（d = 2z）、
       続けて毎回の振れの標準正規 n×max_att 個（行が人、列が k 回目の試し。e = 3z）
    返り値：b (n,), d (meets, n), e (meets, n, max_att)  ※ d・e は cm にした値"""
    rng = np.random.default_rng(seed)
    b = POWER_MEAN + POWER_SD * rng.standard_normal(n)
    d = np.empty((meets, n)); e = np.empty((meets, n, max_att))
    for m in range(meets):
        d[m] = FORM_SD * rng.standard_normal(n)
        e[m] = TRY_SD * rng.standard_normal((n, max_att))
    return b, d, e


def heights(start=START, step=STEP, h_max=H_MAX):
    """高さの並び（cm）：start, start+step, …（h_max まで）"""
    return np.arange(start, h_max + 1e-9, step, dtype=float)


def heights_switch(start, step1, switch_at, step2, h_max=H_MAX):
    """途中で刻みを変える高さの並び：switch_at までは step1、そのあとは step2"""
    a = np.arange(start, switch_at + 1e-9, step1, dtype=float)
    b2 = np.arange(a[-1] + step2, h_max + 1e-9, step2, dtype=float)
    return np.concatenate([a, b2])


def simulate(b, d, e, hs=None, tries=TRIES_PER_HEIGHT, out_consec=OUT_CONSEC, out_total=None,
             fatigue=FATIGUE, first_idx=0):
    """大会を数える（人どうしは互いに影響しないので、大会×人をまとめて進める）。
    k 回目（0始まり、その大会でのその人の試した回数）の試しは、
      b + d − fatigue×k + e[..., k] ≥ その高さ  なら成功（越えた）。
    成功したら次の高さへ。失敗したら同じ高さでもう一度（1つの高さで tries 回まで）。
    終わり：続けて out_consec 回失敗／1つの高さで tries 回失敗／（out_total があれば）通しての失敗が out_total 回。
    first_idx：人ごとの最初に試す高さの番号（パス。手前の高さは試さない）。スカラーか (n,) か (meets,n)。
    返り値 dict（形は d と同じ）：
      rec   記録（越えた最も高い高さ、cm。1つも越えなければ nan）
      rec_i 記録の高さの番号（なければ −1）
      fail_at_rec  記録の高さでの失敗の数
      fail_to_rec  記録の高さまで（記録の高さを含む）の失敗の合計
      att   試した回数の合計（その人のその大会）
      fails 失敗の合計"""
    hs = heights() if hs is None else np.asarray(hs, dtype=float)
    shape = d.shape
    b = np.broadcast_to(b, shape)
    base = b + d
    E = e.reshape(-1, e.shape[-1]); base = base.reshape(-1)
    N = base.size
    hi = np.broadcast_to(np.asarray(first_idx), shape).reshape(-1).astype(np.int64).copy()
    tries_h = np.zeros(N, np.int64); consec = np.zeros(N, np.int64); att = np.zeros(N, np.int64)
    fails = np.zeros(N, np.int64); rec_i = np.full(N, -1, np.int64)
    f_at = np.zeros(N, np.int64); f_to = np.zeros(N, np.int64)
    alive = np.ones(N, bool)
    while alive.any():
        idx = np.nonzero(alive)[0]
        k = att[idx]
        if (k >= E.shape[1]).any():
            raise RuntimeError("毎回の振れが足りない（MAX_ATT を超えた）")
        if (hi[idx] >= len(hs)).any():
            raise RuntimeError("高さの並びが足りない")
        ok = base[idx] - fatigue * k + E[idx, k] >= hs[hi[idx]]
        att[idx] += 1
        s = idx[ok]; f = idx[~ok]
        rec_i[s] = hi[s]; f_at[s] = tries_h[s]; f_to[s] = fails[s]
        hi[s] += 1; tries_h[s] = 0; consec[s] = 0
        fails[f] += 1; tries_h[f] += 1; consec[f] += 1
        end = (consec[f] >= out_consec) | (tries_h[f] >= tries)
        if out_total is not None:
            end |= fails[f] >= out_total
        alive[f[end]] = False
    rec = np.where(rec_i >= 0, hs[np.maximum(rec_i, 0)], np.nan)
    out = dict(rec=rec, rec_i=rec_i, fail_at_rec=f_at, fail_to_rec=f_to, att=att, fails=fails)
    return {k: v.reshape(shape) for k, v in out.items()}


def ranks(res, tiebreak=True):
    """大会ごとの順位（1が上。同じなら同じ順位＝上から数えた最小の順位）。
    並べ方：① 記録の高い方 ② 記録の高さでの失敗の少ない方 ③ 記録の高さまでの失敗の合計の少ない方。
    tiebreak=False なら①だけ。記録なしの人は全員、最後の同じ順位。返り値 (meets, n) の整数"""
    rec = np.where(np.isnan(res["rec"]), -1e9, res["rec"])
    if tiebreak:
        key = rec * 1e6 - res["fail_at_rec"] * 1e3 - res["fail_to_rec"]
    else:
        key = rec
    # 自分より key の大きい人の数＋1
    return (key[:, None, :] > key[:, :, None]).sum(axis=2) + 1


def pair_agree(b, rk):
    """本当の力の順と順位の合い方：2人の組（24人なら276組）のうち、力の強い方が上の順位の組の割合。
    同じ順位の組は0.5と数える。返り値：大会ごとの割合 (meets,)"""
    n = len(b)
    i, j = np.triu_indices(n, 1)
    strong_i = b[i] > b[j]
    ri, rj = rk[:, i], rk[:, j]
    win = np.where(strong_i, ri < rj, rj < ri).astype(float)
    win[ri == rj] = 0.5
    return win.mean(axis=1)


def field_check(field=None):
    """共通の場の確かめの値（既定：始まり180cm・刻み3cm・1つの高さで3回・3回続けて失敗で終わり・パスなし）"""
    b, d, e = make_field() if field is None else field
    r = simulate(b, d, e)
    rk = ranks(r)
    win_rec = np.array([r["rec"][m][rk[m] == 1].max() for m in range(len(d))])
    got = {
        "b_first3": [round_half_up(v, 3) for v in b[:3]],
        "b_mean": round_half_up(b.mean(), 3),
        "meet1_d_first3": [round_half_up(v, 3) for v in d[0, :3]],
        "meet1_e_J01_first3": [round_half_up(v, 3) for v in e[0, 0, :3]],
        "meet1_rec_first5": [None if np.isnan(v) else float(v) for v in r["rec"][0, :5]],
        "meet1_att_first5": [int(v) for v in r["att"][0, :5]],
        "meet1_att_total": int(r["att"][0].sum()),
        "mean_rec": round_half_up(np.nanmean(r["rec"]), 3),
        "mean_rec_minus_b": round_half_up(np.nanmean(r["rec"] - b), 3),
        "no_rec_n": int(np.isnan(r["rec"]).sum()),
        "mean_att_per_jumper": round_half_up(r["att"].mean(), 3),
        "mean_att_total_per_meet": round_half_up(r["att"].sum(axis=1).mean(), 3),
        "mean_winner_rec": round_half_up(win_rec.mean(), 3),
        "mean_pair_agree": round_half_up(pair_agree(b, rk).mean(), 4),
        "max_att_used": int(r["att"].max()),
    }
    return got


if __name__ == "__main__":
    import json, time
    t0 = time.time()
    got = field_check()
    print(json.dumps(got, ensure_ascii=False))
    print("all_equal", got == FIELD_EXPECTED)
    print("sec", round(time.time() - t0, 2))
