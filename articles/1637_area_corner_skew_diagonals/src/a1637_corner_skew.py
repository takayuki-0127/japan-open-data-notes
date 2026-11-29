"""A1637 四隅が直角でない床を縦×横で出すと、面積はどれだけずれ、2本の対角線の長さの差で、何度のずれまで見抜けるのか。
企画70の共通の場（区画群A：架空の展示会の区画40個、3m×3m〜6m×4m の長方形。巻き尺は1mm単位・誤差の標準偏差2mm）。
この場面だけ、区画の四隅を直角からずらす。seed 1637"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1637
TAPE_SD = 0.002
LINE = 0.010                 # 例の線：2本の対角線（または向かい合う辺）の差が 1cm 以上なら「直角でない」とする（作成者が置いた線）
SIZES = [(3.0, 3.0), (4.5, 3.5), (6.0, 4.0)]
DELTAS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0]
N_REP = 2000
W_SIZES = np.arange(3.0, 6.01, 0.5)
D_SIZES = np.arange(3.0, 4.01, 0.5)
N_BLOCK = 40
N_DAY = 500
SRC = "出典：架空の展示会の区画群A（作成者が置いた本当の形・巻き尺の誤差からの乱数、seed 1637）"


def tape(rng, L, sd=TAPE_SD):
    return np.round((L + rng.normal(0, sd, np.shape(L))) * 1000) / 1000


def dist(p, q):
    return np.sqrt(((p - q) ** 2).sum(-1))


def shoelace(P):
    x, y = P[..., 0], P[..., 1]
    return 0.5 * np.abs((x * np.roll(y, -1, -1)).sum(-1) - (y * np.roll(x, -1, -1)).sum(-1))


def tri_area(a, b, c):
    s = (a + b + c) / 2
    return np.sqrt(np.clip(s * (s - a) * (s - b) * (s - c), 0, None))


def measure_all(rng, P):
    """P: (..., 4, 2) 角は 0 左下・1 右下・2 右上・3 左上。4辺と2本の対角線を巻き尺で1回ずつ測る"""
    s = [tape(rng, dist(P[..., i, :], P[..., (i + 1) % 4, :])) for i in range(4)]   # 下・右・上・左
    d02 = tape(rng, dist(P[..., 0, :], P[..., 2, :]))
    d13 = tape(rng, dist(P[..., 1, :], P[..., 3, :]))
    return s, d02, d13


def estimates(s, d02, d13):
    bottom, right, top, left = s
    return dict(
        wxd=bottom * left,                                              # 縦×横（隣り合う2辺）
        avg_opp=(bottom + top) / 2 * (left + right) / 2,                # 向かい合う辺の平均どうし
        two_tri=tri_area(bottom, right, d02) + tri_area(top, left, d02),  # 対角線で2つの三角形に分け、3辺から面積
    )


rng = np.random.default_rng(SEED)

# 1) 平行四辺形（四隅がそろって δ 度ずれる）：面積のずれは式どおり、対角線の差で見抜ける割合は乱数
rows = []
for (w, d) in SIZES:
    for dl in DELTAS:
        t = np.radians(dl)
        P = np.array([[0, 0], [w, 0], [w + d * np.sin(t), d * np.cos(t)], [d * np.sin(t), d * np.cos(t)]])
        true = w * d * np.cos(t)
        d02, d13 = dist(P[0], P[2]), dist(P[1], P[3])
        PP = np.broadcast_to(P, (N_REP, 4, 2))
        s, m02, m13 = measure_all(rng, PP)
        e = estimates(s, m02, m13)
        flag = np.abs(m02 - m13) >= LINE - 1e-9
        rows.append(dict(w=w, d=d, delta_deg=dl, true_m2=round(true, 6), wxd_formula_over_pct=round((1 / np.cos(t) - 1) * 100, 6),
                         wxd_over_m2_formula=round(w * d - true, 6),
                         diag_diff_cm_formula=round((d02 - d13) * 100, 4),
                         detect_pct=round(flag.mean() * 100, 2),
                         wxd_meas_err_pct=round(((e["wxd"] - true) / true).mean() * 100, 4)))
para = pd.DataFrame(rows)
para.to_csv(RES / "parallelogram.csv", index=False)


def delta_for_line(w, d, line=LINE):
    """対角線の差がちょうど line になる角度（式）"""
    from math import asin, degrees, sqrt
    # d02^2 - d13^2 = 4 w d sin(t)、d02 - d13 = 4wd sin t /(d02+d13)。小さな t で d02+d13≈2√(w²+d²)
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        t = np.radians(mid)
        P = np.array([[0, 0], [w, 0], [w + d * np.sin(t), d * np.cos(t)], [d * np.sin(t), d * np.cos(t)]])
        if dist(P[0], P[2]) - dist(P[1], P[3]) < line:
            lo = mid
        else:
            hi = mid
    return lo


th = []
for (w, d) in SIZES:
    sub = para[(para.w == w) & (para.d == d)]
    ok = sub[sub.detect_pct >= 95]
    dl_line = delta_for_line(w, d)
    th.append(dict(w=w, d=d, delta_at_line_deg=round(dl_line, 4),
                   over_pct_at_line=round((1 / np.cos(np.radians(dl_line)) - 1) * 100, 6),
                   first_delta_95pct=float(ok.delta_deg.min()), false_alarm_pct=float(sub[sub.delta_deg == 0].detect_pct.iloc[0])))
th = pd.DataFrame(th)
th.to_csv(RES / "parallelogram_threshold.csv", index=False)

# 2) 等脚台形（向かい合う1組の辺の長さが違う）：対角線は同じ長さのまま、角は直角でない
trap = []
for (w, d) in SIZES:
    for e_cm in [0, 2, 5, 10, 20]:
        e = e_cm / 100
        P = np.array([[0, 0], [w, 0], [w - e / 2, d], [e / 2, d]])
        true = shoelace(P)
        ang = np.degrees(np.arctan((e / 2) / d))
        PP = np.broadcast_to(P, (N_REP, 4, 2))
        s, m02, m13 = measure_all(rng, PP)
        est = estimates(s, m02, m13)
        flag_diag = np.abs(m02 - m13) >= LINE - 1e-9
        flag_side = flag_diag | (np.abs(s[0] - s[2]) >= LINE - 1e-9) | (np.abs(s[1] - s[3]) >= LINE - 1e-9)
        trap.append(dict(w=w, d=d, top_short_cm=e_cm, corner_off_deg=round(ang, 4), true_m2=round(true, 6),
                         wxd_over_pct_formula=round((w * np.sqrt(d ** 2 + (e / 2) ** 2) - true) / true * 100, 4),
                         wxd_meas_err_pct=round(((est["wxd"] - true) / true).mean() * 100, 4),
                         avg_opp_err_pct=round(((est["avg_opp"] - true) / true).mean() * 100, 4),
                         two_tri_err_pct=round(((est["two_tri"] - true) / true).mean() * 100, 4),
                         detect_diag_pct=round(flag_diag.mean() * 100, 2), detect_diag_or_side_pct=round(flag_side.mean() * 100, 2),
                         para_over_pct_same_angle=round((1 / np.cos(np.radians(ang)) - 1) * 100, 6)))
trap = pd.DataFrame(trap)
trap["trap_vs_para_ratio"] = (trap["wxd_over_pct_formula"] / trap["para_over_pct_same_angle"].replace(0, np.nan)).round(1)
trap.to_csv(RES / "trapezoid.csv", index=False)


# 3) 40区画：四隅を1つずつ、縦横に標準偏差 s cm で直角の位置からずらす
def blocks_day(rng, n, corner_sd):
    w = rng.choice(W_SIZES, n); d = rng.choice(D_SIZES, n)
    P = np.zeros((n, 4, 2))
    P[:, 1, 0] = w; P[:, 2, 0] = w; P[:, 2, 1] = d; P[:, 3, 1] = d
    P = P + rng.normal(0, corner_sd, P.shape)
    return P


quad = []
raw_keep = None
for csd in [0.01, 0.02, 0.05]:
    P = blocks_day(rng, N_BLOCK * N_DAY, csd)
    true = shoelace(P)
    s, m02, m13 = measure_all(rng, P)
    est = estimates(s, m02, m13)
    flag_diag = np.abs(m02 - m13) >= LINE - 1e-9
    flag_side = flag_diag | (np.abs(s[0] - s[2]) >= LINE - 1e-9) | (np.abs(s[1] - s[3]) >= LINE - 1e-9)
    # 4つの角の直角からのずれ（度）のいちばん大きいもの
    angs = []
    for i in range(4):
        a = P[:, (i - 1) % 4] - P[:, i]; b = P[:, (i + 1) % 4] - P[:, i]
        c = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
        angs.append(np.abs(np.degrees(np.arccos(np.clip(c, -1, 1))) - 90))
    max_off = np.max(angs, 0)
    for k, v in est.items():
        err = (v - true) / true * 100
        quad.append(dict(corner_sd_cm=csd * 100, method=k, mean_err_pct=round(err.mean(), 4),
                         mean_abs_err_pct=round(np.abs(err).mean(), 4), p95_abs_err_pct=round(np.quantile(np.abs(err), 0.95), 4),
                         max_abs_err_pct=round(np.abs(err).max(), 4),
                         flag_diag_pct=round(flag_diag.mean() * 100, 2), flag_diag_or_side_pct=round(flag_side.mean() * 100, 2),
                         passed_diag_p95_abs_err_pct=round(np.quantile(np.abs(err[~flag_diag]), 0.95), 4) if (~flag_diag).any() else None,
                         passed_both_p95_abs_err_pct=round(np.quantile(np.abs(err[~flag_side]), 0.95), 4) if (~flag_side).any() else None,
                         passed_diag_but_side_pct=round((~flag_diag & flag_side).mean() * 100, 2),
                         max_corner_off_deg_median=round(float(np.median(max_off)), 4)))
    if csd == 0.02:
        n0 = N_BLOCK
        raw_keep = pd.DataFrame(dict(block=np.arange(1, n0 + 1),
                                     **{f"x{i}_m": P[:n0, i, 0].round(4) for i in range(4)}, **{f"y{i}_m": P[:n0, i, 1].round(4) for i in range(4)},
                                     true_m2=true[:n0].round(4), side_bottom_m=s[0][:n0], side_right_m=s[1][:n0], side_top_m=s[2][:n0], side_left_m=s[3][:n0],
                                     diag02_m=m02[:n0], diag13_m=m13[:n0], wxd_m2=est["wxd"][:n0].round(4), two_tri_m2=est["two_tri"][:n0].round(4),
                                     max_corner_off_deg=max_off[:n0].round(4), flag_diag=flag_diag[:n0], flag_diag_or_side=flag_side[:n0]))
        sc = dict(P=P, true=true, est=est, max_off=max_off, flag_diag=flag_diag, flag_side=flag_side)
quad = pd.DataFrame(quad)
quad.to_csv(RES / "random_blocks.csv", index=False)
raw_keep.to_csv(DATA / "blocks_corner2cm_day1.csv", index=False)

pi = para.set_index(["w", "d", "delta_deg"])
ti = trap.set_index(["w", "d", "top_short_cm"])
main = dict(
    para_over_pct={f"{dl:g}deg": float(pi.loc[(6.0, 4.0, dl), "wxd_formula_over_pct"]) for dl in [0.5, 1.0, 2.0, 3.0, 5.0]},
    para_diag_diff_cm_6x4={f"{dl:g}deg": float(pi.loc[(6.0, 4.0, dl), "diag_diff_cm_formula"]) for dl in [0.1, 0.5, 1.0, 5.0]},
    para_diag_diff_cm_3x3={f"{dl:g}deg": float(pi.loc[(3.0, 3.0, dl), "diag_diff_cm_formula"]) for dl in [0.1, 0.5, 1.0, 5.0]},
    threshold=th.to_dict(orient="records"),
    trapezoid_6x4_10cm=ti.loc[(6.0, 4.0, 10)].to_dict(),
    trapezoid_3x3_10cm=ti.loc[(3.0, 3.0, 10)].to_dict(),
    random_2cm=quad[quad.corner_sd_cm == 2.0].set_index("method").to_dict(orient="index"),
    line_cm=LINE * 100, n_rep=N_REP, n_blocks_random=N_BLOCK * N_DAY, seed=SEED,
)
json.dump(main, open(RES / "a1637_main.json", "w"), ensure_ascii=False, indent=1, default=float)

# 図1：平行四辺形。左：対角線の差（式）、右：見抜けた割合
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
cols = [LIGHT, BLUE, INK]
for (w, d), c in zip(SIZES, cols):
    sub = para[(para.w == w) & (para.d == d) & (para.delta_deg <= 1.0)]
    axes[0].plot(sub.delta_deg, sub.diag_diff_cm_formula, "o-", color=c, label=f"{w:g}m×{d:g}m")
    axes[1].plot(sub.delta_deg, sub.detect_pct, "o-", color=c, label=f"{w:g}m×{d:g}m")
axes[0].axhline(LINE * 100, color=ORANGE, ls="--", lw=1); axes[0].text(0.62, LINE * 100 + 0.2, "例の線 1cm", color=ORANGE, fontsize=9)
axes[0].set_xlabel("直角からのずれ（度）"); axes[0].set_ylabel("2本の対角線の差（cm、式どおり）")
axes[0].set_ylim(0, None); axes[0].set_title("対角線の差は、ずれの角度にほぼ比例する", fontsize=11)
axes[1].axhline(95, color=GRAY, ls=":", lw=1)
axes[1].set_xlabel("直角からのずれ（度）"); axes[1].set_ylabel("差が1cm以上と出た割合（%）")
axes[1].set_ylim(0, 105); axes[1].set_title(f"巻き尺で測って見抜けた割合（{N_REP:,}回）", fontsize=11)
axes[1].legend(fontsize=9, frameon=False, loc="lower right")
fig.suptitle("平行四辺形にずれた区画：例の線1cmなら、0.15〜0.2度のずれで95%以上を見抜ける", fontsize=13)
save(fig, "a1637_diagonal_detect.png", SRC)

# 図2：同じ角のずれで、面積のずれが形でこれだけ違う（6m×4m）
fig, ax = plt.subplots(figsize=(8.4, 4.6))
t6 = trap[(trap.w == 6.0) & (trap.d == 4.0) & (trap.top_short_cm > 0)]
x = np.arange(len(t6))
ax.bar(x - 0.2, t6.para_over_pct_same_angle, width=0.4, color=BLUE, label="平行四辺形（対角線の差で見抜ける）")
ax.bar(x + 0.2, t6.wxd_over_pct_formula, width=0.4, color=ORANGE, label="等脚台形（対角線は同じ長さ）")
for xi, (a, b) in enumerate(zip(t6.para_over_pct_same_angle, t6.wxd_over_pct_formula)):
    ax.text(xi - 0.2, a, f"{a:.4f}", ha="center", va="bottom", fontsize=8)
    ax.text(xi + 0.2, b, f"{b:.4f}", ha="center", va="bottom", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels([f"{a:.4f}度\n（上の辺が{e}cm短い）" for a, e in zip(t6.corner_off_deg, t6.top_short_cm)], fontsize=9)
ax.set_ylabel("縦×横の面積が大きく出る割合（%、式どおり）")
ax.set_ylim(0, None)
ax.set_title("6m×4m：同じ角のずれでも、面積のずれは形で大きく違う")
ax.legend(fontsize=9, frameon=False, loc="upper left")
save(fig, "a1637_same_angle.png", SRC)

# 図3：40区画×500日（角のずれ2cm）。縦×横の誤差と、角のずれの大きさ
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
err = (sc["est"]["wxd"] - sc["true"]) / sc["true"] * 100
err2 = (sc["est"]["two_tri"] - sc["true"]) / sc["true"] * 100
idx = np.arange(4000)
axes[0].scatter(sc["max_off"][idx], err[idx], s=5, color=np.where(sc["flag_diag"][idx], ORANGE, BLUE), alpha=0.6)
axes[0].axhline(0, color=INK, lw=0.6)
axes[0].set_xlabel("4つの角のうち、直角からいちばんずれた角（度）"); axes[0].set_ylabel("縦×横の誤差（%）")
axes[0].set_title("青：対角線の差が1cm未満（直角と見なされる）、橙：1cm以上", fontsize=10)
q = quad[quad.corner_sd_cm == 2.0].set_index("method")
lab = {"wxd": "縦×横", "avg_opp": "向かい合う辺の\n平均どうし", "two_tri": "対角線で2つの\n三角形に分ける"}
v = [q.loc[k, "p95_abs_err_pct"] for k in lab]
axes[1].bar(range(3), v, color=[ORANGE, BLUE, GREEN])
for i, vi in enumerate(v):
    axes[1].text(i, vi, f"{vi:.4f}", ha="center", va="bottom", fontsize=9)
axes[1].set_xticks(range(3)); axes[1].set_xticklabels(list(lab.values()), fontsize=9)
axes[1].set_ylabel("誤差の大きさの95%点（%）"); axes[1].set_ylim(0, None)
axes[1].set_title("面積の出し方ごとの誤差", fontsize=11)
fig.suptitle(f"四隅を標準偏差2cmでずらした区画 {N_BLOCK * N_DAY:,}個", fontsize=13)
save(fig, "a1637_random_blocks.png", SRC)

print(para.to_string()); print(th.to_string()); print(trap.to_string()); print(quad.to_string())
print("sec", round(time.time() - T0, 1))
