"""A1635 円や円弧の形を、ふちの上に角を置いた多角形で近似すると、角の数でどれだけ本当の面積に近づき、
なぜいつも小さく出るのか。企画70の共通の場（床C：片側の壁が円弧の架空の店の床、巻き尺は1mm単位・誤差の標準偏差2mm）。seed 1635"""
import time, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, RES, DATA, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

T0 = time.time()
SEED = 1635
DEPTH = 10.0          # 奥行き（まっすぐの壁の長さ）m
W_END = 6.0           # 両端の幅 m
BULGE = 2.0           # 円弧のふくらみ（真ん中の幅 8m − 6m）
TAPE_SD = 0.002       # 巻き尺の1回ごとの誤差（標準偏差）m
K_LIST = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96]
N_REP = 2000
N_ROB = 1000
N_CIRCLE = [4, 6, 8, 12, 16, 24, 48, 96]
R_TABLE = 2.0         # 場面だけで足す丸い展示台の半径 m
SRC = "出典：架空の店の床C（作成者が置いた本当の形・巻き尺の誤差からの乱数、seed 1635）"


def arc_geom(bulge, depth=DEPTH):
    """弦の長さ depth・ふくらみ bulge の円弧の半径と半分の中心角"""
    R = (depth ** 2 / 4 + bulge ** 2) / (2 * bulge)
    alpha = np.arcsin((depth / 2) / R)
    return R, alpha


def true_area(bulge, convex=True, depth=DEPTH, w_end=W_END):
    """凸（外へふくらむ）なら 両端の幅 w_end の長方形＋弓形。凹（内へへこむ）なら 両端の幅 w_end+bulge の長方形−弓形"""
    R, a = arc_geom(bulge, depth)
    seg = R ** 2 * a - (depth / 2) * (R - bulge)
    if convex:
        return w_end * depth + seg
    return (w_end + bulge) * depth - seg


def floor_points(k, bulge, convex=True, depth=DEPTH, w_end=W_END):
    """まっすぐの壁を x=0、円弧のふちに k+1 個の角（両端をふくむ、中心角で等間隔）。反時計回りの頂点"""
    R, a = arc_geom(bulge, depth)
    ang = np.linspace(-a, a, k + 1)
    y = depth / 2 + R * np.sin(ang)
    if convex:
        cx = w_end + bulge - R
        x = cx + R * np.cos(ang)
    else:
        cx = w_end + R
        x = cx - R * np.cos(ang)
    pts = [(0.0, depth), (0.0, 0.0)] + list(zip(x, y))
    return np.array(pts)


def shoelace(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def measure(rng, p, n, sd):
    """角の位置を巻き尺で測る：まっすぐの壁からの距離（x）と、壁の端からの距離（y）を1回ずつ。1mm単位で読む。
    (0,0) は測る起点なので誤差なし"""
    noise = rng.normal(0, sd, (n,) + p.shape)
    noise[:, 1, :] = 0.0
    m = np.round((p[None] + noise) * 1000) / 1000
    m[:, 0, 0] = 0.0; m[:, 1, :] = 0.0     # まっすぐの壁の上の角の x は 0（壁の上に置く）
    x, y = m[..., 0], m[..., 1]
    return 0.5 * np.abs((x * np.roll(y, -1, axis=1)).sum(1) - (y * np.roll(x, -1, axis=1)).sum(1))


def run_case(rng, bulge, convex, sd, n_rep, ks=K_LIST):
    A = true_area(bulge, convex)
    rows = []
    for k in ks:
        p = floor_points(k, bulge, convex)
        poly = shoelace(p)
        meas = measure(rng, p, n_rep, sd)
        rows.append(dict(k=k, true_m2=round(A, 4), polygon_m2=round(poly, 4), bias_m2=round(poly - A, 4),
                         bias_pct=round((poly - A) / A * 100, 4),
                         meas_mean_m2=round(meas.mean(), 4), meas_sd_m2=round(meas.std(ddof=1), 4),
                         meas_err_mean_m2=round(meas.mean() - A, 4),
                         meas_rmse_m2=round(np.sqrt(((meas - A) ** 2).mean()), 4),
                         under_pct=round((meas < A).mean() * 100, 2)))
    return pd.DataFrame(rows)


def first_k_hidden(df):
    """形の近似の不足（|bias|）が、測る誤差の標準偏差より小さくなる最初の角の区切りの数"""
    ok = df[df["bias_m2"].abs() < df["meas_sd_m2"]]
    return int(ok["k"].iloc[0]) if len(ok) else None


rng = np.random.default_rng(SEED)
R0, a0 = arc_geom(BULGE)
A0 = true_area(BULGE)
seg0 = A0 - W_END * DEPTH

# 1) 共通の場の床C（凸、ふくらみ2m、巻き尺2mm）
base = run_case(rng, BULGE, True, TAPE_SD, N_REP)
base["bias_pct_of_bulge"] = (base["bias_m2"] / seg0 * 100).round(4)
# 弓形1つ分の不足の式：区切り1つの中心角 φ=2α/k、不足＝k×R²(φ−sinφ)/2
phi = 2 * a0 / base["k"]
base["bias_formula_m2"] = (-(base["k"] * R0 ** 2 * (phi - np.sin(phi)) / 2)).round(4)
base.to_csv(RES / "floor_c_by_k.csv", index=False)

# 2) 丸い展示台（場面だけで足す。半径2m）：ふちの上に角（内側）と、辺がふちに触れる多角形（外側）
circ = []
for n in N_CIRCLE:
    inner = n / 2 * np.sin(2 * np.pi / n) / np.pi
    outer = n * np.tan(np.pi / n) / np.pi
    circ.append(dict(n=n, inner_ratio=round(inner, 6), outer_ratio=round(outer, 6),
                     inner_short_pct=round((1 - inner) * 100, 4), outer_over_pct=round((outer - 1) * 100, 4),
                     inner_m2=round(inner * np.pi * R_TABLE ** 2, 4), outer_m2=round(outer * np.pi * R_TABLE ** 2, 4),
                     inner_short_ratio_n_to_2n=round((1 - inner) / (1 - (n * np.sin(np.pi / n) / np.pi)), 4)))
circ = pd.DataFrame(circ)
circ.to_csv(RES / "circle_by_n.csv", index=False)

# 3) 確かめ：ふくらみ（1・2・3m）× 巻き尺の誤差（1・2・4mm）× 凸・凹 の18通り
rob = []
for convex in [True, False]:
    for b in [1.0, 2.0, 3.0]:
        for sd in [0.001, 0.002, 0.004]:
            d = run_case(rng, b, convex, sd, N_ROB)
            g = d.set_index("k")
            rob.append(dict(shape="凸（外へふくらむ）" if convex else "凹（内へへこむ）", bulge_m=b, tape_sd_mm=sd * 1000,
                            true_m2=float(g.loc[1, "true_m2"]),
                            bias_k4_m2=float(g.loc[4, "bias_m2"]), bias_k8_m2=float(g.loc[8, "bias_m2"]),
                            bias_k4_pct=float(g.loc[4, "bias_pct"]), bias_k8_pct=float(g.loc[8, "bias_pct"]),
                            meas_sd_k8_m2=float(g.loc[8, "meas_sd_m2"]),
                            first_k_hidden=first_k_hidden(d)))
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robust.csv", index=False)

# データ：共通の場の床C、角8つ分（k=8）の本当の角の位置と1回目の測り値
p8 = floor_points(8, BULGE)
m8 = p8 + np.vstack([np.zeros((2, 2)), rng.normal(0, TAPE_SD, (len(p8) - 2, 2))])
m8 = np.round(m8 * 1000) / 1000
m8[0, 0] = 0.0
pd.DataFrame(dict(point=np.arange(len(p8)), true_x_m=p8[:, 0].round(4), true_y_m=p8[:, 1].round(4),
                  meas_x_m=m8[:, 0], meas_y_m=m8[:, 1])).to_csv(DATA / "floor_c_k8_points.csv", index=False)

g = base.set_index("k")
main = dict(
    floor_c=dict(depth_m=DEPTH, width_end_m=W_END, width_mid_m=W_END + BULGE, radius_m=round(R0, 4),
                 half_angle_deg=round(np.degrees(a0), 4), true_area_m2=round(A0, 4), bulge_area_m2=round(seg0, 4),
                 rect_area_m2=W_END * DEPTH),
    by_k={int(k): dict(polygon_m2=float(g.loc[k, "polygon_m2"]), bias_m2=float(g.loc[k, "bias_m2"]),
                       bias_pct=float(g.loc[k, "bias_pct"]), bias_pct_of_bulge=float(g.loc[k, "bias_pct_of_bulge"]),
                       meas_sd_m2=float(g.loc[k, "meas_sd_m2"]), meas_err_mean_m2=float(g.loc[k, "meas_err_mean_m2"]),
                       under_pct=float(g.loc[k, "under_pct"])) for k in K_LIST},
    first_k_bias_below_meas_sd=first_k_hidden(base),
    bias_ratio_k4_to_k8=round(float(g.loc[4, "bias_m2"] / g.loc[8, "bias_m2"]), 4),
    bias_ratio_k8_to_k16=round(float(g.loc[8, "bias_m2"] / g.loc[16, "bias_m2"]), 4),
    max_abs_formula_diff_m2=round(float((base["bias_m2"] - base["bias_formula_m2"]).abs().max()), 6),
    robust_first_k_range=[int(rob["first_k_hidden"].min()), int(rob["first_k_hidden"].max())],
    robust_bias_k8_pct_range=[float(rob["bias_k8_pct"].min()), float(rob["bias_k8_pct"].max())],
    n_rep=N_REP, n_rob=N_ROB, seed=SEED,
)
json.dump(main, open(RES / "a1635_main.json", "w"), ensure_ascii=False, indent=1)

# 図1：床Cと角の数
fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.6), sharey=True)
R, a = arc_geom(BULGE)
t = np.linspace(-a, a, 400)
ax_true = W_END + BULGE - R + R * np.cos(t); ay_true = DEPTH / 2 + R * np.sin(t)
for ax, k in zip(axes, [2, 4, 8]):
    p = floor_points(k, BULGE)
    ax.fill(np.r_[0, 0, ax_true], np.r_[DEPTH, 0, ay_true], color=LIGHT, alpha=0.6, lw=0)
    ax.plot(ax_true, ay_true, color=BLUE, lw=2, label="本当の壁（円弧）")
    pp = np.vstack([p, p[:1]])
    ax.plot(pp[:, 0], pp[:, 1], color=ORANGE, lw=1.6, label="ふちの上に角を置いた多角形")
    ax.scatter(p[2:, 0], p[2:, 1], color=ORANGE, s=14, zorder=3)
    ax.plot([0, 0], [0, DEPTH], color=INK, lw=2)
    ax.set_title(f"円弧を{k}つに区切る：{g.loc[k, 'bias_m2']:+.4f}㎡", fontsize=11)
    ax.set_aspect("equal"); ax.set_xlim(-0.5, 9); ax.set_ylim(-0.5, 10.5)
    ax.set_xlabel("まっすぐの壁からの距離（m）")
axes[0].set_ylabel("壁に沿った位置（m）")
axes[0].legend(loc="lower left", fontsize=8, frameon=False)
fig.suptitle(f"床C（本当の面積 {A0:.4f}㎡）：角を結ぶ線はいつも円弧の内側を通る", fontsize=13)
save(fig, "a1635_shape.png", SRC)

# 図2：角の区切りの数ごとの不足と、測る誤差の大きさ
fig, ax = plt.subplots(figsize=(7.6, 4.6))
ax.plot(base["k"], -base["bias_m2"], "o-", color=ORANGE, label="多角形の不足（本当の面積−多角形、作りの値）")
ax.plot(base["k"], base["meas_sd_m2"], "s--", color=BLUE, label="巻き尺で角を測った面積のばらつき（標準偏差）")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(K_LIST); ax.set_xticklabels([str(k) for k in K_LIST])
ax.set_xlabel("円弧を区切る数（角の数−1）")
ax.set_ylabel("㎡（対数の目盛り）")
ax.set_title(f"区切りを2倍にすると不足は約4分の1。{first_k_hidden(base)}つから先は測る誤差の方が大きい")
ax.legend(fontsize=9, frameon=False)
save(fig, "a1635_bias_vs_k.png", SRC)

# 図3：確かめ
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw=dict(width_ratios=[1, 1.6]))
r6 = rob[rob["tape_sd_mm"] == 2.0]
lab6 = [f"{'凸' if s.startswith('凸') else '凹'}・ふくらみ{b:g}m" for s, b in zip(r6["shape"], r6["bulge_m"])]
col6 = [ORANGE if s.startswith("凸") else BLUE for s in r6["shape"]]
a1.bar(range(len(r6)), r6["bias_k8_pct"], color=col6)
a1.axhline(0, color=INK, lw=0.8)
a1.set_xticks(range(len(r6))); a1.set_xticklabels(lab6, rotation=40, ha="right", fontsize=9)
a1.set_ylabel("8つに区切った多角形のずれ（%）")
a1.set_title("凸の壁は小さく、凹の壁は大きく出る", fontsize=11)
lab = [f"{'凸' if s.startswith('凸') else '凹'}{b:g}m・{sd:g}mm" for s, b, sd in zip(rob["shape"], rob["bulge_m"], rob["tape_sd_mm"])]
col = [ORANGE if s.startswith("凸") else BLUE for s in rob["shape"]]
a2.bar(range(len(rob)), rob["first_k_hidden"], color=col)
a2.set_ylim(0, 100)
a2.set_xticks(range(len(rob))); a2.set_xticklabels(lab, rotation=70, fontsize=8)
a2.set_ylabel("不足が測る誤差を下回る区切りの数")
a2.set_title("区切りをいくつにすると測る誤差に埋もれるか（18通り）", fontsize=11)
fig.suptitle("確かめ：ふくらみ（1・2・3m）× 巻き尺の誤差（1・2・4mm）× 凸・凹", fontsize=13)
save(fig, "a1635_robust.png", SRC, y=-0.13)

print(json.dumps(main, ensure_ascii=False)[:1500])
print(rob.to_string())
print(base.to_string())
print(circ.to_string())
print("sec", round(time.time() - T0, 1))
