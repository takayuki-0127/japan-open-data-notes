"""4007 横切った跡を1つ選んで歩いた向きにたどるとき、今いる所までのまっすぐの距離と、300m以内にいる割合"""
NO = 4007
import csv, json
from common import *

N = 20_000                                             # 主な値の晩の数
TURNS = (STRAIGHT, TURN, WINDING)
NAME = {10.0: "ほぼまっすぐ（10度）", 25.0: "共通の場（25度）", 60.0: "よく曲がる（60度）"}
COL = {10.0: GREEN, 25.0: BLUE, 60.0: ORANGE}
SEED = [NO, 1]
AGAIN = [[NO * 100 + j, 1] for j in range(1, 6)]       # 作り直し5通りの種
r4 = lambda v: round_half_up(v, 4)
t1 = lambda v, nd=1: f"{round_half_up(v, nd):.{nd}f}"
SRC = f"出典：作成者が置いた架空の雪の原（記事{NO}。乱数の種 {NO}、作り直しは {NO}01〜{NO}05）"


def pm(parts, scale=1.0):
    """まとまりごとの（分子, 分母）から、[値, ±の幅]"""
    v, e = ratio(parts); return [r4(scale * v), r4(scale * e)]


def spread(rows):
    """作り直し5通りの、いちばん小さい値と大きい値"""
    return [r4(min(rows)), r4(max(rows))]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    back = list(csv.reader(open(path, encoding="utf-8")))
    assert len(set(head)) == len(head) and all(len(r) == len(head) for r in back)


def dump(obj):
    got = rounded(field_check())
    obj = {"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **obj}
    json.dump(obj, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("場の確かめ", obj["field_check"]["all_equal"])


# ---- 選んだ跡から今いる所まで ----
NEAR = (100.0, 300.0, 500.0)


def follow(seed, nights=N, **kw):
    """晩ごとに1本選んだ表と、全部の跡の表。列は、今いる所までのまっすぐ・たどる長さ・始めの所までのまっすぐ・始めの所から今いる所までのまっすぐ・晩"""
    pick = np.random.default_rng([*seed, 9]); A, B = [], []
    for b, w in enumerate(blocks(seed, nights, **kw)):
        c = crossings(w); i = (c["night"], c["animal"]); X, Y = w["x"][i], w["y"][i]
        rows = np.c_[np.hypot(X[:, -1] - c["x"], Y[:, -1] - c["y"]), w["sum"][i] - c["s"], np.hypot(X[:, 0] - c["x"], Y[:, 0] - c["y"]),
                     np.hypot(X[:, -1] - X[:, 0], Y[:, -1] - Y[:, 0]), b * BLOCK + c["night"]]
        o = np.lexsort((pick.random(len(rows)), c["night"])); first = np.r_[True, np.diff(c["night"][o]) > 0]
        A.append(rows[o][first]); B.append(rows)
    return np.concatenate(A), np.concatenate(B)


def middle(d):
    """真ん中の値と、その95%の幅（小さい順の番号から出す）"""
    s = np.sort(d); n = len(s); h = 1.96 * n ** .5 / 2
    return [r4(np.median(s)), r4(s[int(np.floor(n / 2 - h))]), r4(s[int(np.ceil(n / 2 + h))])]


def share(ok):
    p = ok.mean(); return [r4(100 * p), r4(196 * np.sqrt(p * (1 - p) / len(ok)))]


def values(a, b=None):
    out = {"nights": len(a), "straight_median_m": middle(a[:, 0]), "straight_mean_m": r4(a[:, 0].mean()), "straight_10_90_m": [r4(q_inv(a[:, 0], .1)), r4(q_inv(a[:, 0], .9))],
           **{f"within_{int(n)}m_pct": share(a[:, 0] <= n) for n in NEAR}, "along_median_m": middle(a[:, 1]), "along_mean_m": r4(a[:, 1].mean()),
           "start_nearer_pct": share(a[:, 2] < a[:, 0]), "start_to_now_median_m": middle(a[:, 3]), "start_to_now_within_300m_pct": share(a[:, 3] <= 300)}
    if b is not None:
        out["all_tracks"] = {"tracks": len(b), "straight_median_m": r4(np.median(b[:, 0])), "within_300m_pct": r4(100 * (b[:, 0] <= 300).mean()), "along_mean_m": r4(b[:, 1].mean())}
    return out


main, keep, remake, pooled = {}, {}, {}, {}
for t in TURNS:
    a, b = follow(SEED, turn=t); main[t] = values(a, b); keep[t] = a
    ag = [follow(s, turn=t)[0] for s in AGAIN]
    remake[t] = {"straight_median_m": spread([np.median(q[:, 0]) for q in ag]), "within_300m_pct": spread([100 * (q[:, 0] <= 300).mean() for q in ag])}
    pooled[t] = values(np.concatenate(ag))
cases = [("歩く長さを2倍", dict(short=600.0, long=5400.0)), ("歩く長さを全員1,500m", dict(short=1500.0, long=1500.0)),
         ("向きを変える刻み10m", dict(step=10.0)), ("向きを変える刻み5m（1万晩）", dict(step=5.0, nights=N // 2))]
sett = {c: {t: values(*follow(SEED, turn=t, **kw)) for t in TURNS} for c, kw in cases}
zero = values(*follow(SEED, turn=0.0))


# ---- たどる長さごとの、まっすぐの距離 ----
EDGE = np.array([0, 250, 500, 750, 1000, 1500, 2000, 2700.0])
def by_along(a):
    j = np.minimum(np.digitize(a[:, 1], EDGE) - 1, len(EDGE) - 2)
    return [[int((j == k).sum()), r4(np.median(a[j == k, 1])), r4(np.median(a[j == k, 0])), r4(100 * (a[j == k, 0] <= 300).mean())] for k in range(len(EDGE) - 1)]
along = {t: by_along(keep[t]) for t in TURNS}


# ---- 書き出し ----
S = lambda d: {str(int(t)): v for t, v in d.items()}
dump({"main": S(main), "remake5": S(remake), "remake5_together_100000": S(pooled), "settings": {k: S(v) for k, v in sett.items()}, "straight_0deg": zero,
      "by_along": {"edges_m": [float(e) for e in EDGE], "columns": ["跡の数", "たどる長さの真ん中", "まっすぐの距離の真ん中", "300m以内（%）"], **S(along)}})
row = lambda v: [v["nights"], *v["straight_median_m"], *v["within_100m_pct"], *v["within_300m_pct"], *v["within_500m_pct"], *v["along_median_m"], v["all_tracks"]["straight_median_m"], v["all_tracks"]["within_300m_pct"]]
write_csv(RES / "settings.csv", ["置き方", "向きの変わり方（度）", "選べた晩", "まっすぐの真ん中（m）", "まっすぐの真ん中の幅の下", "まっすぐの真ん中の幅の上", "100m以内（%）", "100m以内の±", "300m以内（%）", "300m以内の±",
                                "500m以内（%）", "500m以内の±", "たどる長さの真ん中（m）", "たどる長さの真ん中の幅の下", "たどる長さの真ん中の幅の上", "全部の跡を1票：まっすぐの真ん中（m）", "全部の跡を1票：300m以内（%）"],
          [[c, int(t)] + row(v[t]) for c, v in [("主な値", main)] + list(sett.items()) for t in TURNS] + [["まったく曲がらない", 0] + row(zero)])
write_csv(RES / "by_along.csv", ["向きの変わり方（度）", "たどる長さの下（m）", "たどる長さの上（m）", "選んだ跡の数", "たどる長さの真ん中（m）", "まっすぐの距離の真ん中（m）", "300m以内（%）"],
          [[int(t), int(EDGE[k]), int(EDGE[k + 1])] + along[t][k] for t in TURNS for k in range(len(EDGE) - 1)])
GRID = np.arange(0, 2701, 50)
write_csv(DATA / "distance_curve.csv", ["まっすぐの距離（m）"] + [f"その距離以内の割合_{int(t)}度（%）" for t in TURNS], [[int(g)] + [r4(100 * (keep[t][:, 0] <= g).mean()) for t in TURNS] for g in GRID])


# ---- 図 ----
fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.7))
for ax, t in zip(axs, TURNS):
    w = next(blocks(SEED, BLOCK, turn=t)); a = keep[t]; a = a[a[:, 4] < BLOCK]
    m, l = main[t]["straight_median_m"][0], main[t]["along_median_m"][0]
    q = a[np.argmin(abs(a[:, 0] / m - 1) + abs(a[:, 1] / l - 1))]; night = int(q[4])
    c = crossings(w); k = np.nonzero(c["night"] == night)[0]; tot = w["sum"][night, c["animal"][k]] - c["s"][k]; k = k[np.argmin(abs(tot - q[1]))]; who = c["animal"][k]
    n = int(np.ceil(w["sum"][night, who] / STEP)) + 1; x, y = w["x"][night, who, :n], w["y"][night, who, :n]; ox, oy = c["x"][k], c["y"][k]
    j = int(c["s"][k] // STEP) + 1
    ax.plot(np.r_[x[:j], ox] - ox, np.r_[y[:j], oy] - oy, color=GRAY, lw=1.8); ax.plot(np.r_[ox, x[j:]] - ox, np.r_[oy, y[j:]] - oy, color=PURPLE, lw=2)
    ax.plot([0, x[-1] - ox], [0, y[-1] - oy], color=INK, ls="--", lw=1.2); ax.plot(np.clip([-c["at"][k], LINE - c["at"][k]], -800, 800), [0, 0], color=INK, lw=4, alpha=.85, zorder=1)
    ax.plot(0, 0, "o", color=BROWN, ms=9, zorder=5); ax.plot(x[-1] - ox, y[-1] - oy, "s", color=PURPLE, ms=9, zorder=5)
    ax.add_patch(plt.Circle((0, 0), 300, fill=False, color=INK, ls=":", lw=1)); ax.set_xlim(-800, 800); ax.set_ylim(-800, 800); ax.set_aspect("equal")
    ax.set_xlabel("東西（m）"); ax.set_title(f"{NAME[t]}\nたどる長さ{t1(q[1], 0)}m・まっすぐ{t1(q[0], 0)}m（{night + 1}晩め）", fontsize=11)
axs[0].set_ylabel("南北（m）")
h = [plt.Line2D([], [], color=INK, lw=4), plt.Line2D([], [], color=BROWN, marker="o", ls="", ms=9), plt.Line2D([], [], color=PURPLE, lw=2), plt.Line2D([], [], color=GRAY, lw=2),
     plt.Line2D([], [], color=PURPLE, marker="s", ls="", ms=9), plt.Line2D([], [], color=INK, ls="--"), plt.Line2D([], [], color=INK, ls=":")]
fig.legend(h, ["人が歩く線", "選んだ跡", "跡から先の道", "跡までの道", "今いる所", "まっすぐの距離", "選んだ跡から300m"], loc="upper center", bbox_to_anchor=(.5, .03), ncol=7, frameon=False, fontsize=9.5); fig.subplots_adjust(wspace=.3)
save(fig, "a4007_one_track.png", SRC + "。始めの500晩のうち、2つの長さがどちらも真ん中の値に近い晩。選んだ跡を0に置く", y=-0.06)

fig, ax = plt.subplots(figsize=(8.8, 4.9))
for t in TURNS:
    ax.plot(GRID, [100 * (keep[t][:, 0] <= g).mean() for g in GRID], color=COL[t], lw=2, label=NAME[t]); p = main[t]["within_300m_pct"][0]
    ax.plot(300, p, "o", color=COL[t]); ax.text(*((330, p - 1) if t == STRAIGHT else (285, p + 1)), f"{t1(p)}%", fontsize=10, va="top" if t == STRAIGHT else "bottom", ha="left" if t == STRAIGHT else "right")
ax.axvline(300, color=INK, ls=":", lw=1); ax.set_xlim(0, 2000); ax.set_ylim(0, 100); ax.set_xlabel("選んだ跡から今いる所までの、まっすぐの距離（m）"); ax.set_ylabel("その距離以内にいる割合（%）")
ax.legend(frameon=False, fontsize=10, loc="lower right"); ax.set_title("よく曲がる歩き方ほど、今いる所は選んだ跡に近い")
save(fig, "a4007_distance_curve.png", SRC + "。跡のある晩ごとに1本選ぶ")

fig, ax = plt.subplots(figsize=(8.8, 4.9))
for t in TURNS: ax.plot([v[1] for v in along[t]], [v[2] for v in along[t]], "o-", color=COL[t], label=NAME[t])
ax.plot([0, 2300], [0, 2300], color=INK, ls=":", lw=1, label="まっすぐ歩いたとき"); ax.set_xlim(0, 2300); ax.set_ylim(0, 2300)
ax.set_xlabel("跡から今いる所まで、たどる長さ（m。区切りごとの真ん中の値）"); ax.set_ylabel("まっすぐの距離の真ん中（m）"); ax.legend(frameon=False, fontsize=10); ax.set_title("同じ長さをたどっても、離れる距離は曲がり方で違う")
save(fig, "a4007_along_and_straight.png", SRC)
