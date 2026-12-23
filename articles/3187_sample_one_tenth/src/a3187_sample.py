"""3187：10,000個と1,000個の2つの集まりから1割だけを抜き出して打つと、塗られた面積の比が何倍から何倍になるか"""
import csv, json
from common import *

BIG, SMALL = 10000, 1000                 # 左の山・右の山の点の数（左を先に打つ）
KEEP = (100, 50, 20, 10, 5, 2, 1)        # 残す割合（%）
SRC = "出典：作成者が置いた架空の場（乱数の種 3177）。500×500画素、200枚。"


def two_area(z, r=RADIUS, pick=None, na=BIG, nb=SMALL):
    """図ごとの、左の山・右の山の塗られた画素の数［2×図］。pick があれば、もとの2つの山から図ごとにその個数だけ残す"""
    out = np.zeros((2, len(z)))
    for i, q in enumerate(z):
        if pick is None: a, xy = na, two_hills(q, na, nb)
        else: a, b = pick[i]; xy = two_hills(q, BIG, SMALL); xy = np.concatenate([xy[:a], xy[BIG:BIG + b]])
        s = paint(xy, r)["seen"]; out[:, i] = s[:a].sum(), s[a:].sum()
    return out


def formula(na=BIG, nb=SMALL, r=RADIUS):
    """近い式：2つの山を別々の図に打ったときの面積の比"""
    return hill_area(na, r, TWO) / hill_area(nb, r, TWO)


def put(t, key="times"):
    return {key: t[0], key + "_lo": t[1], key + "_hi": t[2]}


def row(p, f):
    """面積の比（合計どうし）・1枚ごとの比の散らばり・式の値"""
    v = p[0] / p[1]
    return {**put(ratio_band(*p)), "formula_times": f, "p10": q_inv(v, .1), "p50": q_inv(v, .5), "p90": q_inv(v, .9), "min": v.min(), "max": v.max(), "left_px": p[0].mean(), "right_px": p[1].mean()}


def tidy(x):
    if isinstance(x, dict): return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [tidy(v) for v in x]
    if isinstance(x, (float, np.floating)): return round_half_up(x, 4)
    return int(x) if isinstance(x, np.integer) else x


def table(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(tidy(rows))


def picks(seed, k):
    """1点ずつ1割の当たりで残すときの、左・右の残る個数（場の場所はでたらめなので、頭からこの個数を取る）"""
    g = np.random.default_rng([seed, 8]); return [(int(g.binomial(BIG, .1)), int(g.binomial(SMALL, .1))) for _ in range(k)]


def main():
    got = rounded(field_check()); assert got == FIELD_EXPECTED
    z = make_hill(); P = {k: two_area(z, na=BIG * k // 100, nb=SMALL * k // 100) for k in KEEP}
    keep = [{"keep_pct": k, "left_points": BIG * k // 100, "right_points": SMALL * k // 100, **row(P[k], formula(BIG * k // 100, SMALL * k // 100))} for k in KEEP]
    k1 = picks(FIELD_SEED, FIGS); c = two_area(z, pick=k1); right = np.array([b for _, b in k1]); left = np.array([a for a, _ in k1])
    chance = {**row(c, formula(1000, 100)), "left_kept_min": left.min(), "left_kept_max": left.max(), "right_kept_min": right.min(), "right_kept_max": right.max(), "right_kept_p10": q_inv(right, .1), "right_kept_p90": q_inv(right, .9)}
    small = [{"radius_px": r, "keep_pct": k, **row(P[k] if r == 3 else two_area(z, r, na=BIG * k // 100, nb=SMALL * k // 100), formula(BIG * k // 100, SMALL * k // 100, r))} for r in (3, 1) for k in (100, 10)]
    xy = [two_hills(z[0], 10000, 1000).copy(), two_hills(z[0], 1000, 100).copy()]; del z
    remake = []
    for i in range(1, 6):
        s = FIELD_SEED * 100 + i; y = make_hill(s); remake.append({"seed": s, **put(ratio_band(*two_area(y)), "all_times"), **put(ratio_band(*two_area(y, na=1000, nb=100)), "tenth_times"), **put(ratio_band(*two_area(y, pick=picks(s, FIGS))), "chance_times")}); del y
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "main": {"all": keep[0], "tenth": keep[3]}, "by_keep": keep, "by_chance": chance, "by_radius": small, "remake": remake}
    (RES / "a3187_main.json").write_text(json.dumps(tidy(out), ensure_ascii=False, indent=1), encoding="utf-8")
    for name, rows in (("by_keep", keep), ("by_radius", small), ("by_chance", [chance]), ("remake", remake)): table(RES / (name + ".csv"), rows)
    ex, ch, al = P[10][0] / P[10][1], c[0] / c[1], P[100][0] / P[100][1]
    table(DATA / "figures_ratio.csv", [{"figure": i + 1, "all_left_px": int(P[100][0, i]), "all_right_px": int(P[100][1, i]), "all_times": al[i], "tenth_left_px": int(P[10][0, i]), "tenth_right_px": int(P[10][1, i]), "tenth_times": ex[i],
                                         "chance_left_points": k1[i][0], "chance_right_points": k1[i][1], "chance_times": ch[i]} for i in range(FIGS)])
    f = lambda v: "%s倍" % format(round_half_up(v, 2), ".2f")

    # 図1：見本
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 5.4))
    for a, p, n, t in zip(ax, xy, (10000, 1000), ("そのまま打つ（10,000個と1,000個）", "1割だけ打つ（1,000個と100個）")):
        o = paint(p)["owner"].reshape(SIZE, SIZE); m = np.where(o < 0, 0, np.where(o < n, 1, 2)); a.imshow(m, cmap=ListedColormap(["white", BLUE, ORANGE]), vmin=0, vmax=2, interpolation="nearest")
        i, j = (m == 1).sum(), (m == 2).sum(); a.set_title("%s\n面積の比 %s" % (t, f(i / j)), fontsize=12); a.set_xticks([]); a.set_yticks([]); [s.set_visible(True) or s.set_color(GRAY) for s in a.spines.values()]
    fig.legend(handles=[Patch(fc=BLUE, label="左の山"), Patch(fc=ORANGE, label="右の山（あとから打つ）")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.05)); save(fig, "a3187_sample.png", SRC.replace("200枚", "200枚のうちの1枚目"), 0.04)

    # 図2：残す割合
    fig, a = plt.subplots(figsize=(9, 4.9)); y = [r["times"] for r in keep]
    b = a.bar(range(7), y, 0.62, color=[GREEN if k == 10 else "white" for k in KEEP], ec=INK, lw=1.1); a.errorbar(range(7), y, [[r["times"] - r["times_lo"] for r in keep], [r["times_hi"] - r["times"] for r in keep]], fmt="none", ecolor=INK, capsize=4, lw=1.2)
    s = a.scatter(range(7), [r["formula_times"] for r in keep], marker="D", s=40, color=GRAY, ec=INK, lw=0.7, zorder=4); l = a.axhline(10, color=GRAY, lw=1.8, ls="--")
    for i, v in enumerate(y): a.text(i, 10.2 if v > 9 else v + 0.42, f(v), ha="center")
    a.set_xticks(range(7), ["%d%%\n%s個と\n%s個" % (r["keep_pct"], format(r["left_points"], ","), format(r["right_points"], ",")) for r in keep]); a.set(ylim=(0, 12.4), ylabel="塗られた面積の比（左÷右）", xlabel="残す割合")
    a.legend([b[0], b[3], s, l], ["数えた比（線は値の幅）", "1割を抜き出した比", "近い式の値", "件数の比（10倍）"], frameon=False, ncol=2, loc="upper left", fontsize=10); a.set_title("減らすほど10倍に近づくが、数えた割合ではどれも届かない"); save(fig, "a3187_by_keep.png", SRC, -0.08)

    # 図3：1枚ごとの振れ
    fig, ax = plt.subplots(3, 1, figsize=(8.8, 6), sharex=True); w = np.arange(2, 9.01, 0.1)
    for a, v, t, k in zip(ax, (al, ex, ch), ("そのまま打つ", "ちょうど1割（1,000個と100個）", "1点ずつ1割の当たりで残す（個数も動く）"), (dict(color="white"), dict(color=GREEN), dict(color=GREEN, hatch="///", alpha=0.6))):
        a.hist(v, w, ec=INK, lw=0.7, **k); a.set_title("%s：10%%点%s〜90%%点%s" % (t, f(q_inv(v, .1)), f(q_inv(v, .9))), fontsize=11.5, loc="left"); a.set_ylabel("図の数（枚）")
    ax[2].set_xlabel("1枚ごとの面積の比（左÷右、倍）"); assert max(ch.max(), ex.max()) < 9 and al.min() > 2; fig.tight_layout(); save(fig, "a3187_per_figure.png", SRC)


if __name__ == "__main__":
    main()
