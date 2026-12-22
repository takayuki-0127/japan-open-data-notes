"""2995 残ったかけらを10の区画に分け、区画ごとに器をまとめてから足すと、全体で1回だけまとめた数の何倍になるのか？（かけらの数）

共通の場（場の種2985、2,000回）の40m四方の土地を10区画（1つ8m×20m）に分ける。
残る割合（5〜100%）と、かけらの散らばる広さ（1・3・9m）を動かし、倍率が残る割合とともに大きくなるか小さくなるかを数える。
土地の端を越えたかけらは反対側から入れる。確かめに、土地の外でなくなる置き方でも数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2995
SRC = "出典：作成者が置いた架空のデータ（記事2995、乱数の種 2985）"
REMAKE = tuple(range(299501, 299506))      # 場を作り直す確かめの種
GRID = (.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.)


def m3(v):
    """回ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回の振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）、振れは2列に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif isinstance(v, list):
                o[k + "_p10"], o[k + "_p90"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(rows, key):
    """図に付ける幅（平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def ratio(a, c):
    return a / c


def plot_no(x, y, nx, ny):
    """片の入る区画の番号（横 nx×縦 ny）"""
    return (np.minimum((x / (LAND / nx)).astype(np.int64), nx - 1) * ny + np.minimum((y / (LAND / ny)).astype(np.int64), ny - 1)).astype(np.int8)


def cells(k, g, m):
    """器ごとの、残った片のある区画の数［回×器］。区画の合計は、これを器で足した数"""
    return sum((k & (g == j)).any(2).astype(np.int16) for j in range(m))


def places_no_return(F, spread, seed=FIELD_SEED):
    """確かめ：make_places と同じ乱数で、土地の端を越えた片を反対側から入れない場所"""
    s = F["u"].shape; c = np.random.default_rng([seed, 3]).random((s[0], s[1], 2)) * LAND; g = np.random.default_rng([seed, 4])
    return tuple((c[:, :, a, None] + spread * g.standard_normal(s)).astype(np.float32) for a in (0, 1))


def no_return(F, spread, seed=FIELD_SEED):
    """端を越えた片がなくなる置き方：残る割合ごとに、残った片 k、土地の中の片 ki、区画ごとの合計、全体で1回まとめた数"""
    x, y = places_no_return(F, spread, seed); inside = (x >= 0) & (x < LAND) & (y >= 0) & (y < LAND)
    g = plot_no(np.clip(x, 0, LAND), np.clip(y, 0, LAND), 5, 2); del x, y
    for p in KEEPS:
        k = keep_even(F, p); ki = k & inside
        yield p, k, ki, cells(ki, g, 10).sum(1), count_linked(ki)


def naive(F, x, y, p, runs=20):
    """別の作り：1片ずつ見た区画ごとの合計（20回分、5×2）"""
    tot = 0
    for i in range(runs):
        for v in range(F["n"].shape[1]):
            tot += len({(int(x[i, v, j] // 8), int(y[i, v, j] // 20)) for j in range(F["n"][i, v]) if F["u"][i, v, j] < p})
    return tot


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); keeps = {p: keep_even(F, p) for p in GRID}; L = {p: count_linked(k) for p, k in keeps.items()}
    rows, by_left = [], []; left = {p: keeps[p].sum(2) for p in KEEPS}
    for s in SPREADS + (1000.,):
        x, y = make_places(F, s); g = plot_no(x, y, 5, 2)
        for p in (GRID if s < 100 else KEEPS):
            w = cells(keeps[p], g, 10); a = w.sum(1)
            rows.append({"spread_m": s, "keep_pct": round(100 * p), "sum_n": m3(a), "linked_n": m3(L[p]), "times": b3(ratio, a, L[p]), "times_swing": swing(a / L[p]), "sum_over_200": m3(a / 200)})
            if s == 3. and p in KEEPS:
                q = left[p]
                for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 15)):
                    z = (q >= lo) & (q <= hi); n = z.sum(1); by_left.append({"keep_pct": round(100 * p), "pieces_left": f"{lo}片" if lo == hi else f"{lo}片以上", "share_of_linked_pct": b3(lambda a, c: 100 * a / c, n, L[p]), "plots_per_vessel": b3(ratio, (w * z).sum(1), n)})
        if s == 3.:
            res["naive_check_20runs"] = {"naive": naive(F, x, y, .3), "this": int(cells(keeps[.3], g, 10)[:20].sum())}
            grids = []
            for nx, ny in ((1, 1), (2, 1), (2, 2), (5, 1), (5, 2), (10, 1), (5, 4), (10, 10)):
                h = plot_no(x, y, nx, ny); r = {"plots": nx * ny, "shape": f"{nx}×{ny}（1つ{LAND / nx:g}m×{LAND / ny:g}m）"}
                for p in KEEPS:
                    r[f"times_{round(100 * p)}pct"] = b3(ratio, cells(keeps[p], h, nx * ny).sum(1), L[p])
                grids.append(r)
            res["grids"] = grids
    res["main"] = rows; res["by_pieces_left"] = by_left
    pick = {(r["spread_m"], r["keep_pct"]): r for r in rows}
    res["cross_place"] = {"9m_10pct": pick[9., 10]["times"], "1m_60pct": pick[1., 60]["times"]}
    del keeps, x, y, g, h, w, left
    res["no_return"] = []
    for s in SPREADS:
        for p, k, ki, a, c in no_return(F, s):
            res["no_return"].append({"spread_m": s, "keep_pct": round(100 * p), "lost_piece_pct": b3(lambda a, c: 100 * (1 - a / c), count_pieces(ki), count_pieces(k)), "sum_n": m3(a), "linked_n": m3(c), "times": b3(ratio, a, c), "times_swing": swing(a / c)})
        del k, ki
    del F
    G = make_field(split=2); x, y = make_places(G, 3.); g = plot_no(x, y, 5, 2); del x, y; res["twice_as_fine"] = []
    for p in KEEPS:
        k = keep_even(G, p); a = cells(k, g, 10).sum(1); res["twice_as_fine"].append({"keep_pct": round(100 * p), "sum_n": m3(a), "linked_n": m3(count_linked(k)), "times": b3(ratio, a, count_linked(k))})
    del G, k, g
    res["remake"] = []; res["remake_no_return"] = []
    for sd in REMAKE:
        H = make_field(sd); r = {"seed": sd}
        for s in SPREADS:
            g = plot_no(*make_places(H, s, sd), 5, 2)
            for p in KEEPS:
                k = keep_even(H, p); r[f"{int(s)}m_{round(100 * p)}pct"] = float(cells(k, g, 10).sum() / count_linked(k).sum())
        res["remake"].append(r)
        res["remake_no_return"].append({"seed": sd, **{f"{int(s)}m_{round(100 * p)}pct": float(a.sum() / c.sum()) for s in SPREADS for p, _, _, a, c in no_return(H, s, sd)}})
    json.dump(res, open(RES / "a2995_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_spread_keep.csv", rows); write_csv(RES / "by_grid.csv", res["grids"]); write_csv(RES / "by_pieces_left.csv", by_left)
    write_csv(RES / "no_return.csv", res["no_return"]); write_csv(DATA / "remake.csv", res["remake"]); write_csv(DATA / "remake_no_return.csv", res["remake_no_return"])

    look = {1.: ("-", "o"), 3.: ("--", "s"), 9.: ("-.", "^")}
    # 図1：倍率は残る割合とともに大きくなる
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for s in SPREADS:
        r = [z for z in rows if z["spread_m"] == s]; v, e = err(r, "times"); ls, mk = look[s]; X = [z["keep_pct"] for z in r]
        ax.errorbar(X, v, yerr=e, color=INK, lw=1.1, ls=ls, marker=mk, ms=7, mfc=LIGHT, mec=INK, mew=.8, ecolor=INK, label=f"{int(s)}m" + ("（主な場）" if s == 3 else ""))
        for z in r:
            if z["keep_pct"] in (30, 60): ax.text(z["keep_pct"] - 1, z["times"][0] + .1, t(z["times"][0]), ha="right", fontsize=9.5)
    ax.axhline(1, color=INK, ls=":", lw=1.2); ax.text(102, .94, "1倍", fontsize=9, ha="right", va="top"); ax.text(10, .94, "残る10%では " + "・".join(t(pick[s, 10]["times"][0]) for s in SPREADS) + "倍（1・3・9m）", fontsize=9.5, va="top"); ax.set_xlim(0, 103); ax.set_ylim(.7, 4.9); ax.set_xticks(range(0, 101, 10))
    ax.set_xlabel("残る割合（%）"); ax.set_ylabel("区画ごとの合計÷全体で1回まとめた数（倍）\n縦軸は0.7倍から", linespacing=1.5); ax.legend(frameon=False, title="散らばる広さ", loc="upper left")
    ax.set_title("同じ散らばり方なら、よく残った場所ほど倍率は大きい")
    save(fig, "a2995_by_keep.png", SRC + "。10区画（1つ8m×20m）。縦の細い線は2,000回の平均の幅")

    # 図2：足した数・全体で1回の数・本当の200個
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4.4), sharey=True); X = np.arange(3)
    for ax, s in zip(axes, SPREADS):
        r = [pick[s, k] for k in (10, 30, 60)]; v, e = err(r, "linked_n"); w, f = err(r, "sum_n")
        ax.bar(X - .2, v, .38, yerr=e, color=BLUE, edgecolor="white", error_kw={"ecolor": INK, "elinewidth": 1}, label="全体で1回（つないだ数）")
        ax.bar(X + .2, w, .38, yerr=f, color=LIGHT, edgecolor=INK, lw=.7, hatch="//", error_kw={"ecolor": INK, "elinewidth": 1}, label="区画ごとの合計")
        for i in X: ax.text(i - .2, 12, t(v[i], 0), ha="center", fontsize=9.5, color="white"); ax.text(i + .2, w[i] + 10, t(w[i], 0), ha="center", fontsize=9.5, bbox={"fc": "white", "ec": "none", "pad": .5})
        ax.axhline(200, color=GRAY, lw=1.6, label="本当の200個"); ax.set_xticks(X); ax.set_xticklabels(["残る10%", "残る30%", "残る60%"]); ax.set_title(f"散らばる広さ{int(s)}m", fontsize=12); ax.set_ylim(0, 720)
    axes[0].set_ylabel("器の数（個）"); axes[0].legend(frameon=False, loc="upper left", fontsize=9.5)
    fig.suptitle("区画ごとの合計は、200個より少ない所から3倍を超える所まで動く", fontsize=13); fig.tight_layout()
    save(fig, "a2995_counts.png", SRC + "。10区画。縦の細い線は2,000回の平均の幅")

    # 図3：残った片の数ごと
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3)); names = ["1片", "2片", "3片", "4片", "5片以上"]; X = np.arange(5)
    for dx, k, h in ((-.27, 10, ""), (0, 30, "//"), (.27, 60, "xx")):
        r = [z for z in by_left if z["keep_pct"] == k]
        v, e = err(r, "share_of_linked_pct"); axes[0].bar(X + dx, v, .26, yerr=e, color=BLUE, hatch=h, edgecolor="white", error_kw={"ecolor": INK, "elinewidth": 1}, label=f"残る{k}%")
        w, f = err(r, "plots_per_vessel"); axes[1].bar(X + dx, w, .26, yerr=f, color=LIGHT, hatch=h, edgecolor=INK, lw=.7, error_kw={"ecolor": INK, "elinewidth": 1}, label=f"残る{k}%")
        for i in X:
            axes[0].text(i + dx, v[i] + 1.2, t(v[i], 0), ha="center", fontsize=9)
    for ax in axes: ax.set_xticks(X); ax.set_xticklabels(names); ax.set_xlabel("その器で残った片の数"); ax.legend(frameon=False)
    axes[0].set_ylabel("つないだ数のうちの割合（%）"); axes[0].set_ylim(0, 85); axes[0].set_title("何片残った器が多いか", fontsize=12)
    axes[1].axhline(1, color=INK, ls=":", lw=1.2); axes[1].set_ylabel("1個の器が数えられる区画の数"); axes[1].set_ylim(0, 3.4); axes[1].legend(frameon=False, loc="upper left"); axes[1].set_title("1個の器が何区画で数えられるか", fontsize=12)
    fig.suptitle("残る割合が上がると、片の多い器が増えて、またがる区画も増える", fontsize=13); fig.tight_layout()
    save(fig, "a2995_pieces_left.png", SRC + "。散らばる広さ3m・10区画。縦の細い線は2,000回の平均の幅")

    # 図4：端を越えたかけらの置き方
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4), sharey=True); X = np.arange(3)
    for ax, src, tt in ((axes[0], [pick[s, k] for s in SPREADS for k in (10, 30, 60)], "反対側から入れる（主な場）"), (axes[1], res["no_return"], "土地の外でなくなる")):
        for dx, s, h in ((-.27, 1., ""), (0, 3., "//"), (.27, 9., "xx")):
            v, e = err([z for z in src if z["spread_m"] == s], "times")
            ax.bar(X + dx, v, .26, yerr=e, color=LIGHT, hatch=h, edgecolor=INK, lw=.7, error_kw={"ecolor": INK, "elinewidth": 1}, label=f"{int(s)}m")
            for i, z in zip(X, v): ax.text(i + dx, z + .06, t(z), ha="center", fontsize=9)
        ax.axhline(1, color=INK, ls=":", lw=1.2); ax.set_xticks(X); ax.set_xticklabels(["残る10%", "残る30%", "残る60%"]); ax.set_title(tt, fontsize=12); ax.set_ylim(0, 3.7)
    axes[0].set_ylabel("区画ごとの合計÷全体で1回まとめた数（倍）"); axes[0].legend(frameon=False, title="散らばる広さ", loc="upper left")
    fig.suptitle("端を越えたかけらがなくなる置き方でも、よく残った場所ほど倍率は大きい", fontsize=13); fig.tight_layout()
    save(fig, "a2995_edge.png", SRC + "。10区画。点線は1倍。縦の細い線は2,000回の平均の幅")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
