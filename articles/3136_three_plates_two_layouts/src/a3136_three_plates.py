"""3136 3枚の版を0・15・30度に置くのと0・30・60度に置くのとで、場所ごとの濃さの散らばりと、ずれによる塗られる面積の振れは、
どちらがどれだけ小さいのか？（網点の重なり）

3枚とも濃さ40%。四方ごとの塗られる面積の標準偏差（100組）と、3枚目だけを144通りずらしたときの塗られる面積の最大−最小（20組）を比べる。
場面の乱数は使わない。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import common
from common import *

NO = 3136
SRC = "出典：作成者が置いた架空の場（乱数の種 3129）。"
A, B = (0, 15, 30), (0, 30, 60)
OTHER = ((0, 20, 40), (0, 22.5, 45), (0, 15, 45), (0, 15, 75), (0, 25, 60))
NEAR = (58, 59, 61, 62)                   # 0・30度に重ねる3枚目の角度を60度から外す
SIDES = (24, 50, 60, 100)
FINE = tuple(range(12, 101, 2))
FEW = 5                                   # 確かめのずれの振れに使う組の数
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
nm = lambda T: "-".join(f"{t:g}" for t in T)


def painted_shifted(a, turn, phases, r=None):
    """版 a に、角度の差 turn の版をずれ phases ごとに重ねた塗られる面積。まだ塗られていない画素だけを数え足す（1枚ずつ重ねて数えた値と同じ）"""
    r = radius_for() if r is None else r; u0, v0 = (x[~a] for x in common._grid(turn, (0, 0), GAP, SIZE)); n0 = np.count_nonzero(a); lim = np.float32((r / GAP) ** 2); out = []
    for ph in phases:
        u, v = u0 - np.float32(ph[0]), v0 - np.float32(ph[1]); u -= np.rint(u); v -= np.rint(v); u *= u; v *= v; u += v
        out.append(100.0 * float(n0 + np.count_nonzero(u <= lim)) / a.size)
    return out


def swing_of(P, T, r=None, runs=SHIFT_RUNS, tilt=0):
    """3枚目だけを144通りずらしたときの、塗られる面積の最大−最小［組］"""
    out = []
    for k in range(runs):
        a = plate(tilt + T[0], P[k, 0], r) | plate(tilt + T[1], P[k, 1], r); v = painted_shifted(a, tilt + T[2], P[k, 2] + shifts(), r); out.append(max(v) - min(v))
    return out


def spreads(P, T, sides, r=None, tilt=0):
    V = {s: [] for s in sides}; U = []
    for p in P:
        m = plate(tilt + T[0], p[0], r) | plate(tilt + T[1], p[1], r) | plate(tilt + T[2], p[2], r); U.append(painted(m))
        for s in sides: V[s].append(spread(m, s))
    return V, U


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in r] for r in rows])


def main():
    t0 = time.time(); got = rounded(field_check()); P = make_phase()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "product_guess": 100 - 60 ** 3 / 1e4}
    ALL = sorted(set(SIDES + FINE)); K = {T: spreads(P, T, ALL) for T in (A, B)}; W = {T: swing_of(P, T) for T in (A, B)}
    out["main"] = {nm(T): {"spread": {str(s): mean_band(K[T][0][s]) for s in SIDES}, "swing": mean_band(W[T]), "painted": mean_band(K[T][1]), "painted_min_max": [min(K[T][1]), max(K[T][1])]} for T in (A, B)}
    dif = {s: mean_band(np.subtract(K[A][0][s], K[B][0][s])) for s in ALL}
    out["diff_A_minus_B"] = {"spread": {str(s): dif[s] for s in SIDES}, "swing": mean_band(np.subtract(W[A], W[B]))}
    out["fine"] = {str(s): {nm(A): float(np.mean(K[A][0][s])), nm(B): float(np.mean(K[B][0][s])), "diff": dif[s]} for s in FINE}
    out["fine_A_smaller"] = [s for s in FINE if dif[s][2] < 0]; out["fine_band_has_0"] = [s for s in FINE if dif[s][1] <= 0 <= dif[s][2]]
    out["two_plates_30_swing"] = mean_band([np.ptp(painted_shifted(plate(0, P[k, 0]), 30, P[k, 1] + shifts())) for k in range(SHIFT_RUNS)])
    out["other"] = {nm(T): {"spread24": mean_band(spreads(P, T, (24,))[0][24]), "swing": mean_band(swing_of(P, T, runs=FEW))} for T in OTHER}
    out["near60"] = {str(t): mean_band(swing_of(P, (0, 30, t), runs=FEW)) for t in NEAR}; out["near60"]["60"] = mean_band(W[B][:FEW])
    out["density"] = {}; out["tilt"] = {}
    for c in (20, 70): out["density"][str(c)] = {nm(T): {"spread24": mean_band(spreads(P, T, (24,), radius_for(c))[0][24]), "swing": mean_band(swing_of(P, T, radius_for(c), FEW))} for T in (A, B)}
    for q in (-10, 5): out["tilt"][str(int(BASE + q))] = {nm(T): {"spread24": mean_band(spreads(P, T, (24,), tilt=q)[0][24]), "swing": mean_band(swing_of(P, T, runs=FEW, tilt=q))} for T in (A, B)}
    out["remake"] = {}
    for sd in REMAKE:
        p = make_phase(sd); out["remake"][str(sd)] = {nm(T): {"spread24": float(np.mean(spreads(p, T, (24,))[0][24])), "swing": float(np.mean(swing_of(p, T, runs=FEW)))} for T in (A, B)}
    e = lambda t: np.array([np.cos(np.deg2rad(t)), np.sin(np.deg2rad(t))])
    out["arrows"] = {"gap_0_plus_120_minus_60": float(np.hypot(*(e(0) + e(120) - e(60)))), "gap_0_plus_30_minus_15": float(np.hypot(*(e(0) + e(30) - e(15))))}
    side = lambda T: float(min(np.hypot(*sum(e(t + 90 * q) for t, q in zip(T, (i, j, k)))) for i in range(4) for j in range(4) for k in range(4)))
    out["arrows"]["nearest_to_0"] = {nm(T): side(T) for T in (A, B)}      # 3枚の並びの矢印を1本ずつ選んで足したとき、いちばん0に近い長さ
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    M = out["main"]; a, b = nm(A), nm(B)
    wcsv(RES / "two_measures.csv", ["angles_deg", "measure", "mean", "low", "high"], [[k, f"spread_{s}px", *M[k]["spread"][str(s)]] for k in (a, b) for s in SIDES] + [[k, "swing", *M[k]["swing"]] for k in (a, b)])
    wcsv(DATA / "spread_fine_side.csv", ["side_px", "angles_0_15_30", "angles_0_30_60", "difference"], [[s, out["fine"][str(s)][a], out["fine"][str(s)][b], dif[s][0]] for s in FINE])
    wcsv(DATA / "sets_swing.csv", ["set", "angles_0_15_30", "angles_0_30_60"], [[k + 1, x, y] for k, (x, y) in enumerate(zip(W[A], W[B]))])

    # ---- 図1：四方ごとの濃さ ----
    s = lambda x, n=2: f"{round_half_up(x, n):.{n}f}"; ja = {a: "0・15・30度", b: "0・30・60度"}; full = dict(color=PURPLE); hollow = dict(facecolor="white", edgecolor=PURPLE, hatch="///", lw=1.5)
    cm = LinearSegmentedColormap.from_list("p", ["white", PURPLE, "#1f1433"]); fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.5), layout="constrained")
    for ax, T in zip(axes, (A, B)):
        p = P[0]; im = ax.imshow(tiles(plate(T[0], p[0]) | plate(T[1], p[1]) | plate(T[2], p[2]), 24), cmap=cm, vmin=65, vmax=90, interpolation="nearest", extent=(0, 600, 600, 0)); ax.set_xticks((0, 300, 600)); ax.set_yticks((0, 300, 600)); ax.set_xlabel("画素"); ax.set_title(ja[nm(T)], fontsize=12)
    fig.colorbar(im, ax=axes, shrink=.85, label="24画素四方の塗られる面積（%）"); save(fig, f"a{NO}_patch_maps.png", SRC + "1組目の版の置き方。3枚とも濃さ40%", y=-.03)

    # ---- 図2：2つの物差し ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6))
    for ax, get, tt, yl, top in ((axes[0], lambda k: M[k]["spread"]["24"], "場所ごとの散らばり", "24画素四方の標準偏差（ポイント）", 5.2), (axes[1], lambda k: M[k]["swing"], "3枚目をずらしたときの振れ", "塗られる面積の最大−最小（ポイント）", 7)):
        for i, (k, st) in enumerate(((a, full), (b, hollow))): v = get(k); ax.bar(i, v[0], width=.55, label=ja[k], **st); ax.plot([i, i], v[1:], color=INK, lw=1.4); ax.text(i, v[2] + top * .015, s(v[0]), ha="center", fontsize=11.5)
        ax.set_xticks((0, 1)); ax.set_xticklabels((ja[a], ja[b])); ax.set_xlim(-.6, 1.6); ax.set_ylim(0, top); ax.set_title(tt, fontsize=12.5); ax.set_ylabel(yl)
    fig.suptitle("小さい方の置き方は、2つの物差しで入れかわる", fontsize=13); fig.tight_layout(); save(fig, f"a{NO}_two_measures.png", SRC + "左は100組、右は20組の平均。細い縦線は95%の幅")

    # ---- 図3：四方の大きさ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for k, ls in ((a, "-"), (b, "--")): ax.plot(FINE, [out["fine"][str(x)][k] for x in FINE], color=PURPLE, ls=ls, lw=2.1, label=ja[k])
    ax.axvline(24, color=INK, ls=":", lw=1); ax.text(24.8, 8, "24画素（主な測り方）", fontsize=10); ax.set_xlim(10, 101); ax.set_ylim(0, 8.6); ax.set_xticks((12, 24, 36, 48, 60, 72, 84, 96)); ax.set_xlabel("測る四方の1辺（画素）"); ax.set_ylabel("四方ごとの濃さの標準偏差（ポイント）"); ax.legend(frameon=False, fontsize=10.5)
    ax.set_title("散らばりの差は、測る四方の大きさで変わる"); save(fig, f"a{NO}_spread_by_side.png", SRC + "四方を2画素ずつ変えた100組の平均")

    # ---- 図4：並びの向きの矢印 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.3), gridspec_kw=dict(wspace=.02))
    for ax, (u, v, w), tt in ((axes[0], (0, 120, 60), "0・30・60度：足した先が60度の版と重なる"), (axes[1], (0, 30, 15), "0・15・30度：足した先は15度の版と重ならない")):
        def ar(p, q, ls):
            ax.plot(*zip(p, p + .93 * (q - p)), color=BLUE, lw=2.3, ls=ls); ax.annotate("", q, p + .9 * (q - p), arrowprops=dict(arrowstyle="-|>", shrinkA=0, shrinkB=0, mutation_scale=17, color=BLUE, lw=.5))
        o = np.zeros(2); z = e(u) + e(v)
        ar(o, e(u), "-"); ar(e(u), z, "--"); ar(o, e(w), ":"); ax.plot(*z, "o", mfc="none", mec=INK, ms=15, mew=1.6); ax.set_aspect("equal"); ax.set_title(tt, fontsize=11.5); ax.axis("off")
        put = lambda x, y, tx, ha="center": ax.text(x, y, tx, ha=ha, va="center", fontsize=10.5)
        put(.5, -.13, "0度の版の並び")
        if w == 60: put(.88, .5, "30度の版の、もう1つの並び\n（120度の向き）を足す", "left"); put(.16, .5, "60度の版の並び", "right")
        else: put(1.52, .17, "30度の版の並びを足す", "left"); put(.4, .27, "15度の版の並び")
        ax.set_xlim((-.65, 1.95) if w == 60 else (-.1, 2.5)); ax.set_ylim(-.25, 1.05)
    save(fig, f"a{NO}_arrows.png", "矢印の向き＝並びの向き、長さ＝並びの細かさ（どの版も同じ）。丸は、実線と破線の2本を足した先。式で出した図", y=.06)
    print("done", round(time.time() - t0, 1), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
