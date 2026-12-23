"""3134 角度の差が5度・15度・30度の2枚で、24画素四方ごとに測った濃さの散らばりは、それぞれ何ポイントなのか？（網点の重なり）

2枚の版を重ね、四方ごとの塗られる面積の標準偏差を1組ごとに出し、100組で平均する。
四方の大きさ・角度の差・1枚目の傾き・濃さを変えた値も並べる。場面の乱数は使わない。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from common import *

NO = 3134
SRC = "出典：作成者が置いた架空の場（乱数の種 3129）。"
SIDES = (12, 24, 36, 48, 50, 60, 100)
FINE = tuple(range(12, 101, 2))           # 四方の大きさを2画素ずつ変える確かめ
TURNS = (0, 5, 10, 15, 20, 30, 45)
MAIN = (5, 15, 30)
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]


def count(P, turns, sides, r=None, tilt=0):
    """［組］ごとの散らばり {角度の差（one は1枚だけ）: {四方: 値の列}} と、24画素四方の10%点・90%点・全体の塗られる面積"""
    V = {k: {s: [] for s in sides} for k in ("one",) + tuple(turns)}; Q = {k: [] for k in V}
    for p in P:
        a = plate(tilt, p[0], r)
        for k in V:
            m = a if k == "one" else a | plate(tilt + k, p[1], r); t = tiles(m, 24)
            for s in sides: V[k][s].append(spread(m, s))
            Q[k].append((q_inv(t, .1), q_inv(t, .9), painted(m)))
    return V, {k: np.mean(q, 0).tolist() for k, q in Q.items()}


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in r] for r in rows])


def main():
    t0 = time.time(); got = rounded(field_check()); P = make_phase(); ratio = lambda a, b: a / b
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    V, Q = count(P, TURNS, sorted(set(SIDES + FINE)))
    out["spread"] = {str(k): {str(s): mean_band(v[s]) for s in SIDES} for k, v in V.items()}
    out["fine"] = {str(k): {str(s): float(np.mean(v[s])) for s in FINE} for k, v in V.items()}
    out["tiles24"] = {str(k): dict(zip(("q10", "q90", "painted"), q)) for k, q in Q.items()}
    out["ratio_5_over_30"] = {str(s): boot_band(ratio, V[5][s], V[30][s]) for s in SIDES}
    out["diff"] = {f"{a}-{b}": {str(s): mean_band(np.subtract(V[a][s], V[b][s])) for s in sorted(set(SIDES + FINE))} for a, b in ((5, 15), (15, 30), (30, 45), (20, 15), (30, 20))}
    out["fine_15_below_30"] = [s for s in FINE if out["diff"]["15-30"][str(s)][2] < 0]
    out["fine_15_30_band_has_0"] = [s for s in FINE if out["diff"]["15-30"][str(s)][1] <= 0 <= out["diff"]["15-30"][str(s)][2]]
    out["fine_5_largest"] = all(np.mean(V[5][s]) > max(np.mean(V[15][s]), np.mean(V[30][s])) for s in FINE)
    out["stripe_gap"] = {str(t): float(stripe_gap(t)) for t in TURNS if t}
    out["tilt"] = {}; out["density"] = {}
    for q in (-10, -5, 0, 5, 10):
        v = count(P, MAIN, (24,), tilt=q)[0] if q else V; out["tilt"][str(int(BASE + q))] = {str(k): mean_band(v[k][24]) for k in ("one",) + MAIN}
    for c in (20, 40, 70):
        v = count(P, MAIN, (24,), radius_for(c))[0] if c != 40 else V; out["density"][str(c)] = {str(k): mean_band(v[k][24]) for k in ("one",) + MAIN}
    out["remake"] = {}
    for sd in REMAKE:
        v = count(make_phase(sd), MAIN, (24, 50))[0]; out["remake"][str(sd)] = {str(k): {str(s): float(np.mean(v[k][s])) for s in (24, 50)} for k in MAIN}
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "spread_by_side.csv", ["plates_or_turn_deg", "side_px", "mean", "low", "high"], [[k, s, *out["spread"][k][s]] for k in out["spread"] for s in out["spread"][k]])
    wcsv(DATA / "spread_fine_side.csv", ["side_px", "one_plate", "turn5", "turn15", "turn30"], [[s] + [out["fine"][k][str(s)] for k in ("one", "5", "15", "30")] for s in FINE])

    # ---- 図1：四方ごとの濃さ ----
    cm = LinearSegmentedColormap.from_list("o", ["white", ORANGE, "#5a1f08"]); s = lambda x, n=2: f"{round_half_up(x, n):.{n}f}"
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.9), layout="constrained")
    for ax, t in zip(axes, MAIN):
        im = ax.imshow(tiles(plate(0, P[0, 0]) | plate(t, P[0, 1]), 24), cmap=cm, vmin=45, vmax=82, interpolation="nearest", extent=(0, 600, 600, 0)); ax.set_xticks((0, 300, 600)); ax.set_yticks((0, 300, 600)); ax.set_title(f"角度の差 {t}度", fontsize=12); ax.set_xlabel("画素")
    fig.colorbar(im, ax=axes, shrink=.85, label="24画素四方の塗られる面積（%）"); fig.suptitle("5度では大きな縞が四方ごとの濃さに出て、30度では差が小さい", fontsize=13)
    save(fig, f"a{NO}_patch_maps.png", SRC + "1組目の版の置き方。2枚とも濃さ40%", y=-.03)

    # ---- 図2：24画素四方の散らばり ----
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); K = ("one", "5", "10", "15", "20", "30", "45")
    for i, k in enumerate(K):
        b = out["spread"][k]["24"]; ax.bar(i, b[0], width=.62, color=BLUE if k == "one" else ORANGE, label={"one": "1枚だけ", "5": "2枚を重ねた版"}.get(k)); ax.plot([i, i], b[1:], color=INK, lw=1.4); ax.text(i, b[2] + .12, s(b[0]), ha="center", fontsize=11)
    ax.set_xticks(range(len(K))); ax.set_xticklabels(["1枚だけ"] + [f"{k}度" for k in K[1:]]); ax.set_xlabel("2枚の版の角度の差"); ax.set_ylabel("四方ごとの濃さの標準偏差（ポイント）"); ax.set_ylim(0, 8.6); ax.legend(frameon=False, fontsize=10.5)
    ax.set_title("24画素四方で測った散らばり（45度は30度より大きい）"); save(fig, f"a{NO}_spread_24px.png", SRC + "100組の平均、細い縦線は95%の幅")

    # ---- 図3：四方の大きさ ----
    fig, ax = plt.subplots(figsize=(8.6, 5))
    for k, c, ls, nm in (("5", ORANGE, "-", "2枚・5度"), ("15", ORANGE, "--", "2枚・15度"), ("30", ORANGE, ":", "2枚・30度"), ("one", BLUE, "-", "1枚だけ")): ax.plot(FINE, [out["fine"][k][str(x)] for x in FINE], color=c, ls=ls, lw=2.1, label=nm)
    ax.axvline(24, color=INK, ls=":", lw=1); ax.text(24.8, 10.4, "24画素（主な測り方）", fontsize=10)
    ax.set_xlim(10, 101); ax.set_ylim(0, 11.2); ax.set_xticks((12, 24, 36, 48, 60, 72, 84, 96)); ax.set_xlabel("測る四方の1辺（画素）"); ax.set_ylabel("四方ごとの濃さの標準偏差（ポイント）"); ax.legend(frameon=False, fontsize=10.5, loc="upper right")
    ax.set_title("測る四方の大きさで、散らばりの値も開き方も変わる"); save(fig, f"a{NO}_spread_by_side.png", SRC + "四方を2画素ずつ変えた100組の平均")
    print("done", round(time.time() - t0, 1), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
