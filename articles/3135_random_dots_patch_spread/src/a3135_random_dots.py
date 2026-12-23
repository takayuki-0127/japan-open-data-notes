"""3135 同じ数・同じ大きさの点をでたらめに置くと、等しい間隔に置いた版より、60画素四方ごとの濃さの散らばりは何倍になり、
版の傾きを変えてもその倍率は同じなのか？（網点の重なり）

でたらめな2,500個の点の版と、傾きを変えた等しい間隔の版で、四方ごとの塗られる面積の標準偏差を100組で比べる。
確かめの置き方（四方に25個ずつ、等しい間隔から1つずつずらす）だけ、場面の乱数（種 3135）を使う。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from common import *

NO = 3135
SRC = "出典：作成者が置いた架空の場（乱数の種 3129）。"
SIDES = (24, 50, 60, 100)
TILTS = (0, 3, 5, 10, 15, 20, 22.5, 30, 45)     # 等しい間隔の版の傾き（画素の並びから、度）
REMAKE = [FIELD_SEED * 100 + k for k in range(1, 6)]
JITTER = (1.0, 2.0, 3.0)


def measure(masks, sides=SIDES):
    """版の列 → 四方ごとの散らばり・塗られる面積・60画素四方の10%点と90%点"""
    S = {s: [] for s in sides}; A, Q = [], []
    for m in masks:
        for s in sides: S[s].append(spread(m, s))
        A.append(painted(m)); t = tiles(m, 60); Q.append((q_inv(t, .1), q_inv(t, .9)))
    return S, A, np.mean(Q, 0).tolist()


def summ(x): return {"spread": {str(s): mean_band(v) for s, v in x[0].items()}, "painted": mean_band(x[1]), "q10_q90_60": x[2]}


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in r] for r in rows])


def main():
    t0 = time.time(); got = rounded(field_check()); P, D = make_phase(), make_dots(); ratio = lambda a, b: a / b
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    R = measure(plate_random(d[:DOTS]) for d in D); out["random"] = summ(R); out["random_formula_painted"] = float(100 * (1 - (1 - .4 / DOTS) ** DOTS))
    out["even"], out["ratio"], out["diff"], out["even_max_spread60"] = {}, {}, {}, {}; E = {}
    for t in TILTS:
        e = E[t] = measure(plate(t - BASE, p[0]) for p in P); k = f"{t:g}"; out["even"][k] = summ(e); out["even_max_spread60"][k] = float(max(e[0][60]))
        out["diff"][k] = {str(s): mean_band(np.subtract(R[0][s], e[0][s])) for s in SIDES}
        if t: out["ratio"][k] = {str(s): boot_band(ratio, R[0][s], e[0][s]) for s in SIDES}
    c = [v["60"][0] for v in out["ratio"].values()]; d = [v["60"][0] for k, v in out["diff"].items() if k != "0"]
    out["range_over_tilts"] = {"ratio": [min(c), max(c)], "diff": [min(d), max(d)], "ratio_max_over_min": max(c) / min(c), "diff_max_over_min": max(d) / min(d)}
    n = int(round(-np.log(.6) / .4 * DOTS)); out["same_area"] = {"dots": n, **summ(measure(plate_random(x[:n]) for x in D))}
    g = np.random.default_rng([NO, 0]); cell = np.repeat(np.stack(np.meshgrid(np.arange(10), np.arange(10)), -1).reshape(-1, 2), 25, 0) * 60
    out["25_per_patch"] = summ(measure(plate_random(cell + 60 * g.random((DOTS, 2))) for _ in range(RUNS)))
    base = np.stack(np.meshgrid(np.arange(50), np.arange(50)), -1).reshape(-1, 2) * 12. + 6; out["jitter"] = {}
    for w in JITTER: out["jitter"][f"{w:g}"] = summ(measure(plate_random((base + w * g.standard_normal((DOTS, 2))) % SIZE) for _ in range(RUNS)))
    out["remake"] = {}
    for sd in REMAKE:
        p, x = make_phase(sd), make_dots(sd); a = measure((plate_random(q[:DOTS]) for q in x), (60,)); v = {"random": float(np.mean(a[0][60]))}
        for t in (5, 10):
            e = measure((plate(t - BASE, q[0]) for q in p), (60,)); v[f"even{t}"] = float(np.mean(e[0][60])); v[f"ratio{t}"] = v["random"] / v[f"even{t}"]; v[f"diff{t}"] = v["random"] - v[f"even{t}"]
        out["remake"][str(sd)] = v
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_tilt.csv", ["tilt_deg", "even_spread60", "random_spread60", "ratio", "difference"], [[k, v["spread"]["60"][0], out["random"]["spread"]["60"][0], out["ratio"][k]["60"][0] if k != "0" else "", out["diff"][k]["60"][0]] for k, v in out["even"].items()])
    wcsv(DATA / "sets_spread60.csv", ["set", "random"] + [f"even_tilt{t:g}" for t in TILTS], [[i + 1, R[0][60][i]] + [E[t][0][60][i] for t in TILTS] for i in range(RUNS)])

    # ---- 図1：版の見本（300×300画素を、1画素が図の2点になるように描く） ----
    W, H = 1290, 690; fig = plt.figure(figsize=(W / 150, H / 150)); s = lambda x, n=2: f"{round_half_up(x, n):.{n}f}"
    for i, (m, col, nm) in enumerate(((plate(0, P[0, 0]), BLUE, "等しい間隔（傾き10度）"), (plate_random(D[0, :DOTS]), GREEN, "でたらめ"))):
        ax = fig.add_axes([(15 + i * 645) / W, 30 / H, 600 / W, 600 / H]); ax.imshow(m[:300, :300], cmap=ListedColormap(["white", col]), vmin=0, vmax=1, interpolation="nearest", extent=(0, 300, 300, 0)); ax.set_xticks(range(0, 301, 60)); ax.set_yticks(range(0, 301, 60)); ax.tick_params(length=0, labelbottom=False, labelleft=False); ax.grid(color=GRAY, lw=.8); ax.spines[["top", "right"]].set_visible(True); ax.set_title(nm, fontsize=12)
    save(fig, f"a{NO}_two_layouts.png", SRC + "1組目の版の一部（300×300画素）。灰色の線は60画素四方の境", y=.02)

    # ---- 図2：傾きごとの倍率と差 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7)); K = [k for k in out["ratio"]]
    for ax, key, yl, tt, top, nd in ((axes[0], "ratio", "でたらめ÷等しい間隔（倍）", "倍率：比べる版の傾きで大きく動く", 41, 1), (axes[1], "diff", "でたらめ−等しい間隔（ポイント）", "差：どの傾きでもほぼ同じ", 6.6, 2)):
        for i, k in enumerate(K):
            b = out[key][k]["60"]; ax.bar(i, b[0], width=.66, color=GREEN); ax.plot([i, i], b[1:], color=INK, lw=1.4); ax.text(i, b[2] + top * .012, s(b[0], nd), ha="center", fontsize=10)
        ax.set_xticks(range(len(K))); ax.set_xticklabels([f"{k}度" for k in K], fontsize=9.5); ax.set_ylim(0, top); ax.set_xlabel("比べる等しい間隔の版の傾き"); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12.5)
    fig.tight_layout(); save(fig, f"a{NO}_ratio_and_diff.png", SRC + "60画素四方の散らばり、100組。細い縦線は95%の幅", y=-.02)

    # ---- 図3：置き方ごとの散らばり ----
    J = out["jitter"]; rows = [("等しい間隔（傾き10度）", out["even"]["10"], BLUE)] + [(f"等しい間隔から{w}画素ずらす", J[w], GREEN) for w in J] + [("60画素四方に25個ずつ", out["25_per_patch"], GREEN), ("でたらめ（主）", out["random"], GREEN), (f"でたらめ（{n:,}個）", out["same_area"], GREEN)]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, (nm, v, col) in enumerate(rows):
        y = len(rows) - 1 - i; b = v["spread"]["60"]; ax.barh(y, b[0], height=.62, color=col, label={0: "等しい間隔の版", 1: "点の場所を1つずつばらつかせた版"}.get(i)); ax.plot(b[1:], [y, y], color=INK, lw=1.4); ax.text(b[2] + .07, y, s(b[0]), va="center", fontsize=10.5)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1]); ax.set_xlim(0, 6.3); ax.set_xlabel("60画素四方ごとの濃さの標準偏差（ポイント）"); ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title("四方に入る点の数をそろえると、散らばりは大きく減る"); save(fig, f"a{NO}_by_layout.png", SRC + "100組の平均、細い横線は95%の幅。ずらす大きさは縦横それぞれの標準偏差", y=-.03)
    print("done", round(time.time() - t0, 1), out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
