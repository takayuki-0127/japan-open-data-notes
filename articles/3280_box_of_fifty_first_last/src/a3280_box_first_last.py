"""記事3280：手持ちの箱50個から選び続けるときの、はじめの100本と終わりの100本"""
import csv, json, resource, time
from common import *

SRC = "出典：作成者が置いた架空の穴と軸（乱数の種 3273）"
SEEDS = [327301, 327302, 327303, 327304, 327305]
OUT = {}


def pack(t):
    """値・幅の下・幅の上を並べて残す"""
    return [float(x) for x in t]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        for x in rows:
            w.writerow({k: repr(round(v, 6)) if isinstance(v, float) else v for k, v in x.items()})


def check():
    got = rounded(field_check())
    OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    print("共通の場の確かめ", got == FIELD_EXPECTED, flush=True)


def finish(name, t0):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(OUT, f, ensure_ascii=False, indent=1)
    print("%.0f秒 最大%dMB" % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024))


def remake(rows):
    """作り直しの値と、いちばん小さい値・大きい値"""
    OUT["remake"] = {"runs": rows, "range": {k: [min(x[k] for x in rows), max(x[k] for x in rows)] for k in list(rows[0])[1:]}}


def say(x, nd):
    """図の中の数字（四捨五入）"""
    return "%.*f" % (nd, round_half_up(x, nd))

BOX, SPAN = 50, 100


def sums(G):
    """回ごとの、数・合計・2乗の合計"""
    return np.full(len(G), G.shape[1], float), G.sum(1), (G ** 2).sum(1)


def last_over_first(*x):
    return sd_of(*x[3:]) / sd_of(*x[:3])


def ends(G):
    """はじめの100本・終わりの100本の散らばりと、その倍"""
    a, b = sums(G[:, :SPAN]), sums(G[:, -SPAN:]); return {"first": pack(boot_band(sd_of, *a)), "last": pack(boot_band(sd_of, *b)), "ratio": pack(boot_band(last_over_first, *a, *b))}


def steps(G):
    """100本ごとの散らばり"""
    return [float(G[:, i:i + SPAN].std()) for i in range(0, G.shape[1], SPAN)]


def box_look(rest):
    """終わりに箱に残った穴の散らばりと、±1の外の割合"""
    return {"sd": float(rest.std()), "out_1_pct": float(100 * (np.abs(rest) > 1).mean()), "out_2_pct": float(100 * (np.abs(rest) > 2).mean())}


def main():
    t0 = time.time(); check(); H, A = make_field(); H = np.concatenate([H, more_parts()[0]], 1); G, rest = pick_from_box(H, A, BOX); st = steps(G)
    x, y = G[:, :SPAN], G[:, -SPAN:]; u, v = np.abs(A[:, :SPAN]) > 2, np.abs(A[:, -SPAN:]) > 2
    OUT["main"] = {**ends(G), "by_100": st, "all_1000": float(G.std()), "median_first": float(np.median(np.abs(x))), "median_last": float(np.median(np.abs(y))), "out_1_first_pct": float(100 * (np.abs(x) > 1).mean()), "out_1_last_pct": float(100 * (np.abs(y) > 1).mean()),
                   "shaft_outside2": [float(x[u].std()), float(y[v].std())], "shaft_inside2": [float(x[~u].std()), float(y[~v].std())]}
    OUT["box"] = {"end": box_look(rest), "start": box_look(H[:, :BOX]), "formula_out_1_pct": 200 * (1 - below(1)), "formula_out_2_pct": 200 * (1 - below(2))}
    edges = np.arange(-4, 4.01, .25); h0, h1 = [100 * np.histogram(z, edges)[0] / z.size for z in (H[:, :PARTS], rest)]
    print("主", round(time.time() - t0), flush=True)
    # ---- 軸の散らばり ----
    sh = []
    for q in (1.0, 1.1, 1.2, 1.3, 1.5):
        g, r = (G, rest) if q == SD_SHAFT else pick_from_box(H, A / SD_SHAFT * q, BOX); e = ends(g); sh.append({"sd_shaft": q, "first": e["first"][0], "last": e["last"][0], "ratio": e["ratio"][0], "low": e["ratio"][1], "high": e["ratio"][2], "box_sd": float(r.std()), "box_out_1_pct": float(100 * (np.abs(r) > 1).mean())})
        if q == 1.0: h2 = 100 * np.histogram(r, edges)[0] / r.size
    OUT["by_shaft_sd"] = sh; write_csv(RES / "by_shaft_sd.csv", sh); write_csv(DATA / "holes_in_box.csv", [{"from": float(edges[i]), "all_holes_pct": float(h0[i]), "box_end_pct": float(h1[i]), "box_end_shaft_1.0_pct": float(h2[i])} for i in range(len(h0))])
    # ---- 箱の大きさ ----
    bx, S = [], {}
    for b in (10, 20, 50, 100):
        g, r = (G, rest) if b == BOX else pick_from_box(H, A, b); e = ends(g); S[b] = steps(g); bx.append({"box": b, "first": e["first"][0], "last": e["last"][0], "ratio": e["ratio"][0], "low": e["ratio"][1], "high": e["ratio"][2], "box_sd": float(r.std())})
    OUT["by_box"] = bx; write_csv(RES / "by_box.csv", bx); write_csv(DATA / "by_100_shafts.csv", [{"from": 1 + SPAN * i, "to": SPAN * (i + 1), **{"box_%d" % b: S[b][i] for b in S}} for i in range(10)])
    print("箱の大きさ", round(time.time() - t0), flush=True)
    # ---- 5,000本まで続ける（800続き） ----
    n = 5000; Hx, Ax = H[:, :PARTS].reshape(-1, n), A.reshape(-1, n); g, r = pick_from_box(np.concatenate([Hx, H[:len(Hx), PARTS:]], 1), Ax, BOX); L = steps(g); OUT["long_5000"] = {"runs": len(Hx), "by_100": L, **ends(g), "box_sd": float(r.std())}; del Hx, Ax, g
    re = []
    for s in SEEDS:
        H, A = make_field(s); H = np.concatenate([H, more_parts(s)[0]], 1); g, r = pick_from_box(H, A, BOX); q = steps(g); re.append({"seed": s, "first": q[0], "last": q[-1], "ratio": q[-1] / q[0], "box_sd": float(r.std())})
    remake(re); m = OUT["main"]
    # ---- 図1：100本ごと ----
    fig, ax = plt.subplots(figsize=(8.8, 4.9)); X = np.arange(10); b = ax.bar(X, st, .66, color=GREEN)
    for i, z in enumerate(st): ax.text(i, z + .012, say(z, 3), ha="center", fontsize=9.5)
    for i, k in ((0, "first"), (9, "last")): ax.errorbar(i, m[k][0], yerr=[[m[k][0] - m[k][1]], [m[k][2] - m[k][0]]], ecolor=INK, elinewidth=1, capsize=3)
    ax.axhline(m["all_1000"], color=INK, ls=":", lw=1.2, label="1,000本全部の散らばり（%s）" % say(m["all_1000"], 3)); ax.set_xticks(X, ["%d〜\n%s" % (100 * i + 1, format(100 * i + 100, ",")) for i in X], fontsize=9)
    ax.set(ylim=(0, .72), xlabel="組んだ順（本目）", ylabel="すき間の散らばり（目盛り）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("はじめの100本の散らばりは、続けたときより小さい"); save(fig, "a3280_by_100.png", SRC + "。手持ちの箱50個、軸の散らばり1.3。4,000回をまとめた標準偏差")
    # ---- 図2：箱に残った穴 ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for z, h, tt, d in ((ax[0], h1, "軸の散らばり1.3（主な場）", OUT["box"]["end"]["sd"]), (ax[1], h2, "軸の散らばり1.0", sh[0]["box_sd"])):
        z.bar(edges[:-1] + .125, h, .25, color="w", edgecolor=GREEN, lw=1.3, label="終わりに箱に残った穴"); z.plot(edges[:-1] + .125, h0, color=INK, lw=1.6, label="もとの穴"); z.set(xlabel="穴の寸法（基準との差、目盛り）", xlim=(-4, 4)); z.set_title("%s：残った穴の散らばり%s" % (tt, say(d, 2)), fontsize=11.5)
    ax[0].set(ylabel="割合（%、0.25刻み）", ylim=(0, max(h1.max(), h0.max()) * 1.25)); ax[0].legend(frameon=False, fontsize=9.5, loc="upper left"); fig.tight_layout(); save(fig, "a3280_box_at_end.png", SRC + "。1,000本を組んだ後に箱に残った49個、4,000回分。もとの穴の散らばりは1")
    # ---- 図3：箱の大きさ ----
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    for k, ls, mk in ((10, ":", "s"), (20, "-.", "^"), (50, "-", "o"), (100, "--", "D")): ax.plot(X, S[k], color=GREEN, ls=ls, marker=mk, ms=6, lw=1.8, label="箱%d個（はじめと終わりで%s倍）" % (k, say(next(r["ratio"] for r in bx if r["box"] == k), 2)))
    ax.set_xticks(X, ["%d〜\n%s" % (100 * i + 1, format(100 * i + 100, ",")) for i in X], fontsize=9); ax.set(ylim=(0, .8), xlabel="組んだ順（本目）", ylabel="すき間の散らばり（目盛り）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("箱が大きいほど、はじめと終わりの差が開く（軸の散らばり1.3）"); save(fig, "a3280_by_box.png", SRC + "。軸の散らばり1.3。4,000回をまとめた標準偏差")
    finish("a3280_main.json", t0)


if __name__ == "__main__":
    main()
