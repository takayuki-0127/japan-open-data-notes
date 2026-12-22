"""3028 基準のもとになった木が20本の年代と3本の年代で、80年分の木の当たる割合は何ポイント違うか（年輪の照合）

共通の場（場の種3021）の共通の増え減りから、基準を木の平均で作る（前の200年は20本、後の200年は3本）。
80年分の木を前・後に置き、どちらも400年全部の321か所で照らす。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

ART = 3028
SRC = "出典：作成者が置いた架空のデータ（記事3028）。"
REMAKE = [302101, 302102, 302103]        # 場を作り直す確かめの種


def pct(x):
    """割合（%）の平均・幅の下・幅の上"""
    return list(mean_band(np.asarray(x, dtype=float) * 100))


def dif(x, y):
    """同じ回の中で引いた差（ポイント）の平均・幅の下・幅の上"""
    return pct(np.asarray(x, float) - np.asarray(y, float))


def avg(x):
    return list(mean_band(x))


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def whisker(ax, x, m):
    """幅［　］を細い線で描く"""
    ax.plot([x, x], [m[1], m[2]], color=INK, lw=1, zorder=5)


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field(f):
    """共通の場の確かめの値と照らす"""
    raw = field_check(f); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def hits(x, s, ref):
    """いちばん高い位置が本当の位置とちょうど同じか"""
    return corr_all(x, ref).argmax(1) == s


def dump(out):
    with open(RES / f"a{ART}_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


N, HALF = 80, 200                        # 照らす木の年数、20本の年代の長さ


def build(f, ks, share, seed):
    """基準 k 本の木の平均。k 本目までの木は、どの本数でも同じ木を使う"""
    g = f["g"][:, :BASE]; tot = np.zeros(g.shape, np.float32); r = np.random.default_rng(seed); o = {}
    for i in range(1, max(ks) + 1):
        tot += r.standard_normal(g.shape, dtype=np.float32)
        if i in ks:
            o[i] = share * g + np.sqrt(1 - share ** 2) * tot / i
    return o


def formula(k):
    """基準と照らす木の相関（式）"""
    v = SHARE ** 2
    return float(SHARE * np.sqrt(k * v / (k * v + 1 - v)))


def two_ages(f, B):
    """前の200年は20本、後の200年は3本の平均。木を前・後に置いて、400年全部で照らす"""
    mix = np.concatenate([B[20][:, :HALF], B[3][:, HALF:]], 1); early = np.floor(f["u"] * (HALF - N + 1)).astype(int); r = {}
    for k, s in ((20, early), (3, early + HALF)):
        x, _ = tree(f, N, start=s); c = corr_all(x, mix); r[k] = (c.argmax(1), s, c)
    return mix, r


def main():
    t0 = time.time(); f = make_field(); out = {"field_check": check_field(f)}; ks = (1, 3, 5, 10, 20, 40)
    B = build(f, ks, SHARE, [ART, 0]); mix, r2 = two_ages(f, B); rr = np.arange(RUNS); m = {}; zone_all = np.array([HALF - N + 1, N - 1, HALF - N + 1])
    for k, (p, s, c) in r2.items():
        miss = p != s; q = p[miss]; z = [pct(q <= HALF - N), pct((q > HALF - N) & (q < HALF)), pct(q >= HALF)]; d = c.copy(); d[rr, s] = -9
        m[str(k)] = {"hit": pct(~miss), "missed": int(miss.sum()), "missed_zone_20_across_3": z, "corr_true": avg(c[rr, s]), "corr_formula": formula(k), "corr_best_other": avg(d.max(1)),
                     "missed_distance_median": int(q_inv(np.abs(p - s)[miss], .5))}
    h20, h3 = r2[20][0] == r2[20][1], r2[3][0] == r2[3][1]
    out["main"] = {"by_age": m, "diff": dif(h20, h3), "places": int(r2[20][2].shape[1]), "zone_places": [int(v) for v in zone_all], "zone_places_pct": [float(v) for v in zone_all / 321 * 100]}
    print("主", round(time.time() - t0, 1), flush=True)
    x, s = tree(f, N); out["same_count_400"] = [{"trees": k, "hit": pct(hits(x, s, B[k])), "corr_formula": formula(k)} for k in ks]
    out["base_is_common"] = pct(hits(x, s, f["g"][:, :BASE])); print("本数", round(time.time() - t0, 1), flush=True)
    B6 = build(f, (3, 20), .6, [ART, 1]); out["share06"] = []
    for n in (80, 50):
        x, s = tree(f, n, .6); a, b = hits(x, s, B6[20]), hits(x, s, B6[3]); out["share06"].append({"years": n, "hit_20": pct(a), "hit_3": pct(b), "diff": dif(a, b)})
    # 1回だけの例：20本の年代では当たり、3本の年代では外れた最初の回
    i = int(np.flatnonzero(h20 & ~h3)[0]); ex = {k: (r2[k][2][i], int(r2[k][1][i]), int(r2[k][0][i])) for k in (20, 3)}
    out["example"] = {"run": i + 1, **{str(k): {"true": e[1] + 1, "chosen": e[2] + 1, "corr_true": float(e[0][e[1]]), "corr_chosen": float(e[0][e[2]])} for k, e in ex.items()}}
    # 場の作り直し
    out["remake"] = []
    for sd in REMAKE:
        g = make_field(sd); _, q = two_ages(g, build(g, (3, 20), SHARE, [sd + 8, 0])); a, b = (q[k][0] == q[k][1] for k in (20, 3))
        out["remake"].append({"seed": sd, "hit_20": pct(a)[0], "hit_3": pct(b)[0], "diff": dif(a, b)[0]}); print(out["remake"][-1], round(time.time() - t0, 1), flush=True)
    dump(out)
    write_csv(RES / "by_trees.csv", [{"trees": q["trees"], "hit": q["hit"][0], "hit_lo": q["hit"][1], "hit_hi": q["hit"][2], "corr_formula": q["corr_formula"]} for q in out["same_count_400"]])
    write_csv(DATA / "example_corr.csv", [{"place": j + 1, "corr_tree_in_20": float(ex[20][0][j]), "corr_tree_in_3": float(ex[3][0][j])} for j in range(321)])
    draw(out, ex); print("秒", round(time.time() - t0, 1))


def draw(out, ex):
    m = out["main"]["by_age"]
    # 図1：2つの年代の当たる割合
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    it = [("20本の年代", m["20"]["hit"], None), ("3本の年代", m["3"]["hit"], "///")]
    for i, (nm, h, ha) in enumerate(it):
        ax.bar(i, h[0], .5, color="white" if ha else BLUE, edgecolor=BLUE, hatch=ha, label=nm + "に置いた木"); whisker(ax, i, h); ax.text(i, h[2] + 1.2, num(h[0]) + "%", ha="center")
    c = out["base_is_common"][0]; ax.axhline(c, color=INK, ls=":", lw=1, label=f"共通の増え減りそのものを基準にした値（{num(c)}%）")
    ax.set_xticks([0, 1]); ax.set_xticklabels([i[0] for i in it]); ax.set_xlim(-.7, 1.7); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("正しい位置を選べた割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("同じ基準の中でも、もとの木が少ない年代は当たりにくい")
    save(fig, f"a{ART}_two_ages.png", SRC + "80年分、共有の強さ0.4、10,000回。縦の細い線は平均の幅", y=-.02)
    # 図2：本数を変える
    q = out["same_count_400"]; fig, ax = plt.subplots(figsize=(8, 4.6)); ax.plot([v["trees"] for v in q], [v["hit"][0] for v in q], color=BLUE, marker="o", label="400年ずっと同じ本数の平均を基準にする")
    for v in q:
        whisker(ax, v["trees"], v["hit"]); ax.text(v["trees"] + .6, v["hit"][0] - 2, num(v["hit"][0]) + "%", fontsize=9, va="top")
    ax.axhline(c, color=INK, ls=":", lw=1, label=f"共通の増え減りそのもの（{num(c)}%）"); ax.set_xticks([1, 3, 5, 10, 20, 40]); ax.set_xlim(0, 44); ax.set_ylim(0, 100)
    ax.set_xlabel("基準のもとになった木の数（本）"); ax.set_ylabel("正しい位置を選べた割合（%）"); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("木を足すほど当たりは増えるが、40本でも上の点線に届かない")
    save(fig, f"a{ART}_by_trees.png", SRC + "80年分、共有の強さ0.4、10,000回", y=-.03)
    # 図3：1回だけの例
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, sharey=True)
    for ax, k in zip(axes, (20, 3)):
        c_, t, p = ex[k]; ax.plot(np.arange(1, 322), c_, color=GRAY, lw=1, label="全部の位置の相関"); ax.axvline(HALF + 1, color=INK, ls=":", lw=1)
        ax.plot(t + 1, c_[t], "o", color=BLUE, ms=9, label="本当の位置")
        if p != t:
            ax.plot(p + 1, c_[p], "X", color=ORANGE, ms=9, label="選んだ位置（外れ）")
        ax.set_title(f"{k}本の年代に置いた木：" + ("本当の位置を選んだ" if p == t else "ほかの位置を選んだ"), fontsize=11); ax.set_ylabel("相関")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1, 1))
    lo = min(e[0].min() for e in ex.values()); hi = max(e[0].max() for e in ex.values()); axes[0].set_ylim(lo - .05, hi + .1)
    axes[1].set_xlabel("木の1番目の輪を置く位置（基準の1番目の年から数える。点線は3本の年代の始まり）"); fig.suptitle("1回だけの例：80年分を321か所で照らす", y=.98); fig.tight_layout()
    save(fig, f"a{ART}_example.png", SRC + "共有の強さ0.4", y=-.01)


if __name__ == "__main__":
    main()
