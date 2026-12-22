"""2987 大きい器ほど多くに割れるとき、かけらの数で出した大・中・小の割合は本当の割合から何ポイントずれ、いちばん多い大きさは入れかわるのか？（かけらの数）

共通の場（場の種2985、器200個＝小100・中60・大40、2,000回）。残ったかけらを器の大きさごとに数えて割合を出し、本当の50・30・20%と比べる。
ずれの平均は置いた片の数の式で決まる。1回ごとに、いちばん多く見える大きさがどれだけ入れかわるかを数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2987
SRC = "出典：作成者が置いた架空のデータ（記事2987、乱数の種 2985）"
REMAKE = tuple(NO * 100 + i for i in range(1, 6))      # 場を作り直す確かめの種
KN = ("small", "mid", "large")
WAYS = ("かけらの数", "つないだ数", "底の数", "ふちの長さの合計")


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
    """棒や点に付ける幅（平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=1):
    return f"{round_half_up(abs(x), nd):.{nd}f}"


def sg(x, nd=1):
    """符号つきの文字"""
    return ("+" if x > 0 else "−") + t(x, nd)


EB = {"ecolor": INK, "elinewidth": 1.1, "capsize": 2.5}


def shares(F, k, way):
    """数え方ごとの、小・中・大の割合（%）［回×3］"""
    x = {"かけらの数": lambda: k.sum(2), "つないだ数": lambda: k.any(2), "底の数": lambda: k[:, :, 0], "ふちの長さの合計": lambda: (F["rim"] * k).sum(2)}[way]()
    s = np.stack([x[:, F["kind"] == j].sum(1) for j in range(3)], 1).astype(float); return 100 * s / s.sum(1, keepdims=True)


def row(F, p, way, name, counts=COUNTS, n_lo=N_LO, n_hi=N_HI):
    s = shares(F, keep_even(F, p), way); true = 100 * np.array(counts) / sum(counts); top = s.max(1, keepdims=True); one = (s == top).sum(1) == 1
    m = np.array(counts) * (np.array(n_lo) + np.array(n_hi)) / 2; r = {"name": name, "way": way, "keep_pct": round(100 * p)}
    for j, k in enumerate(KN):
        r["true_" + k] = float(true[j]); r["share_" + k] = m3(s[:, j]); r["diff_" + k] = m3(s[:, j] - true[j]); r["swing_" + k] = swing(s[:, j])
        r["formula_" + k] = float(100 * m[j] / m.sum()) if way == "かけらの数" else ""
        r["top_" + k] = m3(100. * ((s[:, j] == top[:, 0]) & one))
    r["top_tie"] = m3(100. * ~one); r["large_over_small"] = m3(100. * (s[:, 2] > s[:, 0])); return r


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); res["main"] = [row(F, p, w, "主な場") for w in WAYS for p in KEEPS]
    m = np.array([F["n"][:, F["kind"] == j].mean() for j in range(3)]) * COUNTS; res["share_before_loss_pct"] = [float(v) for v in 100 * m / m.sum()]; del F
    sets = [r for r in res["main"] if r["way"] == "かけらの数" and r["keep_pct"] == 30]
    for name, kw in (("どの器も6〜8片", dict(n_lo=(6,) * 3, n_hi=(8,) * 3)), ("差を小さく（小4〜6・中5〜7・大6〜8片）", dict(n_lo=(4, 5, 6), n_hi=(6, 7, 8))),
                     ("差を大きく（大だけ12〜20片）", dict(n_lo=(3, 5, 12), n_hi=(6, 10, 20))), ("器の数 7:2:1", dict(counts=(140, 40, 20)))):
        G = make_field(**kw); sets.append(row(G, .3, "かけらの数", name, **kw)); del G
    res["settings"] = sets
    # 大の片の数だけを動かす（幅は±3片のまま）
    res["large_sweep"] = []
    for c in range(8, 16):
        kw = dict(n_lo=(3, 5, c - 3), n_hi=(6, 10, c + 3)); G = make_field(**kw); res["large_sweep"].append({"large_mean_pieces": c, **row(G, .3, "かけらの数", "大の片の数を動かす", **kw)}); del G
    res["remake"] = []
    for sd in REMAKE:
        G = make_field(sd); r = row(G, .3, "かけらの数", "作り直し"); del G
        res["remake"].append({"seed": sd, **{k: r[k] for k in ("diff_small", "diff_mid", "diff_large", "top_small", "top_mid", "top_large", "top_tie")}})

    json.dump(res, open(RES / "a2987_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_way.csv", res["main"]); write_csv(RES / "settings.csv", sets); write_csv(RES / "remake.csv", res["remake"]); write_csv(DATA / "large_sweep.csv", res["large_sweep"])

    x = np.arange(3); A = next(r for r in sets if r["name"] == "主な場")
    # 図1：本当の割合とかけらの割合
    fig, ax = plt.subplots(figsize=(8, 4.5)); y, e = err([{"v": A["share_" + k]} for k in KN], "v"); tr = [A["true_" + k] for k in KN]
    ax.bar(x - .19, tr, color=GRAY, width=.36, label="本当の割合（器の数）"); ax.bar(x + .19, y, yerr=e, color=PURPLE, width=.36, error_kw=EB, label="かけらの数で出した割合")
    for i in x: ax.text(i - .19, tr[i] + 1, t(tr[i], 0) + "%", ha="center", fontsize=10); ax.text(i + .19, y[i] + 1, t(y[i]) + f"%\n（{sg(y[i] - tr[i])}）", ha="center", fontsize=10)
    ax.set_xticks(x, ["小（平均4.5片）", "中（平均7.5片）", "大（平均12片）"]); ax.set_ylim(0, 58); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=10)
    ax.set_title("多くに割れる大きい器ほど、割合が大きく見える"); save(fig, "a2987_share.png", SRC + "。残る30%、2,000回の平均。かっこは本当の割合との差（ポイント）")

    # 図2：数え方ごとの、いちばん多く見える大きさ
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True); col = (PURPLE, BLUE, ORANGE, GREEN)
    for ax, k, l in zip(axes, KN, ("小", "中", "大")):
        for i, (w, c) in enumerate(zip(WAYS, col)):
            s = [r for r in res["main"] if r["way"] == w]; v = np.array([r["top_" + k] for r in s]); lo, hi = np.clip(v[:, 1], 0, 100), np.clip(v[:, 2], 0, 100)
            ax.bar(x + (i - 1.5) * .2, v[:, 0], yerr=[v[:, 0] - lo, hi - v[:, 0]], color=c, width=.19, error_kw=EB, label=w)
            if w == "かけらの数":
                for a, b in zip(x, v[:, 0]): ax.text(a - .22, b + 3, t(b), ha="right", fontsize=9)
        ax.set_title(f"{l}がいちばん多く見える", fontsize=12); ax.set_xticks(x, ["残る10%", "残る30%", "残る60%"]); ax.set_ylim(0, 110)
    axes[0].set_ylabel("2,000回のうちの割合（%）"); h, l = axes[0].get_legend_handles_labels(); fig.suptitle("本当は小がいちばん多い場で、いちばん多く見える大きさ", fontsize=13); fig.tight_layout()
    fig.legend(h, l, frameon=False, fontsize=10, ncol=4, loc="upper center", bbox_to_anchor=(.5, .01)); save(fig, "a2987_top_by_way.png", SRC + "。同点の回は入れていない。棒の上の数字はかけらの数", y=-.07)

    # 図3：大の片の数を動かす
    L = res["large_sweep"]; q = [r["large_mean_pieces"] for r in L]; fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for k, l, mk, ls in zip(KN, ("小", "中", "大"), "osD", ("-", "--", ":")):
        v = np.clip(np.array([r["top_" + k] for r in L]), 0, 100); ax.errorbar(q, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], color=PURPLE, marker=mk, ls=ls, ms=6, mfc="white" if k == "mid" else PURPLE, label=l + "がいちばん多く見える", **EB)
    ax.axvline(12, color=INK, ls=":", lw=1.1); ax.text(12.08, 103, "主な場（12片）", fontsize=9.5); ax.set_ylim(0, 110); ax.set_xticks(q); ax.set_xlabel("大の器1個の平均の片の数（±3片）"); ax.set_ylabel("2,000回のうちの割合（%）")
    ax.legend(frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(0, .97)); ax.set_title("大の器がいくつに割れるかで、いちばん多く見える大きさが変わる"); save(fig, "a2987_large_sweep.png", SRC + "。残る30%。器の数は小100・中60・大40のまま")
    print("秒 %.1f" % (time.time() - t0), res["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
