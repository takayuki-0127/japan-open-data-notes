"""2985 残る割合が10%・30%・60%の場所で、かけらが1片も残らない器は200個のうち何個ずつで、残った器だけを数えると器の数を何%少なく見るのか？（かけらの数）

共通の場（場の種2985、器200個、2,000回）。1片も残らなかった器を数え、式（1−残る割合を片の数だけ掛けた値）と並べる。
抜けた器がどの大きさ・どの片の数に寄るかを数え、割れ方と残り方を変えて確かめる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2985
SRC = "出典：作成者が置いた架空のデータ（記事2985、乱数の種 2985）"
REMAKE = tuple(NO * 100 + i for i in range(1, 6))      # 場を作り直す確かめの種
SH = np.array(COUNTS) / sum(COUNTS)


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


def gone(F, p):
    """1片も残らなかった器［回×器］。p は1つの割合か、器ごとの割合"""
    return ~(F["u"] < p).any(2)


def by_size(F, z):
    """1片も残らなかった器の数を、大きさごとに［回×3］"""
    return np.stack([z[:, F["kind"] == j].sum(1) for j in range(3)], 1)


def summary(F, p, name, counts=COUNTS, n_lo=N_LO, n_hi=N_HI, split=1, formula=True):
    z = gone(F, p); s = by_size(F, z); a = s.sum(1); c = np.array(counts)
    r = {"name": name, "keep_pct": round(100 * p, 6) if np.isscalar(p) else 30.0, "gone": m3(a), "gone_swing": swing(a), "short_pct": m3(a / 2),
         "formula_gone": float(none_share(p, n_lo, n_hi, split) @ c) if formula else ""}
    for j, k in enumerate(("small", "mid", "large")):
        r["gone_" + k] = m3(s[:, j]); r["gone_pct_of_" + k] = m3(100 * s[:, j] / max(c[j], 1))
        r["share_of_gone_" + k] = b3(lambda x, y: 100 * x / y if y else 0., s[:, j], a)
    return r


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field()
    res["main"] = [summary(F, p, "主な場") for p in (.05, .1, .2, .3, .6, .8)]
    rows = []
    for p in KEEPS:
        z = gone(F, p)
        for n in range(3, 16):
            w = F["n"] == n
            rows.append({"keep_pct": round(100 * p), "pieces": n, "vessels_per_run": float(w.sum(1).mean()),
                         "gone_pct": b3(lambda x, y: 100 * x / y, (z & w).sum(1), w.sum(1)), "formula_pct": float(100 * (1 - p) ** n)})
    res["by_pieces"] = rows
    q = np.random.default_rng([NO, 5]).beta(3, 7, (RUNS, 200, 1)); uneven = summary(F, q, "器ごとに残りやすさが違う（平均30%）", formula=False)
    res["uneven_keep"] = {"mean_pct": float(100 * q.mean()), "sd_pct": float(100 * q.std())}
    del F
    sets = [r for r in res["main"] if r["keep_pct"] in (10, 30, 60)]
    for name, kw in (("どの器も6〜8片", dict(n_lo=(6, 6, 6), n_hi=(8, 8, 8))), ("小さい器ほど多くに割れる（小9〜15・大3〜6片）", dict(n_lo=(9, 5, 3), n_hi=(15, 10, 6))),
                     ("片の数を2倍", dict(split=2)), ("小だけ200個", dict(counts=(200, 0, 0))), ("大だけ200個", dict(counts=(0, 0, 200)))):
        G = make_field(**kw); sets += [summary(G, p, name, **kw) for p in KEEPS]; del G
    sets.append(uneven); res["settings"] = sets
    res["remake"] = []
    for sd in REMAKE:
        G = make_field(sd)
        for p in KEEPS:
            r = summary(G, p, "作り直し"); res["remake"].append({"seed": sd, **{k: r[k] for k in ("keep_pct", "gone", "short_pct", "share_of_gone_small")}})
        del G

    json.dump(res, open(RES / "a2985_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "main_by_keep.csv", res["main"]); write_csv(RES / "settings.csv", sets); write_csv(RES / "remake.csv", res["remake"]); write_csv(DATA / "by_pieces.csv", rows)

    M = [r for r in res["main"] if r["keep_pct"] in (10, 30, 60)]; lab = ["残る10%", "残る30%", "残る60%"]; x = np.arange(3)
    # 図1：200個のうち残った器と抜けた器
    fig, ax = plt.subplots(figsize=(8, 4.5)); g, e = err(M, "gone")
    ax.bar(x, 200 - g, color=BLUE, width=.55, label="1片以上残った器"); ax.bar(x, g, bottom=200 - g, color="white", edgecolor=BLUE, lw=1.6, width=.55, label="1片も残らない器")
    ax.errorbar(x, 200 - g, yerr=e[::-1], fmt="none", **EB)
    for i in x:
        ax.text(i, (200 - g[i]) / 2, t(200 - g[i]) + "個", ha="center", va="center", color="white", fontsize=11)
        if g[i] > 15: ax.text(i, 200 - g[i] / 2, t(g[i]) + "個", ha="center", va="center", fontsize=11)
        else: ax.text(i + .31, 190, t(g[i]) + "個", ha="left", va="center", fontsize=11)
    ax.axhline(200, color=GRAY, lw=1.3); ax.text(-.48, 203, "割った器200個", fontsize=9, color=INK)
    ax.set_xticks(x, lab); ax.set_ylim(0, 218); ax.set_xlim(-.5, 2.65); ax.set_ylabel("器の数（2,000回の平均）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2); ax.set_title("1片も残らない器は、数に出ない")
    save(fig, "a2985_gone_and_left.png", SRC + "。黒い細い線は平均の幅", y=-.05)

    # 図2：抜ける割合を大きさごとに
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 4.3), sharey=True)
    for ax, r, l in zip(axes, M, lab):
        y, e = err([{"v": r["gone_pct_of_" + k]} for k in ("small", "mid", "large")], "v")
        ax.bar(x, y, yerr=e, color="white", edgecolor=BLUE, lw=1.6, width=.6, error_kw=EB, label="数えた値（2,000回の平均）")
        f = 100 * none_share(r["keep_pct"] / 100); ax.plot(x, f, "D", color=GRAY, ms=5, label="式の値")
        for i in x: ax.text(i, y[i] + 2, t(y[i], 1 if y[i] >= 1 else 2) + "%", ha="center", fontsize=10)
        ax.set_xticks(x, ["小\n3〜6片", "中\n5〜10片", "大\n9〜15片"]); ax.set_title(l, fontsize=12); ax.set_ylim(0, 76)
    axes[0].set_ylabel("1片も残らない器の割合（%）"); axes[2].legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("抜けるのは、片の数の少ない小さい器に寄る", fontsize=13); fig.tight_layout(); save(fig, "a2985_by_size.png", SRC)

    # 図3：割れ方を変える（残る30%）
    S = [r for r in sets if r["keep_pct"] == 30 and "だけ" not in r["name"]]; S = sorted(S, key=lambda r: r["gone"][0]); yy = np.arange(len(S))
    fig, ax = plt.subplots(figsize=(9.6, 4.6)); left = np.zeros(len(S))
    for k, l, h in (("small", "小", ""), ("mid", "中", "//"), ("large", "大", "xx")):
        v = np.array([r["gone_" + k][0] for r in S]); ax.barh(yy, v, left=left, color="white", edgecolor=BLUE, lw=1.3, hatch=h, height=.55, label=l + "の器"); left += v
    ax.errorbar(left, yy, xerr=err(S, "gone")[1], fmt="none", **EB)
    for i, r in enumerate(S): ax.text(left[i] + 1, i, t(left[i]) + "個", va="center", fontsize=10)
    ax.set_yticks(yy, [r["name"].replace("（", "\n（") for r in S], fontsize=9.5); ax.set_xlim(0, 46); ax.set_xlabel("1片も残らない器の数（200個のうち、2,000回の平均）")
    ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("同じ残る割合30%でも、割れ方と残り方で抜ける器が変わる"); save(fig, "a2985_settings.png", SRC)
    print("秒 %.1f" % (time.time() - t0), res["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
