"""3092 始めの人数を1つの名あたり5人から10人に倍にすると、名の種類が半分になるまでの代の数も2倍になるのか？（名の残り方）

残る割合が初めて5割以下になる代を式で出し、名500種・2,000回・45代まで伝えて数えた値と並べる。
始めの人数・境の割合・伝える数の平均と分散を変えて確かめる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3092
SRC = "出典：作成者が置いた架空の場（記事3092、乱数の種 3092）"
REMAKE = tuple(NO * 100 + i for i in range(1, 6))      # 場を作り直す確かめの種
LONG = 45                                              # 数える代の数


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
            elif isinstance(v, list) and len(v) == 2:
                o[k + "_p10"], o[k + "_p90"] = v
            elif not isinstance(v, list):
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(vals):
    """棒や点の高さと、付ける幅（平均からの下・上の長さ）"""
    a = np.array(vals, float); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t1(x, nd=1):
    return f"{round_half_up(x, nd):.{nd}f}"


EB = {"ecolor": INK, "elinewidth": 1.1, "capsize": 2.5}


def half_gen(a, mean=1., var=None, share=.5, gens=400):
    """式：残る割合が share になるまでの代の数（代と代のあいだはまっすぐ結ぶ）と、初めて share 以下になる代。届かなければ None"""
    s = 1 - gone_by(gens, mean, var) ** a; j = int(np.argmax(s <= share))
    return (None, None) if s[-1] > share else (float(j - 1 + (s[j - 1] - share) / (s[j - 1] - s[j])), j)


def kinds_path(seed, k, start, mean=MEAN, var=None, gens=LONG, runs=RUNS):
    """代ごとの残る名の数［代×回］。人数の動きは残さず、数だけ残す（引く順は共通の場の作りと同じ）"""
    g = np.random.default_rng([seed, k]); n = np.full((runs, NAMES), start, np.int64); K = [count_kinds(n)]
    for _ in range(gens):
        n = pass_on(g, n, mean, var); K.append(count_kinds(n))
    return np.stack(K)


def first_half(K):
    """残る名が初めて半分（250種）以下になった代［回］。届かない回は 0"""
    return (K <= NAMES // 2).argmax(0)


def pair(name, lo=5, hi=10, **kw):
    x, y = half_gen(lo, **kw), half_gen(hi, **kw); q = gone_by(5000, kw.get("mean", 1.), kw.get("var"))[-1] if kw.get("mean", 1.) > 1 else None
    return {"name": name, "start_low": lo, "start_high": hi, "gen_low": x[1], "gen_high": y[1], "line_low": x[0], "line_high": y[0], "ratio_line": y[0] / x[0] if y[0] else None,
            "stay_low_pct": float(100 * (1 - q ** lo)) if q else None, "stay_high_pct": float(100 * (1 - q ** hi)) if q else None}


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    sets = [pair("主な場")] + [pair(f"始め{a}人と{2 * a}人", a, 2 * a) for a in (1, 2, 3, 10, 20)] + [pair(f"残りが{round(10 * s)}割になるまで", share=s) for s in (.8, .3, .1)]
    sets += [pair(f"伝える数の平均{m}人", mean=m) for m in (.95, 1.02, 1.05)] + [pair(f"伝える数の分散{v}", var=v) for v in (2, 4, 8)]
    res["formula"] = sets; one = gone_by(LONG); K = {a: kinds_path(NO, i, a) for i, a in enumerate((5, 10))}; j = {a: first_half(K[a]) for a in K}
    res["main"] = {**{f"gen_{a}": m3(j[a]) for a in j}, **{f"gen_{a}_swing": swing(j[a]) for a in j}, **{f"never_{a}": int((j[a] == 0).sum()) for a in j}, "ratio": b3(lambda x, y: y / x, j[5], j[10]),
                   "formula_gen_5": sets[0]["gen_low"], "formula_gen_10": sets[0]["gen_high"], "formula_ratio_gens": sets[0]["gen_high"] / sets[0]["gen_low"], "formula_line_5": sets[0]["line_low"], "formula_line_10": sets[0]["line_high"], "formula_ratio_line": sets[0]["ratio_line"],
                   "share_at_formula_gen": {f"{a}_{t}": {"counted_pct": m3(K[a][t] / 5), "formula_pct": float(100 * (1 - one[t] ** a))} for a, t in ((5, 12), (5, 13), (5, 26), (10, 26), (10, 27))}}
    # 数えて確かめる：伝える数の平均1.05人・分散4
    res["counted_check"] = []
    for i, (name, kw) in enumerate((("伝える数の平均1.05人", dict(mean=1.05)), ("伝える数の分散4", dict(var=4)))):
        for h, a in enumerate((5, 10)):
            P = kinds_path(NO, 2 + 2 * i + h, a, **kw); f = first_half(P); ok = f > 0
            res["counted_check"].append({"name": name, "start": a, "never_runs": int((~ok).sum()), "gen": m3(f) if ok.all() else "", "names_at_45_pct": m3(P[-1] / 5), "formula_at_45_pct": float(100 * (1 - gone_by(LONG, kw.get("mean", 1.), kw.get("var"))[-1] ** a)), "formula_gen": half_gen(a, **kw)[1]})
    path = [{"gen": t, **{f"start{a}_pct": m3(K[a][t] / 5) for a in K}, **{f"start{a}_formula_pct": float(100 * (1 - one[t] ** a)) for a in K}} for t in range(LONG + 1)]
    dist = [{"gen": t, **{f"start{a}_runs": int((j[a] == t).sum()) for a in j}} for t in range(1, LONG + 1)]; res["remake"] = []
    for sd in REMAKE:
        x, y = (first_half(kinds_path(sd, i, a)) for i, a in enumerate((5, 10))); assert x.min() > 0 and y.min() > 0
        res["remake"].append({"seed": sd, "gen_5": m3(x), "gen_10": m3(y), "ratio": b3(lambda u, v: v / u, x, y)})

    json.dump(res, open(RES / "a3092_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "formula_settings.csv", [{k: "" if v is None else v for k, v in r.items()} for r in sets])
    write_csv(RES / "remake.csv", res["remake"]); write_csv(DATA / "by_gen.csv", path); write_csv(DATA / "half_gen_dist.csv", dist)

    # 図1：残る割合の動き（始め5人と10人）
    fig, axes = plt.subplots(2, 1, figsize=(8.8, 5.8), sharex=True, sharey=True); x = np.arange(LONG + 1)
    for ax, a, w in ((axes[0], 5, 13), (axes[1], 10, 27)):
        y = [r[f"start{a}_pct"][0] for r in path]; ax.bar(x, y, color=BLUE, width=.7, label="残る名（数えた値）"); ax.plot(x, [r[f"start{a}_formula_pct"] for r in path], color=GRAY, lw=2, marker="o", ms=3, label="式の値")
        ax.axhline(50, color=INK, ls="--", lw=1.1, label="半分（250種）"); ax.annotate(f"{w}代目で初めて半分以下（式）", (w, 51), (w + 3, 78), fontsize=10.5, arrowprops=dict(arrowstyle="->", color=INK, lw=1)); ax.set_ylim(0, 104); ax.set_xlim(-.8, 45.8); ax.set_title(f"始め{a}人", fontsize=11.5, loc="left"); ax.set_ylabel("残る名の割合（%）")
    axes[1].set_xlabel("代"); axes[1].legend(frameon=False, fontsize=9.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.2)); fig.suptitle("主な場では、始めを5人から10人にすると、半分になる代は2倍より少し長い", fontsize=13); fig.tight_layout(); save(fig, "a3092_path.png", SRC + "。名500種、2,000回の平均")

    # 図2：何倍になるか（式、代と代のあいだを結んだ値）
    S = [r for r in sets if r["ratio_line"]]; S = sorted(S, key=lambda r: r["ratio_line"]); fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.scatter([r["ratio_line"] for r in S], range(len(S)), color=GRAY, edgecolor=INK, s=[90 if r["name"] == "主な場" else 48 for r in S], zorder=3, label="式の値（代と代のあいだを結んだ値）"); ax.axvline(2, color=INK, ls="--", lw=1.1, label="ちょうど2倍")
    for i, r in enumerate(S): ax.text(r["ratio_line"] + (.025 if r["ratio_line"] > 2 else -.025), i, t1(r["ratio_line"], 2) + "倍", ha="left" if r["ratio_line"] > 2 else "right", va="center", fontsize=10)
    ax.set_yticks(range(len(S)), ["主な場（5人と10人）" if r["name"] == "主な場" else r["name"] for r in S]); ax.set_xlim(1.6, 2.85); ax.set_ylim(-.7, len(S) - .3); ax.set_xlabel("始めの人数を2倍にしたとき、代の数は何倍か（1.6倍から描いた）"); ax.legend(frameon=False, fontsize=9.5, loc="lower right"); ax.set_title("2倍より長くも短くもなる（平均1.05人の場は、10人だと半分にならない）", fontsize=12.5)
    save(fig, "a3092_ratio.png", SRC.replace("、乱数の種 3092", "") + "の式の値")

    # 図3：平均1.05人では、始め10人は半分にならない
    q = gone_by(100, 1.05); fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True); z = np.arange(101)
    for ax, a in ((axes[0], 5), (axes[1], 10)):
        ax.plot(z, 100 * (1 - gone_by(100) ** a), color=GRAY, lw=2.2, label="平均1人"); ax.plot(z, 100 * (1 - q ** a), color=GRAY, lw=2.2, ls="--", label="平均1.05人"); ax.axhline(50, color=INK, ls=":", lw=1.2, label="半分"); ax.set_title(f"始め{a}人", fontsize=12); ax.set_xlabel("代"); ax.set_xlim(0, 100); ax.set_ylim(0, 104)
    axes[0].set_ylabel("残る名の割合（%、式の値）"); axes[1].legend(frameon=False, fontsize=9.5, loc="upper right"); fig.suptitle("1人が伝える数の平均が1.05人だと、始め10人の名は半分にならない", fontsize=13); fig.tight_layout(); save(fig, "a3092_mean105.png", SRC.replace("、乱数の種 3092", "") + "の式の値")
    print("秒 %.1f" % (time.time() - t0), res["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
