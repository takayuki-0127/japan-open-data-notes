"""3091 1人だけになった名の半分が人の多い上位10の名に合わせる決まりにすると、20代後に残る名は何種類減り、上位10に集まる割合は何ポイント上がるのか？（名の残り方）

どの名も5人で始める場（場の種3081、名500種、2,000回）と、代ごとに1人だけの名の半分が上位10のどれかに移る場を比べる。
移る先・移る割合・始めの人数・伝える数を変えて確かめる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import *

NO = 3091
SRC = "出典：作成者が置いた架空の場（記事3091、乱数の種 3081・3091）"
REMAKE = tuple(NO * 100 + i for i in range(1, 6))      # 場を作り直す確かめの種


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


def merge_ones(seed, k, share=.5, to="top", start=START, gens=GENS, runs=RUNS, mean=MEAN, var=None):
    """伝わったあとに1人だけの名が share の割合で、その代の上位10の名のどれかに合わせる（上位10は移る前の人数で決める）。
    to：top 上位10に同じ割合、size 上位10に人数に比例、any 2人以上いる名のどれか。
    返り値：最後の代の人数、代ごとの残る名［代×回］、代ごとの上位10の割合［代×回］、合わせた人の数、最後の代に合わせた人の数"""
    g = np.random.default_rng([seed, k]); o = np.random.default_rng([seed, 50 + k]).random((runs, NAMES)); n = np.full((runs, NAMES), start, np.int64)
    moved = np.zeros(runs, np.int64); K, T10 = [count_kinds(n)], [top_share(n)]
    for _ in range(gens):
        n = pass_on(g, n, mean, var); T = top_set(n, o); pick = (n == 1) & (g.random(n.shape) < share); m = pick.sum(1)
        w = {"top": T * 1., "size": T * n * 1., "any": (n > 1) * 1.}[to]; n = np.where(pick, 0, n) + g.multinomial(m, w / w.sum(1, keepdims=True)); moved += m
        K.append(count_kinds(n)); T10.append(top_share(n))
    return n, np.stack(K), np.stack(T10), moved, m


def compare(k0, s0, r, name):
    """もとの場（残る名 k0・上位10の割合 s0）と、合わせる決まりの場 r を回ごとに引いて比べる"""
    n, K, T10, mv, last = r
    return {"name": name, "names_before": m3(k0), "names_after": m3(K[-1]), "names_after_swing": swing(K[-1]), "fewer": m3(k0 - K[-1]), "top10_before": m3(s0), "top10_after": m3(T10[-1]),
            "top10_after_swing": swing(T10[-1]), "rise": m3(T10[-1] - s0), "moved": m3(mv), "moved_last_gen": m3(last), "people": m3(n.sum(1)), "biggest": m3(n.max(1))}


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    H = make_field(); K0 = np.stack([count_kinds(h) for h in H]); S0 = np.stack([top_share(h) for h in H]); k0, s0 = K0[-1], S0[-1]
    res["base"] = {"names": m3(k0), "top10": m3(s0), "ones": m3((H[-1] == 1).sum(1)), "biggest": m3(H[-1].max(1)), "people": m3(H[-1].sum(1))}; del H
    q = gone_by(); res["one_person_gone_formula_pct"] = {"next_gen": float(100 * q[1]), "in_10_gens": float(100 * q[10])}
    sets, path = [], []
    for i, (name, kw) in enumerate((("上位10へ半分（主な場）", {}), ("上位10へ半分、人の多さに比例", dict(to="size")), ("2人以上の名のどれかへ半分", dict(to="any")), ("上位10へ25%", dict(share=.25)),
                                    ("上位10へ10%", dict(share=.1)), ("上位10へ全員", dict(share=1.)), ("始め10人", dict(start=10)), ("伝える数の分散4", dict(var=4)), ("伝える数の平均1.05人", dict(mean=1.05)))):
        r = merge_ones(NO, i, **kw)
        if i < 6: a, c = k0, s0
        else:
            G = make_field(NO, 34 + i, **kw)[GENS].copy(); a, c = count_kinds(G), top_share(G); del G
        sets.append(compare(a, c, r, name))
        if i == 0:
            path = [{"gen": t, "names_base": m3(K0[t]), "names_rule": m3(r[1][t]), "fewer": m3(K0[t] - r[1][t]), "top10_base": m3(S0[t]), "top10_rule": m3(r[2][t]), "rise": m3(r[2][t] - S0[t])} for t in range(GENS + 1)]
    A, B = sets[0], sets[2]; res["main"] = A; res["settings"] = sets; res["by_gen"] = path; res["remake"] = []
    for sd in REMAKE:
        G = make_field(sd)[GENS].copy(); r = compare(count_kinds(G), top_share(G), merge_ones(sd, 0), "作り直し"); del G
        res["remake"].append({"seed": sd, **{k: r[k] for k in ("names_before", "names_after", "fewer", "top10_before", "top10_after", "rise")}})

    json.dump(res, open(RES / "a3091_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "settings.csv", sets); write_csv(RES / "remake.csv", res["remake"]); write_csv(DATA / "by_gen.csv", path)

    # 図1：代ごとの残る名と上位10の割合
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4)); x = np.arange(GENS + 1)
    for ax, a, b, c, l, u, nd in ((axes[0], "names_base", "names_rule", BLUE, "残る名の数（種）", "種", 1), (axes[1], "top10_base", "top10_rule", ORANGE, "上位10に集まる割合（%）", "%", 1)):
        ya, yb = [r[a][0] for r in path], [r[b][0] for r in path]; ax.plot(x, ya, color=c, lw=2.2, label="合わせる決まりなし"); ax.plot(x, yb, color=c, lw=2.2, ls="--", label="1人の名の半分が上位10へ合わせる")
        up = ya[-1] > yb[-1]
        ax.text(20.3, ya[-1], t1(ya[-1], nd) + u, va="bottom" if up else "top", fontsize=10); ax.text(20.3, yb[-1], t1(yb[-1], nd) + u, va="top" if up else "bottom", fontsize=10)
        ax.set_xlim(0, 23.8); ax.set_xticks(range(0, 21, 5)); ax.set_xlabel("代"); ax.set_ylabel(l); ax.legend(frameon=False, fontsize=9.5, loc="upper right" if up else "upper left")
    axes[0].set_ylim(0, 580); axes[1].set_ylim(0, 28); fig.suptitle("合わせる決まりを置くと、残る名は減り、上位10の割合は上がる", fontsize=13); fig.tight_layout(); save(fig, "a3091_by_gen.png", SRC)

    # 図2：移る先・移る割合を変える
    S = [sets[i] for i in (4, 3, 0, 5, 1, 2)][::-1]; yy = np.arange(len(S)); fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, k, c, l, u, nd, mx in ((axes[0], "fewer", BLUE, "残る名の減り（種）", "種", 1, 52), (axes[1], "rise", ORANGE, "上位10に集まる割合の上がり（ポイント）", "", 2, 6)):
        v, e = err([r[k] for r in S])
        for i, r in enumerate(S): ax.barh(i, v[i], color=c if "主な場" in r["name"] else "white", edgecolor=c, lw=1.3, hatch="" if "主な場" in r["name"] else "//", height=.6); ax.text(r[k][2] + mx * .02, i, t1(v[i], nd) + u, va="center", fontsize=10)
        ax.errorbar(v, yy, xerr=e, fmt="none", **EB); ax.set_xlim(0, mx); ax.set_xlabel(l); ax.legend(handles=[Patch(color=c, label="主な場"), Patch(facecolor="white", edgecolor=c, hatch="//", label="決まりを変えた場")], frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    axes[0].set_yticks(yy, [r["name"].replace("、", "、\n") for r in S]); fig.suptitle("減る数は移る割合で、上位10の上がりは移る先でも変わる", fontsize=13, y=1.03); fig.tight_layout(); save(fig, "a3091_settings.png", SRC + "。黒い細い線は平均の幅")

    # 図3：場を作り直した5通り
    R = res["remake"]; fig, axes = plt.subplots(1, 2, figsize=(10, 3.9)); lab = ["主な場"] + [f"作り直し{i}" for i in range(1, 6)]
    for ax, k, c, l, mx in ((axes[0], "fewer", BLUE, "残る名の減り（種）", 36), (axes[1], "rise", ORANGE, "上位10の割合の上がり（ポイント）", 4)):
        v, e = err([A[k]] + [r[k] for r in R]); ax.bar(0, v[0], color=c, width=.6, label="主な場"); ax.bar(range(1, 6), v[1:], color="white", edgecolor=c, hatch="//", width=.6, label="種を変えて作り直した場"); ax.errorbar(range(6), v, yerr=e, fmt="none", **EB)
        for i in range(6): ax.text(i, v[i] + e[1][i] + mx * .015, t1(v[i], 1 if k == "fewer" else 2), ha="center", fontsize=9.5)
        ax.set_xticks(range(6), ["主"] + ["直し%d" % i for i in range(1, 6)], fontsize=9.5); ax.set_ylim(0, mx * 1.12); ax.set_ylabel(l); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    fig.suptitle("作り直しても、減りは28〜29種、上がりは約3ポイント", fontsize=13); fig.tight_layout(); save(fig, "a3091_remake.png", SRC + "。黒い細い線は平均の幅")
    print("秒 %.1f" % (time.time() - t0), res["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
