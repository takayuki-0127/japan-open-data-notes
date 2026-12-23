"""3148 線の半分近くが1つの丸に集まる図は、同じ40本がでたらめにつながる図より、交差が何%少ないのか？（図の線の交差）

共通の場（場の種3141、図1,000枚）の、中心に集まるつながり（丸0に19本、残り21本は丸0以外の組）と、でたらめなつながり40本を、
同じ始めの並びで円の上に置いて比べる。始めの並びと、入れかえを1,500回した後の2通り。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3148
SEEDS = (314101, 314102, 314103, 314104, 314105)     # 場を作り直す確かめの種
SRC = "出典：作成者が置いた架空のつながり%s（記事%d、乱数の種 3141）"


def avg(v):
    """図ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def less(new, old):
    """old より new が何%少ないか（1,000枚の合計どうし）と幅"""
    r, lo, hi = ratio_band(new, old)
    return [100 * (1 - r), 100 * (1 - hi), 100 * (1 - lo)]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, (list, tuple)):
                o.update({k: v[0], k + "_low": v[1], k + "_high": v[2]})
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)


def err(v):
    """[平均, 下, 上] の並びを、棒の高さと誤差の形にする"""
    v = np.array(v, float)
    return v[:, 0], np.stack([v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]])


def t(x, nd=1):
    """図の中の数字（四捨五入）"""
    return f"{round_half_up(x, nd):,.{nd}f}"

def draw(ax, E, place, color, title, S=spots_circle() / UNIT):
    """見本の図：円の上の丸と線。数字は丸の番号"""
    for u, v in E: ax.plot(*S[place[[u, v]]].T, color=color, lw=1.2, alpha=.8, zorder=1)
    ax.scatter(*S.T, s=230, color=INK, zorder=2)
    for v in range(NODES): ax.text(*S[place[v]], str(v), color="white", fontsize=8.5, ha="center", va="center", zorder=3)
    ax.set_title(title, fontsize=11.5); ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.12, 1.12)


def formula(hub, m, n=NODES):
    """式の値：丸を共有しない2本の線の組の数の見込み÷3。でたらめなつながりと、中心に hub 本のつながり"""
    P = pairs_of(n); apart = (P[:, None, :, None] != P[None, :, None, :]).all((2, 3)); c, o = np.flatnonzero(P[:, 0] == 0), np.flatnonzero(P[:, 0] > 0); k = len(P); r = m - hub
    A = m * (m - 1) / 2 * float(apart.sum()) / (k * (k - 1)); co = hub * r * float(apart[np.ix_(c, o)].mean()); oo = r * (r - 1) / 2 * float(apart[np.ix_(o, o)].sum()) / (len(o) * (len(o) - 1))
    return {"random_pairs": A, "random": A / 3, "hub_hub_pairs": hub * (hub - 1) // 2, "hub_other_apart": co, "other_other_apart": oo, "center": (co + oo) / 3, "less_pct": 100 * (1 - (co + oo) / A)}


def scene(name, hub=19, m=40, seed=FIELD_SEED, S=None):
    T = make_table(spots_circle() if S is None else S); p = start_places(seed=seed); a, b = tries(seed=seed); R, C = links_random(m, seed=seed), links_center(hub, m, seed=seed)
    qr, qc = improve(R, p, T, a, b)[MOVES], improve(C, p, T, a, b)[MOVES]; x, y, u, v = crossings(R, p, T), crossings(C, p, T), crossings(R, qr, T), crossings(C, qc, T)
    top = np.stack([np.bincount(f.ravel(), minlength=NODES) for f in R]).max(1); l0, l1 = per_line(C, p, T), per_line(C, qc, T)
    o = {"way": name, "hub": hub, "lines": m, "random_start": avg(x), "center_start": avg(y), "less_start_pct": less(y, x), "random_1500": avg(u), "center_1500": avg(v), "less_1500_pct": less(v, u),
         "figs_center_fewer_start_pct": 100 * float((y < x).mean()), "figs_center_fewer_1500_pct": 100 * float((v < u).mean()), "corr_start": float(np.corrcoef(x, y)[0, 1]),
         "per_line_start": {"hub": avg(l0[:, :hub].mean(1)), "other": avg(l0[:, hub:].mean(1))}, "per_line_1500": {"hub": avg(l1[:, :hub].mean(1)), "other": avg(l1[:, hub:].mean(1))}, "random_top_circle_lines": avg(top)}
    if S is None: o["formula"] = formula(hub, m)
    return o, (R, C, p, qr, qc, x, y, u, v)


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    M, (R, C, p, qr, qc, x, y, u, v) = scene("主：40本のうち19本が中心"); res["main"] = M
    res["by_hub"] = [scene(f"40本のうち{h}本が中心", h)[0] for h in (4, 8, 12, 16)] + [M]
    res["other_ways"] = [scene("20本のうち10本が中心", 10, 20)[0], scene("60本のうち19本が中心", 19, 60)[0], scene("格子に置く（40本のうち19本）", S=spots_grid())[0]]
    res["remake"] = [{"seed": s, **scene("主の作り直し", seed=s)[0]} for s in SEEDS]
    X = np.stack([x, y, u, v], 1).astype(float); i = int((np.abs(X - X.mean(0)) / X.std(0)).sum(1).argmin()); res["example_fig"] = {"fig": i + 1, "random_start": int(x[i]), "center_start": int(y[i]), "random_1500": int(u[i]), "center_1500": int(v[i])}
    json.dump(res, open(RES / "a3148_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    keys = ("way", "hub", "lines", "random_start", "center_start", "less_start_pct", "random_1500", "center_1500", "less_1500_pct")
    write_csv(RES / "ways.csv", [{**{k: r[k] for k in keys}, "formula_less_pct": r["formula"]["less_pct"] if "formula" in r else ""} for r in res["by_hub"] + res["other_ways"]])
    write_csv(RES / "remake.csv", [{"seed": r["seed"], **{k: r[k] for k in keys[3:]}} for r in res["remake"]])
    write_csv(DATA / "figs.csv", [{"fig": f + 1, "random_start": int(x[f]), "center_start": int(y[f]), "random_1500": int(u[f]), "center_1500": int(v[f])} for f in range(FIGS)])
    src = SRC % ("1,000枚ずつ", NO); F = M["formula"]

    # 図1：交差の数
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); w, e = err([M[k] for k in ("random_start", "center_start", "random_1500", "center_1500")]); at = [0, .75, 2, 2.75]
    b = ax.bar(at, w, .66, yerr=e, color=[ORANGE, ORANGE, BLUE, BLUE], edgecolor="white", error_kw={"ecolor": INK, "elinewidth": 1.2, "capsize": 3}); b[1].set_hatch("//"); b[3].set_hatch("//")
    for k, s in zip(at, w): ax.text(k, s + 7, t(s, 1), ha="center")
    ax.scatter([.29, 1.04], [F["random"], F["center"]], marker="D", s=45, color=GRAY, zorder=3); ax.set_xticks([.375, 2.375], ["始めの並び", "入れかえを1,500回試した後"]); ax.set_ylim(0, 262); ax.set_ylabel("交差の数（1枚の平均、か所）")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK), plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK, hatch="//"), plt.Line2D([], [], marker="D", ls="", color=GRAY)], ["40本がでたらめにつながる", "40本のうち19本が1つの丸に集まる", "式の値"], frameon=False, loc="upper right")
    ax.set_title(f"1つの丸に半分近く集まると、始めの並びで{t(M['less_start_pct'][0])}%、入れかえた後で{t(M['less_1500_pct'][0])}%少ない", fontsize=12.5); save(fig, "a3148_crossings.png", src + "。細い線は平均の幅")

    # 図2：中心の線の数
    H = res["by_hub"]; k = np.array([r["hub"] for r in H]); fig, ax = plt.subplots(figsize=(8.6, 4.7))
    for key, c, mk, nm, dx in (("less_1500_pct", BLUE, "s", "入れかえを1,500回試した後", .1), ("less_start_pct", ORANGE, "o", "始めの並び", -.1)):
        w, e = err([r[key] for r in H]); ax.errorbar(k + dx, w, yerr=e, color=c, marker=mk, ecolor=INK, elinewidth=1.1, capsize=2, label=nm)
        for a_, b_ in list(zip(k, w))[2:]: ax.annotate(t(b_).replace("-", "−"), (a_, b_), xytext=(-6, 10) if c == BLUE else (8, -16), textcoords="offset points", ha="right" if c == BLUE else "left", fontsize=10, color=c)
    ax.scatter(k - .1, [r["formula"]["less_pct"] for r in H], marker="D", s=95, facecolor="none", edgecolor=GRAY, lw=1.6, zorder=3, label="始めの並びの式の値"); ax.axhline(0, color=INK, ls=":", lw=1.3)
    ax.set_xticks(k); ax.set_xlim(2.5, 21.5); ax.set_ylim(-6, 46); ax.set_xlabel("40本のうち、1つの丸に集まる線の数（本）"); ax.set_ylabel("でたらめなつながりより何%少ないか"); ax.legend(frameon=False, loc="upper left"); ax.set_title("集まる線が少ないうちは、でたらめなつながりとほとんど変わらない")
    save(fig, "a3148_by_hub.png", src + "。点線は差なし。細い線は幅")

    # 図3：作り直しの幅
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, key, c, nm in zip(axs, ("less_start_pct", "less_1500_pct"), (ORANGE, BLUE), ("始めの並び", "入れかえを1,500回試した後")):
        w, e = err([M[key]] + [r[key] for r in res["remake"]]); ax.errorbar(w, range(6), xerr=e, ls="", marker="o", color=c, ecolor=INK, elinewidth=1.2, capsize=3, label=nm + "の値と幅"); ax.set_yticks(range(6), ["主な場"] + [f"作り直し{j}" for j in range(1, 6)]); ax.set_ylim(5.6, -.9)
        for j in range(6): ax.text(w[j], j - .22, t(w[j]), ha="center", fontsize=9.5, bbox={"facecolor": "white", "edgecolor": "none", "pad": .8})
        if key == "less_start_pct": ax.axvline(F["less_pct"], color=GRAY, lw=1.8, label="式の値")
        ax.set_title(nm, fontsize=12); ax.set_xlabel("でたらめなつながりより何%少ないか"); ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2)
    fig.suptitle("始めの並びの主な値は、作り直した5通りのどれよりも少し上に出ている", fontsize=13); fig.tight_layout(); save(fig, "a3148_remake.png", src + "。横の目盛りは0からではなく、左右で違う", y=-.04)

    # 図4：見本の1枚
    fig, axs = plt.subplots(2, 2, figsize=(8.6, 8.8)); w = res["example_fig"]
    for ax, e_, pl, c, s, nm in zip(axs.ravel(), (R, C, R, C), (p, p, qr, qc), (ORANGE, ORANGE, BLUE, BLUE), ("random_start", "center_start", "random_1500", "center_1500"), ("でたらめ・始め", "丸0に集まる・始め", "でたらめ・1,500回後", "丸0に集まる・1,500回後")): draw(ax, e_[i], pl[i], c, f"{nm}：交差{w[s]}か所")
    fig.suptitle(f"見本の1組（{i + 1}枚目どうし）。数字は丸の番号、線はどれも40本", fontsize=12); fig.tight_layout(); save(fig, "a3148_example.png", src)
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1), "CPU", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
