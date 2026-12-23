"""3147 つながりの8割が4つの組の中にある図は、同じ組の丸を隣にまとめて並べるだけで、交差が何割減るのか？（図の線の交差）

共通の場（場の種3141、図1,000枚）の組に分かれるつながり（丸5個×4組、40本のうち32本が組の中）を円の上に置く。
まとめる＝場所の番号の順に、組0・1・2・3を5個ずつ、丸の番号の順に置く。つながりは見ない。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3147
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


def formula(T, groups, inside, m):
    """式の値：始めの交差、まとめた後の交差（組の中どうし・中とまたぐ線・またぐ線どうし）"""
    P = pairs_of(NODES); g = P // (NODES // groups); same = g[:, 0] == g[:, 1]; i, o = np.flatnonzero(same), np.flatnonzero(~same); u, v = inside, m - inside
    apart = (P[:, None, :, None] != P[None, :, None, :]).all((2, 3)).astype(float) / 3      # 丸を共有しない2本は、でたらめに置くと3分の1で交わる
    def three(X):
        s = lambda k, w: w * (w - 1) / 2 * X[np.ix_(k, k)].sum() / (len(k) * (len(k) - 1))
        return [float(s(i, u)), float(u * v * X[np.ix_(i, o)].mean()), float(s(o, v))]
    a, b = three(apart), three(T["cross"].astype(float))
    return {"start": sum(a), "together_parts": b, "together": sum(b), "less_pct": 100 * (1 - sum(b) / sum(a))}


def runs_whole(place, groups):
    """輪の上でひと続きに並んでいる組の数［図］"""
    f = np.sort(place.reshape(len(place), groups, -1), 2); n = f.shape[2]
    gap = np.concatenate([np.diff(f, axis=2), f[:, :, :1] + NODES - f[:, :, -1:]], 2)
    return (gap.max(2) == NODES + 1 - n).sum(1)


def scene(name, groups=4, inside=32, m=40, seed=FIELD_SEED):
    T = make_table(spots_circle()); E, p = links_groups(inside, m, groups, seed=seed), start_places(seed=seed); a, b = tries(seed=seed); g = np.tile(np.arange(NODES), (len(E), 1))
    q, h = improve(E, p, T, a, b)[MOVES], improve(E, g, T, a, b)[MOVES]; x, y, z, w = (crossings(E, k, T) for k in (p, g, q, h))
    n = runs_whole(q, groups)
    R = {"way": name, "groups": groups, "inside": inside, "lines": m, "start": avg(x), "together": avg(y), "swaps_1500": avg(z), "together_then_1500": avg(w), "less_pct": less(y, x), "swaps_1500_less_pct": less(z, x),
         "share_pct": [100 * k for k in ratio_band(x - y, x - z)], "together_over_1500_times": list(ratio_band(y, z)), "then_1500_minus_1500": avg(w - z), "formula": formula(T, groups, inside, m),
         "figs_together_not_more_than_1500_pct": 100 * float((y <= z).mean()), "figs_worse_than_start": int((y > x).sum()), "less_per_fig_10_50_90": [float(q_inv(100 * (1 - y / np.maximum(x, 1)), k)) for k in (.1, .5, .9)],
         "whole_groups_after_1500": avg(n), "figs_all_groups_whole_pct": 100 * float((n == groups).mean())}
    return R, (E, p, g, q, x, y, z)


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    M, (E, p, g, q, x, y, z) = scene("主：4組×5個、組の中32本"); res["main"] = M
    res["by_inside"] = [M if i == 32 else scene(f"組の中{i}本", inside=i)[0] for i in (8, 20, 24, 28, 32, 36, 40)]
    res["other_groups"] = [scene("2組×10個、組の中32本", 2)[0], scene("5組×4個、組の中24本", 5, 24)[0], scene("線20本、組の中16本", 4, 16, 20)[0]]
    res["remake"] = [{"seed": s, **scene("主の作り直し", seed=s)[0]} for s in SEEDS]
    X = np.stack([x, y, z], 1).astype(float); i = int((np.abs(X - X.mean(0)) / X.std(0)).sum(1).argmin()); res["example_fig"] = {"fig": i + 1, "start": int(x[i]), "together": int(y[i]), "swaps_1500": int(z[i])}
    json.dump(res, open(RES / "a3147_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    flat = [{**{k: r[k] for k in ("way", "groups", "inside", "lines", "start", "together", "swaps_1500", "together_then_1500", "less_pct", "swaps_1500_less_pct", "share_pct")}, "formula_start": r["formula"]["start"], "formula_together": r["formula"]["together"], "formula_less_pct": r["formula"]["less_pct"]} for r in res["by_inside"] + res["other_groups"]]
    write_csv(RES / "ways.csv", flat); write_csv(DATA / "figs.csv", [{"fig": f + 1, "start": int(x[f]), "together": int(y[f]), "swaps_1500": int(z[f])} for f in range(FIGS)])
    src = SRC % ("1,000枚", NO)

    # 図1：交差の数
    fig, ax = plt.subplots(figsize=(8.6, 4.7)); v, e = err([M[k] for k in ("start", "together", "swaps_1500", "together_then_1500")])
    b = ax.bar(range(4), v, .6, yerr=e, color=[ORANGE, GREEN, BLUE, BLUE], error_kw={"ecolor": INK, "elinewidth": 1.2, "capsize": 3}); b[3].set_hatch("//"); b[3].set_edgecolor("white")
    for k in range(4): ax.text(k, v[k] + 6, t(v[k], 1), ha="center")
    F = M["formula"]; ax.scatter([.4, 1.4], [F["start"], F["together"]], marker="D", color=GRAY, s=45, zorder=3, label="式の値"); ax.legend(frameon=False)
    ax.set_xticks(range(4), ["でたらめな\n始めの並び", "同じ組を\n隣にまとめる", "入れかえを\n1,500回試す", "まとめてから\n1,500回試す"]); ax.set_ylabel("交差の数（1枚の平均、か所）"); ax.set_ylim(0, 240); ax.set_xlim(-.6, 3.6)
    ax.set_title("8割が組の中のこの場では、まとめると大きく減るが、入れかえた図の2倍あまり残る", fontsize=12.5); save(fig, "a3147_crossings.png", src + "。細い線は平均の幅")

    # 図2：組の中の割合
    fig, ax = plt.subplots(figsize=(8.6, 4.7)); I = res["by_inside"]; k = np.array([100 * r["inside"] / r["lines"] for r in I]); y1, e1 = err([r["less_pct"] for r in I]); y2, e2 = err([r["swaps_1500_less_pct"] for r in I])
    ax.errorbar(k, y2, yerr=e2, color=BLUE, marker="s", ecolor=INK, elinewidth=1, label="入れかえを1,500回試す"); ax.errorbar(k, y1, yerr=e1, color=GREEN, marker="o", ecolor=INK, elinewidth=1, label="同じ組を隣にまとめる")
    ax.scatter(k, [r["formula"]["less_pct"] for r in I], marker="D", s=95, facecolor="none", edgecolor=GRAY, lw=1.6, zorder=3, label="まとめたときの式の値"); ax.axhline(0, color=INK, ls=":", lw=1.3)
    for a_, b_ in zip(k, y1): ax.annotate(t(b_).replace("-", "−") + "%", (a_, b_), xytext=(10, -15) if a_ < 95 else (4, -20), textcoords="offset points", fontsize=10, color=GREEN)
    ax.set_xticks(k); ax.set_xlim(15, 107); ax.set_ylim(-12, 104); ax.set_xlabel("40本の線のうち、組の中を結ぶ線の割合（%）"); ax.set_ylabel("始めの並びから減る交差（%）"); ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .13)); ax.set_title("5個×4組では、まとめて減る割合は組の中の線の割合でほぼ決まる")
    save(fig, "a3147_by_inside.png", src + "。点線は増減なし。細い線は幅")

    # 図3：見本の1枚
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.3)); w = res["example_fig"]
    for ax, pl, c, s, nm in zip(axs, (p, g, q), (ORANGE, GREEN, BLUE), ("start", "together", "swaps_1500"), ("始め", "組でまとめる", "入れかえ1,500回")): draw(ax, E[i], pl[i], c, f"{nm}：交差{w[s]}か所")
    fig.suptitle(f"見本の1枚（{i + 1}枚目）。組は 0〜4・5〜9・10〜14・15〜19", fontsize=12); fig.tight_layout(); save(fig, "a3147_example.png", src)
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1), "CPU", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
