"""3274 組の区切りを等しい幅から等しい個数に変えると、残る部品は0になるのに、5組のすき間の散らばりは何%大きくなるのか？（部品の相手選び）

共通の場（場の種3273）の穴と軸を、−2〜+2を等分した組と、穴は穴の順位・軸は軸の順位で同じ個数ずつにした組とに分け、同じ部品で比べる。場面の乱数は使わない。
"""
import csv, json, math
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, even_cuts, by_cuts, by_rank, counts, pair_up, left_pct, gap_sums, sd_of, mean_band, boot_band, below, round_half_up,
                    field_check, rounded, FIELD_EXPECTED, SD_HOLE, SD_SHAFT, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT)

SRC = "出典：作成者が置いた架空の穴と軸（乱数の種 3273）"
REMAKES = (327301, 327302, 327303, 327304, 327305)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def say(x, nd):
    """図の中の数字（四捨五入）"""
    return "%.*f" % (nd, round_half_up(x, nd))


def checked():
    got = rounded(field_check()); return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def sd(P):
    """全部の回の組んだ対をまとめた、すき間の散らばり"""
    return sd_of(*[x.sum() for x in gap_sums(P)])


def slices(cuts, s, mean=0.0):
    """式：区切りごとの、入る割合・平均・分散（左右対称の山の形を区切ったもの）"""
    dens = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)
    z = [-math.inf] + [(x - mean) / s for x in cuts] + [math.inf]; out = []
    for lo, hi in zip(z[:-1], z[1:]):
        p = below(hi) - below(lo); a, b = dens(lo), dens(hi); m = (a - b) / p
        q = 1 + ((lo * a if a else 0) - (hi * b if b else 0)) / p
        out.append((p, mean + s * m, s * s * (q - m * m)))
    return np.array(out)


def formula(h, a):
    """式：個数がとても多いときの、残る割合（%）・すき間の散らばり・すき間の平均。h と a は組む相手の順に並べた区切り（slices の行）"""
    w = np.minimum(h[:, 0], a[:, 0]); m = h[:, 1] - a[:, 1]; c = (w * m).sum() / w.sum()
    return {"left_pct": float(100 * (1 - w.sum())), "sd": float(math.sqrt((w * (h[:, 2] + a[:, 2] + (m - c) ** 2)).sum() / w.sum())), "mean_gap": float(c)}


Z5 = {3: (-0.4307272992954576, 0.4307272992954576), 5: (-0.8416212335729143, -0.2533471031357997, 0.2533471031357997, 0.8416212335729143),
      10: (-1.2815515655446004, -0.8416212335729143, -0.5244005127080407, -0.2533471031357997, 0.0, 0.2533471031357997, 0.5244005127080407, 0.8416212335729143, 1.2815515655446004)}


def even(H, A, g=5, reach=2.0):
    c = even_cuts(g, reach); return pair_up(H, A, by_cuts(H, c), by_cuts(A, c), g)


def rank(H, A, g=5):
    return pair_up(H, A, by_rank(H, g), by_rank(A, g), g)


def small(P):
    """あとで使う分だけ残す：回ごとの数・合計・2乗の合計と、残る割合"""
    return gap_sums(P), left_pct(P)


def more(S, R):
    """等しい個数の散らばりは、等しい幅より何%大きいか"""
    return boot_band(lambda *x: 100 * (sd_of(*x[3:]) / sd_of(*x[:3]) - 1), *S[0], *R[0])


def whole(S):
    return sd_of(*[x.sum() for x in S[0]])


def rules(g=5, reach=2.0, q=SD_SHAFT):
    c = even_cuts(g, reach); z = np.array(Z5[g]); e = formula(slices(c, SD_HOLE), slices(c, q)); r = formula(slices(z, SD_HOLE), slices(z * q, q))
    return {"even": e, "rank": r, "more_pct": 100 * (r["sd"] / e["sd"] - 1)}


def inside(P, how, g=5):
    """組ごとの散らばり・平均・全体の2乗の散らばりへの内わけ"""
    n = np.bincount(P["group"], minlength=g); all_mean = P["gap"].mean(); rows = []
    for k in range(g):
        z = P["gap"][P["group"] == k]
        rows.append({"cuts": how, "group": k + 1, "pairs_pct": float(100 * n[k] / n.sum()), "sd": float(z.std()), "mean_gap": float(z.mean()),
                     "part_within": float(n[k] * z.var() / n.sum()), "part_between": float(n[k] * (z.mean() - all_mean) ** 2 / n.sum())})
    return rows


def main():
    out = {"field_check": checked()}; H, A = make_field(); P = even(H, A); E = small(P); rows = inside(P, "等しい幅"); P = None
    P = rank(H, A); R = small(P); rows += inside(P, "等しい個数"); assert R[1].max() == 0; P = None
    e, r = rows[:5], rows[5:]; tot = lambda x, k: sum(y[k] for y in x)
    out["main"] = {"sd_even": boot_band(sd_of, *E[0]), "sd_rank": boot_band(sd_of, *R[0]), "more_pct": more(E, R), "left_even": mean_band(E[1]), "left_rank": float(R[1].mean()), "rule": rules(),
                   "square_within": [tot(e, "part_within"), tot(r, "part_within")], "square_between": [tot(e, "part_between"), tot(r, "part_between")],
                   "square_ends": [sum(x[i]["part_within"] + x[i]["part_between"] for i in (0, 4)) for x in (e, r)], "square_inner": [sum(x[i]["part_within"] + x[i]["part_between"] for i in (1, 2, 3)) for x in (e, r)],
                   "rank_sd_if_means_met": math.sqrt(tot(r, "part_within"))}
    out["by_group"] = rows; write(RES / "by_group.csv", rows)

    rows = []

    def add(name, S, Q, f):
        m = more(S, Q); rows.append({"setting": name, "sd_even": whole(S), "sd_rank": whole(Q), "more_pct": m[0], "more_low": m[1], "more_high": m[2], "left_even_pct": float(S[1].mean()), "left_rank_pct": float(Q[1].mean()), "rule_more_pct": f})
    add("±2を5等分（主）", E, R, rules()["more_pct"])
    for T in (1.5, 2.5, 3.0, 4.0): add("±%gを5等分" % T, small(even(H, A, 5, T)), R, rules(5, T)["more_pct"])
    for g in (3, 10): add("±2を%d等分" % g, small(even(H, A, g)), small(rank(H, A, g)), rules(g)["more_pct"])
    parts = [{"parts": 1000, "lots": 4000, "sd_even": whole(E), "sd_rank": whole(R), "more_pct": rows[0]["more_pct"], "left_even_pct": float(E[1].mean())}]
    for n in (5000, 20000, 100000):
        h, a = H.reshape(-1, n), A.reshape(-1, n); x, y = small(even(h, a)), small(rank(h, a)); parts.append({"parts": n, "lots": len(h), "sd_even": whole(x), "sd_rank": whole(y), "more_pct": 100 * (whole(y) / whole(x) - 1), "left_even_pct": float(x[1].mean())})
    out["by_parts"] = parts; write(RES / "by_parts.csv", parts); h = a = x = y = None
    c = even_cuts(5); W = small(pair_up(H, A, by_cuts(H, c), by_cuts(A, c * SD_SHAFT))); out["shaft_cuts_times_1_3"] = {"sd": whole(W), "left_pct": float(W[1].mean())}
    A /= SD_SHAFT; add("±2を5等分・軸の散らばり1.0", small(even(H, A)), small(rank(H, A)), rules(5, 2.0, 1.0)["more_pct"])
    out["by_setting"] = rows; write(RES / "by_setting.csv", rows)

    out["remake"] = []
    for s in REMAKES:
        H = A = None; H, A = make_field(s); a, b = small(even(H, A)), small(rank(H, A)); w = small(even(H, A, 5, 4.0))
        out["remake"].append({"seed": s, "sd_even": whole(a), "sd_rank": whole(b), "more_pct": 100 * (whole(b) / whole(a) - 1), "more_pct_reach4": 100 * (whole(b) / whole(w) - 1), "left_even_pct": float(a[1].mean())})
    H = A = None; json.dump(out, open(RES / "a3274_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(DATA / "sd_and_left.csv", [{"cuts": "等しい幅・" + x["setting"], "sd": x["sd_even"], "left_pct": x["left_even_pct"]} for x in rows] + [{"cuts": "等しい個数・" + n, "sd": rows[i]["sd_rank"], "left_pct": 0.0} for i, n in ((0, "5組"), (5, "3組"), (6, "10組"), (7, "5組・軸の散らばり1.0"))])

    x = np.arange(5); fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for j, (y, col, nm) in enumerate(((e, BLUE, "等しい幅"), (r, ORANGE, "等しい個数"))):
        p = x + (j - .5) * .4; b = ax[0].bar(p, [z["sd"] for z in y], .38, color=col, label=nm); ax[0].bar_label(b, [say(z["sd"], 2) for z in y], padding=2, fontsize=9)
        b = ax[1].bar(p, [z["mean_gap"] for z in y], .38, color=col, label=nm); ax[1].bar_label(b, [("−" if z["mean_gap"] < -.005 else "") + say(abs(z["mean_gap"]), 2) for z in y], padding=2, fontsize=9)
    ax[1].axhline(0, color=INK, lw=.8); ax[0].set(xticks=x, xticklabels=range(1, 6), xlabel="組の番号（小さい寸法から）", ylabel="組ごとの、すき間の散らばり（目盛り）", ylim=(0, .98)); ax[1].set(xticks=x, xticklabels=range(1, 6), xlabel="組の番号（小さい寸法から）", ylabel="組ごとの、すき間の平均（目盛り）", ylim=(-.6, .6))
    ax[0].set_title("散らばり"); ax[1].set_title("平均"); [q.legend(frameon=False, loc="upper center" if i == 0 else "upper right") for i, q in enumerate(ax)]
    fig.suptitle("等しい個数では内側の3組は狭まり、両端の組は広がって平均もずれる", fontsize=13); fig.tight_layout(); save(fig, "a3274_by_group.png", SRC + "。等しい幅は−2〜+2の5等分")

    fig, ax = plt.subplots(figsize=(9.4, 5)); y = np.arange(len(rows))[::-1]
    for q, z in zip(y, rows): ax.plot([z["sd_even"], z["sd_rank"]], [q, q], color=INK, lw=1); ax.text(max(z["sd_even"], z["sd_rank"]) + .018, q, ("+" if z["more_pct"] > 0 else "−") + say(abs(z["more_pct"]), 2) + "%", va="center", fontsize=10)
    ax.plot([z["sd_even"] for z in rows], y, ls="none", marker="o", ms=9, color=BLUE, label="等しい幅"); ax.plot([z["sd_rank"] for z in rows], y, ls="none", marker="s", ms=9, color=ORANGE, label="等しい個数")
    ax.set_yticks(y, [z["setting"] for z in rows]); ax.set(xlim=(0, 1), ylim=(-.6, len(rows) - .4), xlabel="すき間の散らばり（目盛り）"); ax.legend(frameon=False, loc="lower left"); ax.set_title("等しい個数の散らばりは、±4の等分となら小さくなる"); save(fig, "a3274_by_setting.png", SRC + "。右の数字は、等しい幅から見た等しい個数の散らばり")

    fig, ax = plt.subplots(figsize=(8.4, 4.8)); five = [rows[1], rows[0], rows[2], rows[3], rows[4]]
    ax.plot([z["left_even_pct"] for z in five], [z["sd_even"] for z in five], color=BLUE, marker="o", ms=8, lw=1.2, label="等しい幅の5組（等分する範囲を変える）")
    for z, n, o in zip(five, ("±1.5", "±2", "±2.5", "±3", "±4"), ((8, 4), (10, 4), (-14, -20), (-26, -20), (8, 4))): ax.annotate(n, (z["left_even_pct"], z["sd_even"]), xytext=o, textcoords="offset points", fontsize=10)
    ax.plot(0, rows[0]["sd_rank"], ls="none", marker="s", ms=10, color=ORANGE, clip_on=False, label="等しい個数の5組"); ax.set(xlim=(0, 16), ylim=(0, .8), xlabel="相手がなくて残る割合（%）", ylabel="すき間の散らばり（目盛り）"); ax.legend(frameon=False, loc="lower left"); ax.set_title("5組の散らばりと残りを並べて見る"); save(fig, "a3274_sd_and_left.png", SRC + "。軸の散らばりは1.3")


if __name__ == "__main__":
    main()
