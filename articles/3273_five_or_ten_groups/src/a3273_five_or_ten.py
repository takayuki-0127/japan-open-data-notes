"""3273 寸法を5組に分けるのと10組に分けるのとで、すき間の散らばりは何分の1になり、相手がなくて残る部品は何ポイント増えるのか？（部品の相手選び）

共通の場（場の種3273）の穴と軸を、組の数と等分する範囲を変えて分け、同じ番号の組どうしで組む。残る割合は、個数がとても多いときの式の値と、
数えた値との差（偶然の食い違いの分）に分ける。場面の乱数は使わない。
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


def even(H, A, g, reach=2.0):
    c = even_cuts(g, reach); return pair_up(H, A, by_cuts(H, c), by_cuts(A, c), g)


def rule(g, reach=2.0, q=SD_SHAFT):
    c = even_cuts(g, reach); return formula(slices(c, SD_HOLE), slices(c, q))


def left_only(H, A, g, reach=2.0):
    """残る割合だけ（%、回ごと）"""
    c = even_cuts(g, reach); n = H.shape[1]
    return 100 * np.maximum(counts(by_cuts(H, c), g).astype(int) - counts(by_cuts(A, c), g), 0).sum(1) / n


def versus(H, A, a=5, b=10):
    P, Q = even(H, A, a), even(H, A, b); d = left_pct(Q) - left_pct(P)
    return P, Q, boot_band(lambda *x: sd_of(*x[:3]) / sd_of(*x[3:]), *gap_sums(P), *gap_sums(Q)), d


def main():
    out = {"field_check": checked()}; H, A = make_field()
    P, Q, r, d = versus(H, A); assert (d > -1e-9).all()      # 5組の境は全部10組の境に入るので、どの回でも10組の残りは減らない
    out["main"] = {"sd5": boot_band(sd_of, *gap_sums(P)), "sd10": boot_band(sd_of, *gap_sums(Q)), "one_over": r, "left5": mean_band(left_pct(P)), "left10": mean_band(left_pct(Q)),
                   "left_up": mean_band(d), "rule5": rule(5), "rule10": rule(10), "rule_one_over": rule(5)["sd"] / rule(10)["sd"], "lots_same_left_pct": float(100 * (np.abs(d) < 1e-9).mean())}
    groups = []
    for g, X in ((5, P), (10, Q)):
        e = np.r_[-np.inf, even_cuts(g), np.inf]; ph, pa = slices(even_cuts(g), SD_HOLE)[:, 0], slices(even_cuts(g), SD_SHAFT)[:, 0]
        for k in range(g):
            z = X["gap"][X["group"] == k]; h = np.maximum(X["nh"][:, k].astype(int) - X["na"][:, k], 0).mean() / 10; f = 100 * max(ph[k] - pa[k], 0)
            groups.append({"groups": g, "group": k + 1, "from": float(e[k]), "to": float(e[k + 1]), "sd": float(z.std()), "mean_gap": float(z.mean()), "pairs_pct": float(100 * X["made"][:, k].sum() / X["made"].sum()),
                           "holes_left_pct": float(h), "rule_left_pct": float(f), "by_chance_pct": float(h - f)})
    out["by_group"] = [{k: (None if v in (np.inf, -np.inf) else v) for k, v in x.items()} for x in groups]; write(RES / "by_group.csv", groups); P = Q = X = None

    # 組の数と等分する範囲
    rows = []
    for T in (1.5, 2.0, 2.5, 3.0, 4.0):
        for g in (2, 3, 4, 5, 6, 8, 10, 20):
            X = None; X = even(H, A, g, T); f = rule(g, T); l = left_pct(X).mean()
            rows.append({"reach": T, "groups": g, "sd": sd(X), "rule_sd": f["sd"], "left_pct": float(l), "rule_left_pct": f["left_pct"], "by_chance_pct": float(l - f["left_pct"])})
    X = None; out["by_reach"] = rows; write(RES / "by_reach.csv", rows); L = lambda g, T: left_only(H, A, g, T)
    out["turn"] = {"reach3_from3_to5": mean_band(L(5, 3) - L(3, 3)), "reach4_from8_to10": mean_band(L(10, 4) - L(8, 4)), "reach2_from3_to5": mean_band(L(5, 2) - L(3, 2)),
                   "from5_to10": [{"reach": T, "left_up": mean_band(L(10, T) - L(5, T))} for T in (1.5, 2.0, 2.5, 3.0, 4.0)]}

    # 1度に組む数を増やす（同じ部品を続けて1つの回にまとめる）
    rows = []
    for n in (1000, 5000, 20000, 100000):
        h, a = H.reshape(-1, n), A.reshape(-1, n); x, y = left_only(h, a, 5), left_only(h, a, 10); m = mean_band(y - x)
        rows.append({"parts": n, "lots": len(h), "left5": float(x.mean()), "left10": float(y.mean()), "left_up": m[0], "left_up_low": m[1], "left_up_high": m[2]})
    out["by_parts"] = rows; write(RES / "by_parts.csv", rows)
    B = A / SD_SHAFT; P, Q, r, d = versus(H, B); out["same_spread"] = {"sd5": sd(P), "sd10": sd(Q), "one_over": r, "left5": float(left_pct(P).mean()), "left10": float(left_pct(Q).mean()), "rule5": rule(5, q=1.0)["left_pct"], "rule10": rule(10, q=1.0)["left_pct"]}
    P = Q = B = H = A = None; out["remake"] = []
    for s in REMAKES:
        P = Q = None; P, Q, r, d = versus(*make_field(s)); out["remake"].append({"seed": s, "sd5": sd(P), "sd10": sd(Q), "one_over": r[0], "left5": float(left_pct(P).mean()), "left10": float(left_pct(Q).mean()), "left_up": float(d.mean())})
    P = Q = None; json.dump(out, open(RES / "a3273_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write(DATA / "left_rule_and_chance.csv", [{k: x[k] for k in ("reach", "groups", "left_pct", "rule_left_pct", "by_chance_pct")} for x in out["by_reach"]])

    two = [x for x in out["by_reach"] if x["reach"] == 2.0]; x = np.arange(len(two)); names = ["%d組" % r["groups"] for r in two]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    b = ax[0].bar(x, [r["sd"] for r in two], color=BLUE, width=.62, label="数えた値"); ax[0].bar_label(b, [say(r["sd"], 3) for r in two], padding=2, fontsize=9)
    ax[0].set(xticks=x, xticklabels=names, ylim=(0, 1.2), ylabel="すき間の散らばり（目盛り）"); ax[0].set_title("すき間の散らばり"); ax[0].legend(frameon=False)
    b = ax[1].bar(x, [r["left_pct"] for r in two], color="white", edgecolor=BLUE, lw=1.6, width=.62, label="数えた値"); ax[1].bar_label(b, [say(r["left_pct"], 2) for r in two], padding=7, fontsize=9)
    ax[1].plot(x, [r["rule_left_pct"] for r in two], ls="none", marker="D", color=GRAY, ms=7, clip_on=False, zorder=5, label="式の値（個数がとても多いとき）")
    ax[1].set(xticks=x, xticklabels=names, ylim=(0, 20), ylabel="相手がなくて残る割合（%）"); ax[1].set_title("残る部品"); ax[1].legend(frameon=False, loc="upper left", fontsize=9.5)
    fig.suptitle("組を増やすと散らばりは縮み、残りは3〜4組で大半が出る", fontsize=13); fig.tight_layout(); save(fig, "a3273_by_groups.png", SRC + "。−2〜+2を等分")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, gridspec_kw={"width_ratios": [1, 1.7]})
    for q, g in zip(ax, (5, 10)):
        v = [r["sd"] for r in groups if r["groups"] == g]; b = q.bar(range(1, g + 1), v, color=BLUE, width=.7); q.bar_label(b, [say(z, 3) for z in v], padding=2, fontsize=9)
        q.axhline(out["main"]["sd%d" % g][0], color=INK, ls=":", lw=1.4, label="全部まとめた散らばり %s" % say(out["main"]["sd%d" % g][0], 4)); q.set(xticks=range(1, g + 1), xlabel="組の番号（小さい寸法から）", ylim=(0, .95)); q.set_title("%d組" % g); q.legend(frameon=False, loc="upper center")
    ax[0].set_ylabel("組ごとの、すき間の散らばり（目盛り）"); fig.suptitle("内側の組は幅を半分にすると半分に縮み、両端の組はあまり縮まない", fontsize=13); fig.tight_layout(); save(fig, "a3273_by_group.png", SRC + "。−2〜+2を等分し、外側は両端の組に入れる")

    fig, ax = plt.subplots(figsize=(8.6, 4.8)); G = (2, 3, 4, 5, 6, 8, 10, 20)
    for T, ls, mk in ((1.5, ":", "s"), (2.0, "-", "o"), (3.0, "--", "^"), (4.0, "-.", "v")):
        v = [r["left_pct"] for r in out["by_reach"] if r["reach"] == T]; ax.plot(range(8), v, color=BLUE, ls=ls, marker=mk, ms=6, mfc=BLUE if T == 2 else "white", lw=2.2 if T == 2 else 1.5, label="−%g〜+%gを等分" % (T, T))
    ax.set(xticks=range(8), xticklabels=["%d組" % g for g in G], ylim=(0, 21), ylabel="相手がなくて残る割合（%）", xlabel="組の数"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("組を増やすと残りが減る所もある（±3の3組→5組）"); save(fig, "a3273_by_reach.png", SRC)


if __name__ == "__main__":
    main()
