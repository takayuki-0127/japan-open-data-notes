"""3798 机に並ぶ片方がいちばん多くなるのは40枚のうち何枚目を取り出した時で、そのとき、できている組は20組の何割か（靴下の片割れ）

同じ最多の枚数に何度かなる回は、初めてなった時をとる。最後になった時も並べて数える。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_order, desk_path, peak_exact, mean_band, q_inv, field_check, rounded, FIELD_EXPECTED, FIELD_SEED, RUNS,
                    RES, DATA, save, BLUE, GRAY, GREEN, INK, LIGHT, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3798）。架空の靴下20組・40枚を20,000回片付け、乱数の種 3789"
REMAKE = (1, 2, 3, 4, 5)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out, name):
    (RES / name).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0])
        w.writerows([[f"{v:.6f}" if isinstance(v, float) else v for v in x.values()] for x in rows])


def qs(v):
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def err(b):
    """値・幅の下・幅の上 → 図の縦線の長さ"""
    return [[b[0] - b[1]], [b[2] - b[0]]]


RULES = {"相手が少し近くにかたまる（強さ0.3）": dict(near=.3), "相手がかなり近くにかたまる（強さ0.6）": dict(near=.6), "どの組も1枚目が全部先に出る": dict(left_first=True)}


def look(d):
    """机の枚数［回×枚］から、初めて・最後に最多になった時と、そのときできている組（%は組の数に対する割合）"""
    N = d.shape[1]; m = d.max(1); a = d.argmax(1) + 1; z = N - d[:, ::-1].argmax(1); p, q = (a - m) / 2, (z - m) / 2
    return {"first": mean_band(a), "last": mean_band(z), "first_pct_of_all": mean_band(a * 100 / N), "last_pct_of_all": mean_band(z * 100 / N), "pairs": mean_band(p), "last_pairs": mean_band(q),
            "pairs_pct": mean_band(p * 200 / N), "last_pairs_pct": mean_band(q * 200 / N), "peak": float(m.mean()), "times": mean_band((d == m[:, None]).sum(1))}, m, a, z


def main():
    out = {"field_check": checked()}; d = desk_path(draw_order()); x, m, a, z = look(d); out["main"] = x; p, q = (a - m) / 2, (z - m) / 2
    out["spread"] = {"first_q": qs(a), "last_q": qs(z), "pairs_q": qs(p), "last_pairs_q": qs(q), "first_13_24_pct": 100 * float(((a >= 13) & (a <= 24)).mean()), "peak_at_20_pct": 100 * float((d[:, 19] == m).mean()), "first_before_20_pct": 100 * float((a < 20).mean()), "first_is_20_pct": 100 * float((a == 20).mean()),
                     "first_after_20_pct": 100 * float((a > 20).mean()), "only_once_pct": 100 * float((a == z).mean()), "pairs_4_or_more_pct": 100 * float((p >= 4).mean()), "last_pairs_4_or_more_pct": 100 * float((q >= 4).mean()), "pairs_10_or_more": int((q >= 10).sum())}
    avg = d.mean(0); f = peak_exact()[1]; k = np.arange(1, 41)
    out["mean_curve"] = {"peak_at": int(avg.argmax()) + 1, "peak": float(avg.max()), "formula_peak": float(f.max()), "formula_peak_at": int(f.argmax()) + 1, "pairs_at20_pct": mean_band((20 - d[:, 19]) * 2.5), "formula_pairs_at20_pct": float((20 - f[19]) * 2.5),
                         "half_pairs_at": int(np.nonzero((k - f) / 2 >= 10)[0][0]) + 1, "half_pairs_formula": [float((k[i] - f[i]) / 2) for i in (27, 28)]}
    out["remake"] = {str(i): look(desk_path(draw_order(FIELD_SEED * 100 + i)))[0] for i in REMAKE}
    out["rules"] = {n: look(desk_path(draw_order(**kw)))[0] for n, kw in RULES.items()}
    out["kinds"] = {f"柄が{c}種類": look(desk_path(draw_order(), c))[0] for c in (10, 5)}
    out["pairs"] = {f"{n}組": look(desk_path(draw_order(pairs=n)))[0] for n in (10, 40)}
    e = int(np.nonzero((m == 12) & (a == 18))[0][0]); out["example_run"] = {"run": e + 1, "peak": int(m[e]), "first": int(a[e]), "last": int(z[e]), "pairs": float(p[e])}
    dump(out, "a3798_main.json")
    rows = [("主な場", x)] + list(out["pairs"].items()) + list(out["kinds"].items()) + list(out["rules"].items()) + [("作り直し" + i, y) for i, y in out["remake"].items()]
    wcsv(RES / "places.csv", [{"rule": n, "first": y["first"][0], "last": y["last"][0], "first_pct_of_all": y["first_pct_of_all"][0], "last_pct_of_all": y["last_pct_of_all"][0], "pairs_pct_at_first": y["pairs_pct"][0], "pairs_pct_at_last": y["last_pairs_pct"][0], "peak": y["peak"], "times_at_peak": y["times"][0]} for n, y in rows])
    wcsv(DATA / "by_draw.csv", [{"drawn": int(t), "runs_first_peak": int((a == t).sum()), "runs_last_peak": int((z == t).sum()), "mean_desk": float(avg[t - 1]), "formula_desk": float(f[t - 1]), "mean_pairs_pct": float((t - avg[t - 1]) * 2.5), "example_desk": int(d[e, t - 1])} for t in k])
    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(9.2, 4.8)); kk = np.arange(41); ax.plot(kk, np.r_[0, d[e]], color=LIGHT, lw=2.4, label=f"1回の道筋（最多12枚・18枚目の、番号のいちばん小さい回＝{e + 1}回目）"); ax.plot(kk, np.r_[0, avg], color=BLUE, lw=2.4, label="20,000回の平均")
    ax.plot(20, avg[19], "s", color=BLUE, ms=8); ax.annotate(f"枚数を平均した山\n20枚目・{avg[19]:.1f}枚", (20, avg[19]), (22.5, 5.6), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.plot(x["first"][0], x["peak"], "o", color=INK, ms=8); ax.annotate(f"回ごとの最多の平均\n{x['first'][0]:.1f}枚目・{x['peak']:.1f}枚", (x["first"][0], x["peak"]), (22.5, 12.6), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_xlim(0, 40.3); ax.set_ylim(0, 17); ax.set_xlabel("取り出した枚数（枚目）"); ax.set_ylabel("机に並ぶ片方（枚）"); ax.legend(frameon=False, loc="upper left", fontsize=10); ax.set_title("回ごとの最多と、平均してからの山は別の所にある（この場）"); save(fig, "a3798_two_peaks.png", SRC)
    # ---- 図2 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), sharey=True)
    for ax, w, t, b in ((axes[0], a, "初めて最多になった時", x["first"]), (axes[1], z, "最後に最多になった時", x["last"])):
        ax.bar(k, np.bincount(w, minlength=41)[1:] * 100 / RUNS, color=LIGHT, width=.85); ax.axvline(b[0], color=BLUE, lw=2, label=f"平均 {b[0]:.1f}枚目"); ax.axvline(20, color=INK, ls=":", lw=1.4, label="ちょうど半分の20枚目"); ax.set_title(t); ax.set_xlabel("取り出した枚数（枚目）"); ax.set_xlim(0, 40.5); ax.set_ylim(0, 11.5); ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    axes[0].set_ylabel("回の割合（%）"); fig.tight_layout(); save(fig, "a3798_when.png", SRC)
    # ---- 図3 ----
    fig, ax = plt.subplots(figsize=(9.4, 4.7)); rs = [("主な場（20組・全部違う柄）", x)] + rows[1:8]
    for i, (n, y) in enumerate(rs):
        c = BLUE if i == 0 else BROWN if "先に出る" in n else GRAY; u, w = y["pairs_pct"][0], y["last_pairs_pct"][0]
        ax.plot([u, w], [i, i], color=c, lw=1.6); ax.plot(u, i, "o", color=c, ms=9, label="初めて最多になった時" if i == 0 else None); ax.plot(w, i, "o", mfc="white", mec=c, mew=2, ms=9, label="最後に最多になった時" if i == 0 else None); ax.text(w + 1.2, i, f"{u:.1f}% ・ {w:.1f}%", va="center", fontsize=9.5)
    ax.axvline(20, color=INK, ls=":", lw=1.2); ax.text(20.4, -.72, "2割", fontsize=9.5, va="center"); ax.set_xlim(-1.5, 60); ax.set_ylim(len(rs) - .5, -1); ax.set_yticks(range(len(rs))); ax.set_yticklabels([n for n, _ in rs]); ax.set_xlabel("机がいちばん多い時に、できている組（全部の組のうち%）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("2割に届くかは、同じ枚数で並ぶ時の決め方で変わる（この場）"); save(fig, "a3798_pairs_done.png", SRC)


if __name__ == "__main__":
    main()
