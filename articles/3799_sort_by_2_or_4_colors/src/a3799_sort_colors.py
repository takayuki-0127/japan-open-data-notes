"""3799 先に色で2つ・4つの山に分けてから組を作ると、机のいちばん多い枚数と見比べる回数は、分けないときの何%ずつか（靴下の片割れ）

分ける前と同じ取り出す順のまま、色の山を1つずつ片付ける。左右は必ず同じ色の山に入る。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (draw_order, fold, by_color, mean_band, ratio_band, q_inv, field_check, rounded, FIELD_EXPECTED, FIELD_SEED,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3799）。架空の靴下20組・40枚を20,000回片付け、乱数の種 3789"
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


EVEN = {"2": (10, 10), "4": (5,) * 4}
OTHER = {"2色（13組・7組）": (13, 7), "4色（11・5・3・1組）": (11, 5, 3, 1), "10色（2組ずつ）": (2,) * 10}
RULES = {"相手が少し近くにかたまる（強さ0.3）": dict(near=.3), "相手がかなり近くにかたまる（強さ0.6）": dict(near=.6), "どの組も1枚目が全部先に出る": dict(left_first=True)}


def work(sizes):
    """見比べる回数の平均（式）：山ごとの 組の数×(組の数＋1)÷2 の合計"""
    return sum(i * (i + 1) / 2 for i in sizes)


def scene(k=0, splits=EVEN, **kw):
    o = draw_order(FIELD_SEED * 100 + k if k else FIELD_SEED, **kw); f = fold(o); b, top = f["compare"], f["peak"]
    out = {"one": {"compare": mean_band(b), "peak": mean_band(top), "peak_q": qs(top), "compare_q": qs(b)}}; raw = {"1": (b, top)}
    for n, z in splits.items():
        c, p = by_color(o, z); raw[n] = (c, p); g = (b.mean() - c.mean()) / 40
        out[n] = {"compare": mean_band(c), "compare_pct": [100 * x for x in ratio_band(c, b)], "peak": mean_band(p), "peak_pct": [100 * x for x in ratio_band(p, top)], "peak_q": qs(p), "compare_q": qs(c), "with_moves": mean_band(c + 80), "with_moves_pct": [100 * x for x in ratio_band(c + 80, b + 40)],
                  "break_even_per_sock": float(g), "more_compare_runs_pct": 100 * float((c > b).mean()), "more_with_moves_runs_pct": 100 * float((c + 80 > b + 40).mean()), "same_or_more_peak_runs_pct": 100 * float((p >= top).mean())}
        if not kw:                                           # 式が当てはまるのは、でたらめな順のときだけ
            out[n] |= {"formula_compare": work(z), "formula_pct": 100 * work(z) / work((20,)), "formula_break_even": (work((20,)) - work(z)) / 40}
    return out, raw


def main():
    out = {"field_check": checked()}; m, raw = scene(splits=EVEN | OTHER); out["main"] = {k: m[k] for k in ("one", "2", "4")}; out["other_splits"] = {k: m[k] for k in OTHER}
    o = draw_order(); first = {}
    for n, z in EVEN.items():                                # 山を1つだけ見たときの、いちばん多い枚数
        s = np.arange(40) // 2 < z[0]; first[n] = mean_band(fold(o, take=np.broadcast_to(s, o.shape))["peak"])
    out["first_pile_peak"] = first; out["ten_colors_peak_under_2_pct"] = 100 / 3 ** 10   # 2組の山の2枚目がすぐ合う見込みは3分の1（式）
    out["remake"] = {str(k): scene(k)[0] for k in REMAKE}; out["rules"] = {n: scene(**kw)[0] for n, kw in RULES.items()}
    dump(out, "a3799_main.json")
    rows = [("主な場", out["main"])] + list(out["rules"].items()) + [("作り直し" + k, x) for k, x in out["remake"].items()]
    wcsv(RES / "places.csv", [{"rule": n, "colors": c, "peak_one_pile": x["one"]["peak"][0], "peak_split": x[c]["peak"][0], "peak_pct": x[c]["peak_pct"][0], "compare_one_pile": x["one"]["compare"][0], "compare_split": x[c]["compare"][0], "compare_pct": x[c]["compare_pct"][0], "with_moves_pct": x[c]["with_moves_pct"][0], "break_even_per_sock": x[c]["break_even_per_sock"]} for n, x in rows for c in EVEN])
    wcsv(RES / "splits.csv", [{"split": n, "peak": x["peak"][0], "peak_pct": x["peak_pct"][0], "compare": x["compare"][0], "compare_pct": x["compare_pct"][0], "formula_compare": x["formula_compare"], "formula_pct": x["formula_pct"], "break_even_per_sock": x["break_even_per_sock"]} for n, x in [("2色（10組ずつ）", m["2"]), ("4色（5組ずつ）", m["4"])] + list(out["other_splits"].items())])
    wcsv(DATA / "peak_spread.csv", [{"peak": t, **{f"runs_{n}_piles": int((raw[n][1] == t).sum()) for n in ("1", "2", "4")}} for t in range(1, 21)])
    look = {"1": dict(color=BLUE), "2": dict(color="white", edgecolor=ORANGE, lw=2), "4": dict(color=ORANGE)}; name = ["分けない", "2つに分ける", "4つに分ける"]
    # ---- 図1 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5))
    for ax, q, u, t, top in ((axes[0], "peak", "枚", "机のいちばん多い枚数", 14.5), (axes[1], "compare", "回", "見比べる回数（1回の片付け）", 255)):
        for i, n in enumerate(("1", "2", "4")):
            b = m["one"][q] if n == "1" else m[n][q]; ax.bar(i, b[0], width=.6, **look[n]); ax.errorbar(i, b[0], yerr=err(b), color=INK, lw=1.2, capsize=4); ax.text(i, b[0] + top * .02, f"{b[0]:.1f}{u}" + ("" if n == "1" else f"\n（{m[n][q + '_pct'][0]:.1f}%）"), ha="center", va="bottom")
        one = m["one"][q][0]; ax.plot([.62, 1.38], [one / 2] * 2, color=INK, ls=":", lw=1.6, label="分けた数で割った見込み\n（半分・4分の1）"); ax.plot([1.62, 2.38], [one / 4] * 2, color=INK, ls=":", lw=1.6); ax.set_xticks(range(3)); ax.set_xticklabels(name); ax.set_ylim(0, top); ax.set_title(t); ax.set_ylabel(f"平均（{u}）"); ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    fig.tight_layout(); save(fig, "a3799_two_measures.png", SRC + "。細い縦線は平均の幅")
    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); w = np.linspace(0, 5, 101)
    ax.plot(w, np.full(101, work((20,))), color=BLUE, lw=2.2, label="分けない（210回）"); ax.plot(w, work(EVEN["2"]) + 40 * w, color=ORANGE, lw=2, ls="--", label="2つに分ける（110回＋分ける手間）"); ax.plot(w, work(EVEN["4"]) + 40 * w, color=ORANGE, lw=2.2, label="4つに分ける（60回＋分ける手間）")
    for g, t in ((2.5, "2.5回分"), (3.75, "3.75回分")):
        ax.plot(g, 210, "o", color=BROWN, ms=9); ax.text(g + .06, 196, t, color=INK, va="top", fontsize=10.5)
    ax.set_xlim(0, 5); ax.set_ylim(0, 330); ax.set_xlabel("靴下1枚を色で分ける手間（見比べ何回分か）"); ax.set_ylabel("見比べる回数に直した合計（回）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("分ける手間が大きいと、分けない方が少なくなる（式どおり）"); save(fig, "a3799_break_even.png", "出典：作成者が置いた架空の靴下20組・40枚（記事3799）。見比べる回数の平均の式から引いた線")
    # ---- 図3 ----
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharey=True); rs = [("主な場", out["main"])] + list(out["rules"].items())
    lab = [n for n, _ in rs] + list(OTHER)
    for ax, q, t in ((axes[0], "peak_pct", "机のいちばん多い枚数"), (axes[1], "compare_pct", "見比べる回数")):
        for i, (n, x) in enumerate(rs):
            c = BLUE if i == 0 else GRAY
            ax.plot(x["2"][q][0], i, "o", mfc="white", mec=c, mew=2, ms=9, label="2つに分ける" if i == 0 else None); ax.plot(x["4"][q][0], i, "o", color=c, ms=9, label="4つに分ける" if i == 0 else None)
            for n2 in EVEN: ax.text(x[n2][q][0], i - .33, f"{x[n2][q][0]:.1f}", ha="center", va="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=1))
        for j, n in enumerate(OTHER):
            v = m[n][q][0]; ax.plot(v, 4 + j, "D", color=BROWN, ms=7, label="分け方を変える" if j == 0 else None); ax.text(v, 4 + j - .33, f"{v:.1f}", ha="center", va="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=1))
        ax.set_xlim(0, 80); ax.set_xlabel("分けないときの何%か"); ax.set_title(t); ax.axvline(50, color=INK, ls=":", lw=1, zorder=0); ax.axvline(25, color=INK, ls=":", lw=1, zorder=0)
    axes[0].set_yticks(range(7)); axes[0].set_yticklabels(lab); axes[0].set_ylim(6.5, -.7); axes[1].legend(frameon=False, loc="lower right", fontsize=9.5); fig.tight_layout(); save(fig, "a3799_places.png", SRC + "。点線は半分と4分の1")


if __name__ == "__main__":
    main()
