"""3164 文を止める決まりで、ページの空きの平均は数%なのに、4分の1を超えて空くページは何%あり、図が10枚から30枚に増えるとどう変わるのか？（図の送り）

図を入れるまで文を止める決まりで流し、最後のページを除いて、下の空きが10行を超える（11行以上の）ページの割合を数える。
図の枚数・線の引き方・置き方を変えて、平均の空きと並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, in_order, flow, away, inner, blank_sum, wide_blank, mean_band, ratio_band, gap_band, boot_band, round_half_up,
                    field_check, rounded, save, FIELD_EXPECTED, FIELD_SEED, DOCS, FIGS, FIGS_MAX, LINES, PAGE, DATA, RES, ORANGE, INK)


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}"


def pct(t):
    """割合の［値, 下, 上］を%にする"""
    return [100 * v for v in t]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.maximum(np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]]), 0)


def rate(F):
    """文書ごとの、離れる図の割合"""
    return away(F).mean(1)


def even_field(n=FIGS, seed=FIELD_SEED):
    """文章を n 個の等しい区間に分け、1区間に1枚ずつ説明の行を置く。高さは場と同じ"""
    u = np.random.default_rng([seed, 0]).random((DOCS, FIGS_MAX))[:, :n]; h = make_field(seed)[1]
    return 1 + np.floor((np.arange(n) + u) * LINES / n).astype(np.int64), h[:, :n]


REMAKE = (315301, 315302, 315303, 315304, 315305)      # 場を作り直すときの種
SETTINGS = (("主な場", {}, {}), ("1ページ30行", {}, dict(page=30)), ("1ページ50行", {}, dict(page=50)), ("文章300行", dict(lines=300), dict(lines=300)),
            ("文章1200行", dict(lines=1200), dict(lines=1200)), ("高さ4〜12行", dict(low=4, high=12), {}), ("高さ14〜26行", dict(low=14, high=26), {}),
            ("高さ全部14行", dict(low=14, high=14), {}), ("ちょうどは入れない", {}, dict(exact=False)))      # 名前・場の置き方・流し方
SRC = "出典：作成者が置いた架空の文書（乱数の種 3153）。"

COUNTS = (5, 10, 20, 30)
SHARES = (("5分の1", .2), ("4分の1", .25), ("10分の3", .3), ("5分の2", .4), ("半分", .5))      # ページの行の数に対する線


def one(F, page=PAGE):
    """平均の空きと、4分の1を超えて空くページ"""
    w = wide_blank(F, page=page); b = inner(F); v = F["blank"][b]; z = lambda c: pct(ratio_band((c & b).sum(1), b.sum(1))); B = F["blank"]; most = np.where(b, B, 0)
    return {**flat("blank_pct", pct(ratio_band(*blank_sum(F, page)))), **flat("wide_pct", pct(ratio_band(*w))), "no_wide_documents_pct": float(100 * (w[0] == 0).mean()), **flat("wide_pages", mean_band(w[0])), **flat("inner_pages", mean_band(w[1])),
            **flat("zero_pct", z(B == 0)), **flat("open_page_rows", ratio_band((most).sum(1), ((B > 0) & b).sum(1))), **flat("rows_in_wide_pct", pct(ratio_band((most * (most * 4 > page)).sum(1), most.sum(1)))), "largest_rows": int(v.max())}


def grow(x, y):
    """図10枚（y）から30枚（x）への、割合の増え（ポイント）と倍"""
    return {**flat("diff_pt", pct(gap_band(*x, *y))), **flat("times", boot_band(lambda a, b, c, d: (a / b) / (c / d), *x, *y))}


def main():
    out = {"field_check": check_field()}; say, high = make_field(); rows, keep, F = [], {}, {}
    for n in COUNTS:
        s, h = in_order(say, high, n); F[n] = flow(s, h, True); keep[n] = wide_blank(F[n]); G = flow(s, h)
        rows.append({"figures": n, **one(F[n]), "go_wide_pct": float(100 * np.divide(*[v.sum() for v in wide_blank(G)]))})
    r = {x["figures"]: x for x in rows}
    out["main"] = {**grow(keep[30], keep[10]), **flat("wide_pages_times", ratio_band(keep[30][0], keep[10][0])), **flat("inner_pages_times", ratio_band(keep[30][1], keep[10][1]))}
    lines = [{"line": nm, "figures": n, **flat("over_pct", pct(ratio_band(*wide_blank(F[n], t))))} for nm, t in SHARES for n in COUNTS]
    spread = [{"figures": n, "blank_rows": k, "pages_pct": float(100 * (F[n]["blank"][inner(F[n])] == k).mean())} for n in COUNTS for k in range(20)]
    rob = []
    for nm, fk, pk in SETTINGS + (("1区間に1枚ずつ", None, {}),):
        k = {}
        for n in (10, 20, 30):
            f = flow(*(even_field(n) if fk is None else in_order(*make_field(**fk), n)), True, **pk); pg = pk.get("page", PAGE); k[n] = wide_blank(f, page=pg)
            rob.append({"setting": nm, "figures": n, **flat("blank_pct", pct(ratio_band(*blank_sum(f, pg)))), **flat("wide_pct", pct(ratio_band(*k[n])))})
        out.setdefault("robust_growth", []).append({"setting": nm, **grow(k[30], k[10])})
    remake = []
    for sd in REMAKE:
        x = make_field(sd); f = {n: flow(*in_order(*x, n), True) for n in COUNTS}; k = {n: wide_blank(f[n]) for n in COUNTS}
        remake.append({"seed": sd, **{"blank_pct_%d" % n: float(100 * np.divide(*[v.sum() for v in blank_sum(f[n])])) for n in COUNTS}, **{"wide_pct_%d" % n: float(100 * k[n][0].sum() / k[n][1].sum()) for n in COUNTS}, **grow(k[30], k[10])})
    out.update(by_count=rows, by_line=lines, blank_rows=spread, robust=rob, remake=remake)
    with open(RES / "a3164_main.json", "w", encoding="utf-8") as g:
        json.dump(out, g, ensure_ascii=False, indent=1)
    write_csv(RES / "by_count.csv", rows); write_csv(RES / "by_line.csv", lines); write_csv(RES / "robust.csv", rob); write_csv(RES / "robust_growth.csv", out["robust_growth"]); write_csv(RES / "remake.csv", remake); write_csv(DATA / "blank_rows.csv", spread)
    write_csv(DATA / "wide_pages_by_document.csv", [{"document": i + 1, **{"%s_%d" % (a, n): keep[n][j][i] for n in COUNTS for j, a in enumerate(("wide", "pages"))}} for i in range(DOCS)])

    # ---- 図1：平均の空きと、4分の1を超えて空くページ ----
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.4), sharey=True); lab = ["%d枚" % n for n in COUNTS]
    for ax, k, tt in ((axes[0], "blank_pct", "ページの空きの平均\n（空いた行÷全部の行）"), (axes[1], "wide_pct", "4分の1を超えて空くページ\n（11行以上空くページ÷全部のページ）")):
        ax.bar(range(4), [x[k] for x in rows], color=ORANGE, width=.6, yerr=err(rows, k), ecolor=INK, error_kw={"elinewidth": 1}, label="図を入れるまで文を止める")
        for i, x in enumerate(rows): ax.text(i, x[k] + .3, show(x[k]) + "%", ha="center", fontsize=11)
        ax.set_xticks(range(4)); ax.set_xticklabels(lab); ax.set_xlabel("図の枚数"); ax.set_title(tt, fontsize=11.5)
    axes[0].set_ylim(0, 13); axes[0].set_ylabel("割合（%）"); axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("平均は数%でも、大きく空くページは別に数える", y=1.05, fontsize=13)
    save(fig, "a3164_mean_and_wide.png", SRC + "1ページ40行・図の高さ8〜20行。最後のページを除く。左右で割る数が違うので、倍では比べない")

    # ---- 図2：空きの行の数の分かれ方 ----
    fig, axes = plt.subplots(3, 1, figsize=(8.8, 6.6), sharex=True, sharey=True)
    for ax, n in zip(axes, (10, 20, 30)):
        v = [x["pages_pct"] for x in spread if x["figures"] == n]; ax.bar(range(1, 20), v[1:], color=ORANGE, width=.75, label="図を入れるまで文を止める"); ax.axvline(10.5, color=INK, ls=":", lw=1.4)
        ax.text(19.5, 3.05, "図%d枚：空き0のページ %s%%\n空いたページの平均 %s行" % (n, show(v[0]), show(r[n]["open_page_rows"])), ha="right", va="top", fontsize=10); ax.set_ylim(0, 3.2); ax.set_ylabel("ページの割合（%）", fontsize=9.5)
    axes[0].text(10.35, 3.05, "4分の1の線（10行まで｜11行から）", ha="right", va="top", fontsize=9); axes[0].legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0)); axes[2].set_xticks(range(1, 20)); axes[2].set_xlabel("ページの下に空いた行の数（空き0のページは、棒にせず数字で書いた）")
    fig.suptitle("図が増えると、1か所の空きの大きさでなく、空くページの数が増える", y=.97, fontsize=12.5)
    save(fig, "a3164_blank_rows.png", SRC + "1ページ40行・図の高さ8〜20行。最後のページを除く", y=.03)

    # ---- 図3：置き方ごと ----
    pick = ("主な場", "1ページ30行", "1ページ50行", "高さ4〜12行", "高さ14〜26行", "1区間に1枚ずつ"); fig, axes = plt.subplots(1, 6, figsize=(12, 4.2), sharey=True)
    for ax, nm in zip(axes, pick):
        z = [x for x in rob if x["setting"] == nm]
        ax.plot(range(3), [x["wide_pct"] for x in z], color=ORANGE, marker="o", lw=1.8, label="4分の1を超えて空くページの割合"); ax.plot(range(3), [x["blank_pct"] for x in z], color=ORANGE, marker="s", mfc="white", ls="--", lw=1.4, label="ページの空きの平均")
        up = z[2]["wide_pct"] > z[2]["blank_pct"]
        ax.text(2, z[2]["wide_pct"] + (.9 if up else -1.7), show(z[2]["wide_pct"]), ha="center", fontsize=9.5); ax.text(2, z[2]["blank_pct"] + (-1.7 if up else .9), show(z[2]["blank_pct"]), ha="center", fontsize=9.5)
        ax.set_xticks(range(3)); ax.set_xticklabels(["10", "20", "30"]); ax.set_xlim(-.4, 2.5); ax.set_title(nm, fontsize=11)
    axes[0].set_ylim(-2, 26); axes[0].axhline(0, color=INK, lw=.6); axes[0].set_yticks(range(0, 26, 5)); [q.axhline(0, color=INK, lw=.6) for q in axes[1:]]; axes[0].set_ylabel("割合（%）"); fig.text(.5, .0, "図の枚数", ha="center", fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=10, ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.07)); fig.suptitle("大きく空くページの割合は、図の高さで大きく変わる", y=1.11, fontsize=13)
    save(fig, "a3164_settings.png", SRC + "図を入れるまで文を止める決まり。4分の1の線は、1ページ30行なら7.5行、50行なら12.5行。数字は図30枚のとき", y=-0.05)


if __name__ == "__main__":
    main()
