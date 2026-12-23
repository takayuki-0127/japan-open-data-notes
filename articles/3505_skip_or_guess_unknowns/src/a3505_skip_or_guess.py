"""3505 12項目のうち3つが分からないとき、飛ばして照らすのと、当てずっぽうで答えて照らすのとで、当たる割合は何ポイント違うのか？（図鑑の引き方）

共通の場（場の種3501）を使い、分からない項目と当てずっぽうの答えだけを、この場面の乱数（種3505）で決める。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3505。乱数の種 3501・3505）"
REMAKE = [350101, 350102, 350103, 350104, 350105]
RIGHT = [50, 60, 65, 70, 75, 80, 85, 90, 95, 100]   # 見当の正しさ（％）


def b3(v, scale=100.0):
    return [float(x) for x in band(v, scale)]


def d3(a, b):
    return b3(np.asarray(a, float) - np.asarray(b, float))


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(**kw):
    """値・幅の下・幅の上の3つ組を、表の3列にする"""
    out = {}
    for k, v in kw.items():
        if isinstance(v, list):
            out[k], out[k + "_lo"], out[k + "_hi"] = v
        else:
            out[k] = v
    return out


def span(rows, key):
    """作り直し5通りの、いちばん小さい値と大きい値"""
    v = [r[key][0] for r in rows]
    return [min(v), max(v)]


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def bars(ax, x, vals, nd=3, off=1.0, fs=9, **kw):
    """棒と幅の線と値の文字"""
    m = [v[0] for v in vals]
    ax.bar(x, m, yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], error_kw={"elinewidth": 1, "ecolor": INK, "capsize": 2}, **kw)
    for xi, v in zip(x, vals):
        ax.text(xi, v[2] + off, f"{round_half_up(v[0], nd):.{nd}f}", ha="center", va="bottom", fontsize=fs)
def hits(f, a, items=ITEMS, use=None):
    return nearest(gaps(f["table"], a, items, use), f["pick"]) == f["who"]


def unknowns(e):
    """分からない項目を選ぶ順位［表×回×12］と、当てずっぽうの答えに使う乱数［表×回×24］"""
    g = np.random.default_rng([e, 5]); z = g.random((TABLES, ASKS, ITEMS)); u = g.random((TABLES, ASKS, ITEMS_MAX))
    return np.argsort(np.argsort(z, -1), -1), u


def hide_first(rank, n):
    h = np.zeros(rank.shape[:2] + (ITEMS_MAX,), bool); h[..., :ITEMS] = rank < n
    return h


def two_ways(f, u, hide, rate, right=.5, items=ITEMS):
    """飛ばす、見当で答える（right は見当の正しさ）。どちらも同じ種・同じ答え間違い"""
    a = answers(f, rate)
    return hits(f, a, items, ~hide), hits(f, np.where(hide, truth(f) ^ (u >= right), a), items)


def main():
    out = {"field_check": check()}
    f = make_field(); rank, u = unknowns(3505)
    rows, per = [], {}
    out["by_unknown"] = {}
    for p in (5, 10):
        full = hits(f, answers(f, p / 100)); out["by_unknown"][p] = {}
        for n in range(1, 7):
            s, g = two_ways(f, u, hide_first(rank, n), p / 100)
            r = {"skip": b3(s), "guess": b3(g), "gap": d3(s, g), "all_known": b3(full), "down_by_skip": d3(full, s), "down_by_guess": d3(full, g)}
            out["by_unknown"][p][n] = r; rows.append(flat(miss_pct=p, unknown=n, **r))
            if n == 3:
                per[f"skip_{p}"], per[f"guess_{p}"], per[f"all_known_{p}"] = (100 * v.mean(1) for v in (s, g, full))
    wcsv(RES / "by_unknown.csv", rows)
    wcsv(DATA / "per_table.csv", [{"table": i + 1, **{k: float(v[i]) for k, v in per.items()}} for i in range(TABLES)])

    # 見当の正しさを変える（3つが分からないとき）
    rows, out["by_right"] = [], {}
    for p in (5, 10):
        out["by_right"][p] = {}
        for c in RIGHT:
            s, g = two_ways(f, u, hide_first(rank, 3), p / 100, c / 100)
            r = {"skip": b3(s), "guess": b3(g), "gap": d3(s, g)}
            out["by_right"][p][c] = r; rows.append(flat(miss_pct=p, guess_right_pct=c, **r))
    wcsv(RES / "by_right.csv", rows)

    # ほかの置き方（答え間違い5%・3つが分からない）
    other = {}
    for name, js in (("items_1_to_3", [0, 1, 2]), ("items_10_to_12", [9, 10, 11])):
        h = np.zeros((TABLES, ASKS, ITEMS_MAX), bool); h[..., js] = True
        s, g = two_ways(f, u, h, .05); other[name] = {"skip": b3(s), "guess": b3(g), "gap": d3(s, g)}
    s, g = two_ways(f, u, hide_first(rank, 3), .05, items=24); other["match_24_items"] = {"skip": b3(s), "guess": b3(g), "gap": d3(s, g)}
    out["other_ways"] = other
    wcsv(RES / "other_ways.csv", [flat(way=k, **v) for k, v in other.items()])

    # 場の作り直し5通り
    rem = {5: [], 10: []}
    for s0 in REMAKE:
        fr = make_field(s0); rk, ur = unknowns(s0); h = hide_first(rk, 3)
        for p in (5, 10):
            s, g = two_ways(fr, ur, h, p / 100); g8 = two_ways(fr, ur, h, p / 100, .8)[1]; g7 = two_ways(fr, ur, h, p / 100, .7)[1]
            rem[p].append({"seed": s0, "skip": b3(s), "guess": b3(g), "gap": d3(s, g), "gap_right70": d3(s, g7), "gap_right80": d3(s, g8)})
    out["remake"] = rem
    out["remake_span"] = {p: {k: span(rem[p], k) for k in ("skip", "guess", "gap", "gap_right70", "gap_right80")} for p in rem}
    (RES / "a3505_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 図1：3つが分からないとき ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for k, p in enumerate((5, 10)):
        r = out["by_unknown"][p][3]
        for j, (key, c, lab) in enumerate((("all_known", BLUE, "12項目とも分かる"), ("skip", GREEN, "分からない3つを飛ばす"), ("guess", GRAY, "分からない3つを当てずっぽうで答える"))):
            bars(ax, [k * 4 + j], [r[key]], color=c, width=.8, hatch="//" if p == 10 else None, edgecolor="white", label=lab if k == 0 else None)
    ax.set_xticks([1, 5]); ax.set_xticklabels(["答え間違い5%", "答え間違い10%（斜線）"]); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("名前の当たり（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=1)
    ax.set_title("半々の当てずっぽうなら、飛ばす方が当たる（64種・12項目）")
    save(fig, "a3505_skip_vs_guess.png", SRC)

    # ---- 図2：見当の正しさ ----
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3), sharey=True)
    for ax, p in zip(axes, (5, 10)):
        r = out["by_right"][p]
        ax.axhline(r[50]["skip"][0], color=GREEN, lw=2.2, label="飛ばす")
        ax.plot(RIGHT, [r[c]["guess"][0] for c in RIGHT], "o-", color=GRAY, lw=2, ms=5, label="見当で答える")
        ax.set_title(f"答え間違い{p}%"); ax.set_xlabel("見当の正しさ（%）。50は当てずっぽう"); ax.set_xticks(range(50, 101, 10))
        ax.set_ylim(0, 100)
        for c in (70, 80):
            v = r[c]["gap"][0]; ax.annotate(f"{c}%：飛ばす方が\n{abs(round_half_up(v, 3)):.3f}ポイント{'高い' if v > 0 else '低い'}", (c, r[c]["guess"][0]), xytext=(c - 13 if c == 70 else c - 3, r[c]["guess"][0] + (13 if c == 70 else -23)),
                                                fontsize=8.5, arrowprops={"arrowstyle": "-", "color": INK, "lw": .8})
    axes[0].set_ylabel("名前の当たり（%）"); axes[0].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("見当の正しさが7割台のとき、2つの高さが入れかわる（3つが分からないとき）", y=1.0); fig.tight_layout()
    save(fig, "a3505_guess_right.png", SRC)

    # ---- 図3：分からない項目の数 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2), sharey=True)
    for ax, p in zip(axes, (5, 10)):
        r = out["by_unknown"][p]; x = [0] + list(r); full = r[1]["all_known"][0]
        ax.plot(x, [full] + [v["skip"][0] for v in r.values()], "o-", color=GREEN, lw=2, label="飛ばす")
        ax.plot(x, [full] + [v["guess"][0] for v in r.values()], "s-", color=GRAY, lw=2, label="当てずっぽう（半々）")
        ax.plot([0], [full], "o", color=BLUE, ms=8, zorder=3, label="12項目とも分かる")
        ax.set_title(f"答え間違い{p}%"); ax.set_xlabel("分からない項目の数（12項目のうち）"); ax.set_ylim(0, 100)
    axes[0].set_ylabel("名前の当たり（%）"); axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("飛ばしても、分からない項目が増えれば当たりは下がる", y=1.0); fig.tight_layout()
    save(fig, "a3505_by_unknown.png", SRC)


if __name__ == "__main__":
    main()
