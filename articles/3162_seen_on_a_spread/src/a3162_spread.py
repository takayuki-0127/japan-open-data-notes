"""3162 見開きの2ページに図と説明が一緒に見えれば離れていないと数えると、離れる図は何%から何%に減るのか？（図の送り）

流し方は変えず、数え方だけを変える。1ページ目は1枚だけで見え、2・3ページ、4・5ページが組になる見開きで、
説明と図が同じ組に入れば離れていないと数える。1・2ページ、3・4ページを組にする数え方も並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from common import (make_field, in_order, flow, away, lag, mean_band, ratio_band, round_half_up, field_check, rounded, save, FIELD_EXPECTED,
                    FIELD_SEED, DOCS, FIGS, FIGS_MAX, LINES, PAGE, DATA, RES, BLUE, ORANGE, PURPLE, LIGHT, INK)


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

SHOWN = 7                                              # 見本の図に出すページの数

def apart(F, first_alone=True):
    """説明と図が別の見開きにあるか。first_alone なら 1｜2・3｜4・5…、そうでなければ 1・2｜3・4…"""
    k = 0 if first_alone else 1; return (F["fig_page"] + k) // 2 != (F["say_page"] + k) // 2


def state(a, b):
    """説明のページ a と図のページ b：0＝同じページ、1＝ページは違うが同じ見開き、2＝見開きも違う"""
    return 0 if a == b else 1 if a // 2 == b // 2 else 2


def layout(s, h, fp):
    """1本の文書の、はじめの SHOWN ページの並び。ページごとの（上の行, 行の数, 図の番号か None）と、説明の行の場所"""
    box, line, t, q = {}, {}, 0, 0
    for p in range(1, SHOWN + 1):
        box[p] = []; used = 0
        while used < PAGE:
            if q < FIGS and fp[q] == p and s[q] <= t:
                box[p].append((used, int(h[q]), q)); used += int(h[q]); q += 1; continue
            d = int(min(PAGE - used, (s[q] if q < FIGS and fp[q] == p else LINES) - t))
            line.update({k: (p, used + int(s[k]) - t) for k in range(FIGS) if t < s[k] <= t + d}); box[p].append((used, d, None)); used += d; t += d
    return box, line


def fits(box, line, sp, fp):
    """3つの場合がそろい、図が全部見えるページにあり、説明の行の文字が重ならない文書か"""
    y = sorted(line.values()); near = any(a[0] == b[0] and b[1] - a[1] < 5 for a, b in zip(y, y[1:]))
    tight = any(not any(k is None and top + 4 <= q <= top + d for top, d, k in box[p]) for p, q in y)
    return {state(sp[k], fp[k]) for k in line} == {0, 1, 2} and all(fp[k] <= SHOWN for k in line) and not near and not tight


def one(F):
    a, x, y = rate(F), apart(F).mean(1), apart(F, False).mean(1); d = lag(F); left = F["say_page"] % 2 == 0; z = apart(F)
    cut = lambda w: pct(ratio_band((z & w).sum(1), w.sum(1)))
    return {**flat("page_pct", pct(mean_band(a))), **flat("spread_pct", pct(mean_band(x))), **flat("spread12_pct", pct(mean_band(y))), **flat("diff_pt", pct(mean_band(x - a))), **flat("left_over_pct", pct(ratio_band(x, a))),
            **flat("left_page_pct", cut(left)), **flat("right_page_pct", cut(~left)), "say_on_left_pct": float(100 * left.mean()), **flat("one_ahead_left_over_pct", cut(d == 1)),
            "one_ahead_pct": float(100 * (d == 1).mean()), "two_or_more_ahead_pct": float(100 * (d >= 2).mean())}


def main():
    out = {"field_check": check_field()}; say, high = make_field(); rob = []
    for n in (20, 10, 30):
        for nm, kw in (("先に流す", {}), ("止める", dict(stop=True)), ("先に流す・1ページ1枚まで", dict(limit=1))):
            F = flow(*in_order(say, high, n), **kw); rob.append({"setting": "主な場" if n == FIGS else "図%d枚" % n, "rule": nm, **one(F)})
            if n == FIGS and nm == "先に流す": A = F
            if n == FIGS and nm == "止める": B = F
    out["main"] = {"go": rob[0], "stop": rob[1], "one_per_page": rob[2]}
    for nm, fk, pk in SETTINGS[1:]:
        s, h = in_order(*make_field(**fk)); rob += [{"setting": nm, "rule": r, **one(flow(s, h, stop, **pk))} for r, stop in (("先に流す", False), ("止める", True))]
    for n in (20, 30):
        s, h = even_field(n); rob += [{"setting": "1区間に1枚ずつ" + "・図30枚" * (n == 30), "rule": r, **one(flow(s, h, stop))} for r, stop in (("先に流す", False), ("止める", True))]
    remake = []
    for sd in REMAKE:
        s, h = in_order(*make_field(sd)); remake += [{"seed": sd, "rule": r, **one(flow(s, h, stop))} for r, stop in (("先に流す", False), ("止める", True))]
    out.update(robust=rob, remake=remake)
    write_csv(RES / "robust.csv", rob); write_csv(RES / "remake.csv", remake)
    c = [away(A).sum(1), apart(A).sum(1), away(B).sum(1), apart(B).sum(1)]
    write_csv(DATA / "away_by_document.csv", [{"document": i + 1, "go_page": c[0][i], "go_spread": c[1][i], "stop_page": c[2][i], "stop_spread": c[3][i]} for i in range(DOCS)])

    # ---- 図1：見開きの見本（3つの場合がそろう、いちばん番号の若い文書のはじめの7ページ） ----
    s, h = in_order(say, high); doc, box, line = next(z for z in ((i, *layout(s[i], h[i], A["fig_page"][i])) for i in range(DOCS)) if fits(*z[1:], A["say_page"][z[0]], A["fig_page"][z[0]])); sp, fp = A["say_page"][doc], A["fig_page"][doc]
    out["example"] = {"document": doc + 1, "figures": [{"figure": k + 1, "say_line": int(s[doc, k]), "say_page": int(sp[k]), "figure_page": int(fp[k])} for k in sorted(line)]}
    fig, ax = plt.subplots(figsize=(10.2, 4.9)); fig.subplots_adjust(left=.01, right=.99); left = lambda p: (p - 1) * 1.06 + (p // 2) * .4
    for p in range(1, SHOWN + 1):
        for top, d, k in box[p]:
            ax.add_patch(Rectangle((left(p), -top - d), 1, d, fc=LIGHT if k is None else BLUE, ec="white", lw=.8))
            if k is not None: ax.text(left(p) + .5, -top - d / 2, "図%d" % (k + 1), ha="center", va="center", color="white", fontsize=11)
        ax.add_patch(Rectangle((left(p), -PAGE), 1, PAGE, fc="none", ec=INK, lw=1)); ax.text(left(p) + .5, 1, "%dページ" % p, ha="center", va="bottom", fontsize=10)
    for k, (p, y) in line.items():
        ax.plot([left(p) + .06, left(p) + .94], [-y + .4] * 2, color=INK, lw=1.4); ax.text(left(p) + .5, -y + .9, "図%dの説明" % (k + 1), ha="center", va="bottom", fontsize=9)
    note = ["図%d：%s" % (k + 1, ("同じページ", "ページは違うが同じ見開き", "見開きも違う")[state(sp[k], fp[k])]) for k in sorted(line)]
    ax.text(0, -PAGE - 2, "　　".join(note[:3]) + "\n" + "　　".join(note[3:]), va="top", fontsize=10.5)
    ax.legend(handles=[Patch(fc=LIGHT, label="文の行"), Patch(fc=BLUE, label="図（文を先に流す決まり）"), Line2D([], [], color=INK, lw=1.4, label="説明の行")], frameon=False, fontsize=9.5, ncol=3, loc="lower left", bbox_to_anchor=(0, .99))
    ax.set_xlim(-.05, left(SHOWN) + 1.05); ax.set_ylim(-PAGE - 9, 5); ax.axis("off"); ax.set_title("1ページ目は1枚だけ、2ページ目からは左右の2ページが組", fontsize=12.5, loc="left", y=1.1)
    save(fig, "a3162_spread_example.png", SRC + "%d本目の文書のはじめの%dページ（3つの場合がそろう例として選んだ）。1ページ40行、図20枚" % (doc + 1, SHOWN), y=.08)
    with open(RES / "a3162_main.json", "w", encoding="utf-8") as g:
        json.dump(out, g, ensure_ascii=False, indent=1)

    # ---- 図2：数え方を変える ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); m = out["main"]
    for i, (k, col) in enumerate((("go", BLUE), ("stop", ORANGE), ("one_per_page", PURPLE))):
        r = m[k]
        for d, key, fill in ((-.2, "page_pct", True), (.2, "spread_pct", False)):
            ax.bar(i + d, r[key], width=.36, color=col if fill else "white", edgecolor=col, lw=1.8, yerr=err([r], key), ecolor=INK, error_kw={"elinewidth": 1}); ax.text(i + d, r[key] + 1.4, show(r[key]) + "%", ha="center", fontsize=10.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["文を先に流す", "図を入れるまで文を止める", "先に流す・\n1ページに図は1枚まで"]); ax.set_ylim(0, 92); ax.set_ylabel("離れると数えた図の割合（%）")
    ax.legend(handles=[Patch(fc=INK, label="ページで数える（塗り）"), Patch(fc="white", ec=INK, label="見開きで数える（白抜き）")], frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("見開きで数えると約半分。ただし遠くへ離れる決まりでは2割ほどの減り", fontsize=12.5)
    save(fig, "a3162_page_or_spread.png", SRC + "図20枚・1ページ40行。1ページ目は1枚だけ、2・3ページからが組。細い線は値の幅", y=-0.05)

    # ---- 図3：説明が左か右か ----
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    for i, (k, col, nm) in enumerate((("go", BLUE, "文を先に流す"), ("stop", ORANGE, "図を入れるまで文を止める"))):
        r = m[k]
        for j, key in enumerate(("left_page_pct", "right_page_pct")):
            ax.bar(j + (i - .5) * .38, r[key], width=.35, color="white", edgecolor=col, lw=1.8, yerr=err([r], key), ecolor=INK, error_kw={"elinewidth": 1}, label=nm if j == 0 else None); ax.text(j + (i - .5) * .38, r[key] + 1.2, show(r[key], 2) + "%", ha="center", fontsize=10.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["説明が左のページ（2・4・6…）", "説明が右のページ（1・3・5…）"]); ax.set_ylim(0, 56); ax.set_ylabel("見開きでも離れる図の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("見開きで離れるかは、説明が左右どちらにあるかで分かれる", fontsize=12.5)
    save(fig, "a3162_left_or_right.png", SRC + "図20枚・1ページ40行。1枚だけで見える1ページ目は、右のページに入れた")


if __name__ == "__main__":
    main()
