"""3114 段落の最後の行が1語だけになる段落は、幅20字と40字でそれぞれ何%か（行の折り返し）

前から詰める決め方で数え、とても長い段落の式の値（1÷1行の語の数）と並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, wrap_front, wrap_whole, lines_of, body, mean_band, ratio_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, EVEN, SHORT, WIDTHS, DATA, RES, BLUE, ORANGE, GRAY, INK)

NO = 3114
REMAKE = (310501, 310502, 310503, 310504, 310505)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"


def show(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}"


def pct(v):
    """段落ごとの当たり外れの［%, 幅の下, 幅の上］"""
    return [100 * z for z in mean_band(v)]


def long_run(w, share=EVEN):
    """式：とても長い段落を前から詰めたときの、1行の語の数の平均。
    行の頭の語の長さが次の行の頭の語の長さに移る割合を足し上げ、落ち着いた先の割合で平均する"""
    p = np.zeros(13); p[1:] = np.array(share) / sum(share); move = np.zeros((13, 13)); count = np.zeros(13)
    for a in range(1, 13):
        at = np.zeros(w + 1); at[a] = 1             # at[c]：行の長さが c 字になることのある割合
        for c in range(a, w + 1):
            count[a] += at[c]
            for l in range(1, 13):
                if c + 1 + l <= w: at[c + 1 + l] += at[c] * p[l]
                else: move[a, l] += at[c] * p[l]
    q = p.copy()
    for _ in range(500): q = q @ move
    return float(q @ count)


def last_line(L, w, fn=wrap_front):
    """最後の行の語の数・長さ（字）と、最後の行を除く1行の語の数の材料"""
    T = lines_of(L, fn(L, w), w); at = T["m"][:, None] - 1; pick = lambda k: np.take_along_axis(T[k], at, 1)[:, 0]; b = body(T)
    return {"k": pick("k"), "chars": w - pick("room"), "words": (T["k"] * b).sum(1), "lines": b.sum(1)}


def one(L, w, share=EVEN):
    """幅 w の主な値"""
    a = last_line(L, w); k = long_run(w, share)
    return {"one_word_pct": pct(a["k"] == 1), "formula_pct": 100 / k, "formula_words_per_line": k, "words_per_line": list(ratio_band(a["words"], a["lines"])),
            "short_pct": pct(a["chars"] < w / 4), "last_chars": list(mean_band(a["chars"]))}


def pair(L, share=EVEN):
    """幅20字と40字と、同じ段落どうしの差"""
    a, b = last_line(L, 20), last_line(L, 40); x, y = a["k"] == 1, b["k"] == 1; s, t = a["chars"] < 5, b["chars"] < 10
    return {"w20": one(L, 20, share), "w40": one(L, 40, share), "gap_20_minus_40": pct(x * 1. - y), "short_gap_20_minus_40": pct(s * 1. - t)}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def bar(ax, x, b, col, nd=2, up=.8, **kw):
    ax.bar(x, b[0], color=col, **{"width": .5, **kw}); ax.plot([x, x], b[1:], color=INK, lw=1.3); ax.text(x, b[2] + up, show(b[0], nd) + "%", ha="center", fontsize=10)


def main():
    raw = field_check(); got = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}}
    L, _ = make_field(); out["main"] = pair(L)
    out["widths"] = {str(w): one(L, w) for w in WIDTHS}
    out["words_per_line_times_40_over_20"] = long_run(40) / long_run(20)
    out["whole"] = {}
    for w in WIDTHS:
        x, y = last_line(L, w)["k"] == 1, last_line(L, w, wrap_whole)["k"] == 1
        out["whole"][str(w)] = {"one_word_pct": pct(y), "gap_whole_minus_front": pct(y * 1. - x)}
    cases = {"words_80_main": out["main"], "words_40": pair(make_field(words=40)[0]), "words_160": pair(make_field(words=160)[0]), "short_words": pair(make_field(share=SHORT)[0], SHORT)}
    out["cases"] = {k: v for k, v in cases.items() if k != "words_80_main"}; out["remake"] = []
    for s in REMAKE:
        e = pair(make_field(s)[0]); out["remake"].append({"seed": s, "w20": e["w20"]["one_word_pct"][0], "w40": e["w40"]["one_word_pct"][0], "gap": e["gap_20_minus_40"][0], "short20": e["w20"]["short_pct"][0], "short40": e["w40"]["short_pct"][0]})
    out["remake_range"] = {k: [min(r[k] for r in out["remake"]), max(r[k] for r in out["remake"])] for k in out["remake"][0] if k != "seed"}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    flat = lambda n, m: {n: m[0], n + "_lo": m[1], n + "_hi": m[2]}
    row = lambda c, w, v: {"case": c, "width": w, **flat("one_word_pct", v["one_word_pct"]), "formula_pct": v["formula_pct"], "words_per_line": v["words_per_line"][0], "formula_words_per_line": v["formula_words_per_line"], **flat("short_pct", v["short_pct"])}
    write_csv(RES / "cases.csv", [row("words_80_main", w, out["widths"][str(w)]) for w in WIDTHS] + [row(c, w, v[f"w{w}"]) for c, v in out["cases"].items() for w in (20, 40)])
    a, b = last_line(L, 20)["k"], last_line(L, 40)["k"]
    write_csv(DATA / "last_line_words.csv", [{"words_in_last_line": i, "width20_paras": int((a == i).sum()), "width40_paras": int((b == i).sum())} for i in range(1, int(max(a.max(), b.max())) + 1)])

    # ---- 図1：幅ごとの割合と式の値 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    for i, w in enumerate(WIDTHS):
        v = out["widths"][str(w)]; bar(ax, i - .19, v["one_word_pct"], ORANGE, width=.36, label="数えた値（前から詰める）" if i == 0 else None)
        ax.bar(i + .19, v["formula_pct"], width=.36, color=GRAY, label="式の値（1÷1行の語の数）" if i == 0 else None); ax.text(i + .19, v["formula_pct"] + .8, show(v["formula_pct"]) + "%", ha="center", fontsize=10)
    ax.set_xticks(range(4)); ax.set_xticklabels([f"{w}字" for w in WIDTHS]); ax.set_xlabel("行の幅"); ax.set_ylabel("最後の行が1語だけの段落の割合（%）"); ax.set_ylim(0, 54)
    ax.legend(frameon=False, loc="upper right"); ax.set_title("最後の行が1語だけになる割合は、ほぼ「1÷1行の語の数」で決まる")
    save(fig, f"a{NO}_by_width.png", SRC + "1本80語。細い縦線は95%の幅。式の値はとても長い段落のもの", y=-.03)

    # ---- 図2：「1語だけ」と「短い」は向きが逆 ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.7)); M = out["main"]
    for ax, k, tt, top in zip(axs, ("one_word_pct", "short_pct"), ("最後の行が1語だけの段落", "最後の行が幅の4分の1より短い段落"), (54, 18)):
        for i, w in enumerate((20, 40)): bar(ax, i, M[f"w{w}"][k], ORANGE, up=top * .015)
        ax.set_xticks((0, 1)); ax.set_xticklabels(("幅20字", "幅40字")); ax.set_xlim(-.6, 1.6); ax.set_ylim(0, top); ax.set_title(tt, fontsize=12)
    axs[0].set_ylabel("段落の割合（%）"); fig.suptitle("1語だけは幅20字に多く、短い行は幅40字に多い", fontsize=13, y=1.02)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=ORANGE)], ["前から詰める"], frameon=False, loc="upper right", bbox_to_anchor=(.99, 1.03), fontsize=10)
    save(fig, f"a{NO}_one_word_or_short.png", SRC + "1本80語。細い縦線は95%の幅。左右で縦の目もりが違う", y=-.03)

    # ---- 図3：段落の長さと語の長さを変える ----
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.8), sharey=True); nm = {"words_40": "1本40語", "words_80_main": "1本80語\n（主な場）", "words_160": "1本160語", "short_words": "短い語が\n多い（80語）"}
    for ax, w in zip(axs, (20, 40)):
        for i, k in enumerate(nm):
            v = cases[k][f"w{w}"]; bar(ax, i, v["one_word_pct"], ORANGE, width=.56, label="数えた値（前から詰める）" if i == 0 else None)
            ax.plot((i - .36, i + .36), [v["formula_pct"]] * 2, color=GRAY, lw=3, label="式の値" if i == 0 else None)
        ax.set_xticks(range(4)); ax.set_xticklabels(nm.values(), fontsize=9.5); ax.set_title(f"幅{w}字", fontsize=12); ax.set_ylim(0, 54)
    axs[0].set_ylabel("最後の行が1語だけの段落の割合（%）"); axs[1].legend(frameon=False, loc="upper right", fontsize=10)
    fig.suptitle("段落の長さではほとんど変わらず、語の長さで変わる", fontsize=13, y=1.02); fig.subplots_adjust(wspace=.06)
    save(fig, f"a{NO}_length_and_words.png", SRC + "細い縦線は95%の幅", y=-.05)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
