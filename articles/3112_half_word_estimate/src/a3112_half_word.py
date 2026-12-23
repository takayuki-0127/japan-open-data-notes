"""3112 1行の余りを「語の長さの平均の半分」と見込むと、本当の余りの平均を何字少なく見るか（行の折り返し）

前から詰めた段落の余りの平均を数え、3つの式（語の半分、長い語に寄る分を入れた式、行の頭の語まで入れた長い段落の計算）と並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, wrap_front, wrap_whole, lines_of, room_sum, ratio_band, gap_band, mean_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, EVEN, SHORT, WIDTH, DATA, RES, ORANGE, BLUE, GRAY, INK)

NO = 3112
SAME6 = (0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0)            # 全部6字の語
SIX7 = (0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0)             # 6字か7字の語
REMAKE = (310501, 310502, 310503, 310504, 310505)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の段落2万本"


def show(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def pct(t):
    """割合の［値, 下, 上］を%にする"""
    return [100 * float(z) for z in t]


def span(rows):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [min(rows), max(rows)]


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
    """共通の場の確かめの値（場の種3105）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def write_json(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def half(share=EVEN):
    """見込み①：語の長さの平均の半分"""
    return float(np.dot(share, range(1, 13)) / sum(share) / 2)


def leaning(share=EVEN):
    """見込み②：入らない語が長い語に寄ることを入れた式。長さ×（長さ＋1）の平均÷（2×（長さの平均＋1））"""
    p = np.array(share) / sum(share); l = np.arange(1, 13)
    return float((p * l * (l + 1)).sum() / 2 / ((p * l).sum() + 1))


def long_run(w=WIDTH, share=EVEN):
    """見込み③：とても長い段落を前から詰めたときの余りの平均と、行の頭の語の平均の長さ。
    行の頭の語の長さの割合を、次の行の頭へ移す計算をくり返して落ち着かせる"""
    p = np.zeros(13); p[1:] = np.array(share) / sum(share); P = np.zeros((13, 13)); S = np.zeros((13, w + 1))
    for a in range(1, 13):
        at = np.zeros(w + 1); at[a] = 1
        for col in range(a, w + 1):
            if at[col] == 0:
                continue
            for l in range(1, 13):
                if col + 1 + l <= w:
                    at[col + 1 + l] += at[col] * p[l]
                else:
                    P[a, l] += at[col] * p[l]; S[a, w - col] += at[col] * p[l]
    q = p.copy()
    for _ in range(500):
        q = q @ P
    return float(q @ S @ np.arange(w + 1)), float(q @ np.arange(13))


def counted(L, w=WIDTH, fn=wrap_front):
    return list(ratio_band(*room_sum(lines_of(L, fn(L, w), w))))


def less(v, h):
    """見込み h が、数えた余り v より何字少ないか"""
    return [z - h for z in v]


def main():
    out = {"field_check": check_field()}; L, _ = make_field(); st = wrap_front(L); f, w_ = room_sum(lines_of(L, st)), room_sum(lines_of(L, wrap_whole(L)))
    v = counted(L); r3, head3 = long_run()
    out["main"] = {"half": half(), "leaning": leaning(), "long_paragraph": r3, "front": v, "whole": counted(L, fn=wrap_whole), "whole_minus_front": list(gap_band(*w_, *f)),
                   "half_short_by": less(v, half()), "leaning_short_by": less(v, leaning()), "long_paragraph_short_by": less(v, r3), "half_short_by_pct": 100 * (1 - half() / v[0]),
                   "steps": {"long_words_do_not_fit": leaning() - half(), "head_words": r3 - leaning(), "rest": v[0] - r3}}
    heads = np.where(st, L, 0)[:, 1:]; ok = st[:, 1:]
    out["head_word"] = {"counted_from_line2": list(ratio_band(heads.sum(1), ok.sum(1))), "all_words": list(mean_band(L.mean(1))), "long_paragraph": head3}
    hs = L[:, 1:][ok]; share = [{"length": i, "head_pct": float(100 * np.mean(hs == i)), "all_pct": float(100 * np.mean(L == i))} for i in range(1, 13)]
    out["head_share"] = share
    fields = {"どの長さも同じ割合": (L, EVEN), "短い語が多い": (make_field(share=SHORT)[0], SHORT), "全部6字": (make_field(share=SAME6)[0], SAME6), "6字か7字": (make_field(share=SIX7)[0], SIX7)}
    cases = []
    for nm, (X, s) in fields.items():
        for w in ((20, 30, 40, 60, 120) if s in (EVEN, SHORT) else (20, 30, 33, 40, 60)):
            c = counted(X, w); cases.append({"words": nm, "width": w, "half": half(s), "leaning": leaning(s), "long_paragraph": long_run(w, s)[0], "front": c, "half_short_by": less(c, half(s))})
    out["cases"] = cases
    out["words_per_paragraph"] = {str(n): counted(make_field(words=n)[0]) for n in (40, 80, 160)}
    re = [counted(make_field(s)[0])[0] - half() for s in REMAKE]; out["remake"] = {"half_short_by": span(re), "front": span([z + half() for z in re])}
    ws = list(range(20, 61)); curve = [{"width": w, "even": long_run(w)[0], "all6": long_run(w, SAME6)[0], "six_or_seven": long_run(w, SIX7)[0]} for w in ws]
    out["curve"] = curve; out["curve_span"] = {k: span([c[k] for c in curve]) for k in ("even", "all6", "six_or_seven")}
    write_json(out)
    write_csv(RES / "cases.csv", [{"words": c["words"], "width": c["width"], "half": c["half"], "leaning": c["leaning"], "long_paragraph": c["long_paragraph"], **flat("front", c["front"]), **flat("half_short_by", c["half_short_by"])} for c in cases])
    write_csv(DATA / "head_share.csv", share); write_csv(DATA / "curve_by_width.csv", curve)
    M = out["main"]

    # ---- 図1：見込みと数えた値 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); vals = [M["half"], M["leaning"], M["long_paragraph"], M["front"][0], M["whole"][0]]
    ax.bar(range(3), vals[:3], .6, color=GRAY, label="式の値"); ax.bar(3, vals[3], .6, color=ORANGE, label="数えた値：前から詰める"); ax.bar(4, vals[4], .6, color=BLUE, label="数えた値：段落全体で決める")
    for i, k in ((3, "front"), (4, "whole")):
        z = M[k]; ax.errorbar(i, z[0], yerr=[[z[0] - z[1]], [z[2] - z[0]]], color=INK, elinewidth=1, capsize=3)
    for i, z in enumerate(vals):
        ax.text(i, z + .08, show(z) + "字", ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(["① 語の長さの\n平均の半分", "② 長い語に\n寄る分を入れる", "③ 行の頭の語\nまで入れる", "前から詰める", "段落全体で\n決める"], fontsize=9.5)
    ax.set_ylim(0, 5.6); ax.set_ylabel("1行の余りの平均（字）"); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left"); ax.set_title("「半分」の見込みは、数えた余りより0.86字少ない（幅30字）")
    save(fig, "a3112_estimates.png", SRC + "。③はとても長い段落の値")

    # ---- 図2：行の頭の語の長さ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2)); x = np.arange(1, 13); H = out["head_word"]
    ax.bar(x - .2, [s["all_pct"] for s in share], .4, color="white", edgecolor=INK, label=f"全部の語（平均{show(H['all_words'][0])}字）")
    ax.bar(x + .2, [s["head_pct"] for s in share], .4, color=ORANGE, label=f"2行目からの行の頭の語（平均{show(H['counted_from_line2'][0])}字）")
    ax.set_xticks(x); ax.set_xlabel("語の長さ（字）"); ax.set_ylabel("語の割合（%）"); ax.legend(frameon=False, fontsize=9.5); ax.set_title("行の頭には、入らずに送られた長い語が多い（幅30字）")
    save(fig, "a3112_head_words.png", SRC + "。前から詰める決め方")

    # ---- 図3：語の長さがそろうと外れ方が変わる ----
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), sharey=True)
    for ax, nm, k, s in zip(axes, ("どの長さも同じ割合", "全部6字", "6字か7字"), ("even", "all6", "six_or_seven"), (EVEN, SAME6, SIX7)):
        ax.plot(ws, [c[k] for c in curve], color=GRAY, lw=1.4, marker=".", ms=4, label="③ とても長い段落の計算"); ax.axhline(half(s), color=GRAY, ls="--", lw=1.6, label="① 語の長さの平均の半分")
        c = [z for z in cases if z["words"] == nm and z["width"] <= 60]; ax.plot([z["width"] for z in c], [z["front"][0] for z in c], "o", color=ORANGE, ms=6, clip_on=False, zorder=5, label="数えた値（前から詰める）")
        ax.set_title("語の長さ：" + nm, fontsize=11.5); ax.set_xlabel("行の幅（字）"); ax.set_ylim(0, 7.2); ax.set_xticks([20, 30, 40, 50, 60])
    axes[0].set_ylabel("1行の余りの平均（字）"); h, lb = axes[0].get_legend_handles_labels(); fig.legend(h, lb, frameon=False, fontsize=9.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.01))
    fig.suptitle("語の長さがそろっていると、余りは幅との合い方で決まる", y=1.02, fontsize=13)
    save(fig, "a3112_same_length_words.png", SRC, y=-.1)


if __name__ == "__main__":
    main()
