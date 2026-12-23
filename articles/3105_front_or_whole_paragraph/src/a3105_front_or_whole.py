"""3105 幅30字で折り返すと、余りが幅の4分の1を超える行は、前から詰める決め方と段落全体で決める決め方とで、それぞれ何%なのか（行の折り返し）

同じ段落20,000本を2つの決め方で折り返し、最後の行を除いた行のうち、余りが線を超える行の割合を比べる。
線の引き方・幅・語の長さ・1本の語の数を変えた場合と、段落ごとの増え減りも数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import (make_field, wrap_front, wrap_whole, lines_of, body, loose, room_sum, ratio_band, gap_band, mean_band, boot_band,
                    round_half_up, field_check, rounded, save, FIELD_EXPECTED, SHORT, WIDTH, DATA, RES, ORANGE, BLUE, GRAY, INK)

NO = 3105
SHARES = (("10分の1", 1, 10), ("5分の1", 1, 5), ("4分の1", 1, 4), ("3分の1", 1, 3))      # 線＝幅のこの割合
SRC = "出典：作成者が置いた架空の段落（乱数の種 3105）。"
REMAKE = (310501, 310502, 310503, 310504, 310505)      # 場を作り直すときの種


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}"


def pct(t):
    """割合の［値, 下, 上］を%にする。幅は0と100で止める"""
    return [100 * t[0], max(100 * t[1], 0.0), min(100 * t[2], 100.0)]


def pt(t):
    """割合の差の［値, 下, 上］をポイントにする"""
    return [100 * v for v in t]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else "" if r[k] is None else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.maximum(np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]]), 0)


def over(T, w, num, den):
    """余りが幅の num/den を超える行の数と、行の数（段落ごと）。整数のまま比べる"""
    b = body(T); return ((T["room"] * den > num * w) & b).sum(1), b.sum(1)


def both(L, w=WIDTH):
    return lines_of(L, wrap_front(L, w), w), lines_of(L, wrap_whole(L, w), w)


def pair(x, y):
    """前から詰める x と全体で決める y の割合と差"""
    return {**flat("front_pct", pct(ratio_band(*x))), **flat("whole_pct", pct(ratio_band(*y))), **flat("diff_pt", pt(gap_band(*y, *x)))}


def quarter_tenth(A, B, w):
    q = pair(over(A, w, 1, 4), over(B, w, 1, 4)); t = pair(over(A, w, 1, 10), over(B, w, 1, 10))
    return {**q, **{"tenth_" + k: v for k, v in t.items()}}


def main():
    out = {"field_check": check_field()}; L, _ = make_field(); sf, sw = wrap_front(L), wrap_whole(L); A, B = lines_of(L, sf), lines_of(L, sw)
    # ---- 主な値 ----
    x, y = loose(A), loose(B); d = y[0] - x[0]; z, one = 0 * A["m"], 1 + 0 * A["m"]
    sq = lambda T: ((T["room"] ** 2) * body(T)).sum(1)
    out["main"] = {**pair(x, y), "front_lines": int(x[1].sum()), "whole_lines": int(y[1].sum()), "front_loose_lines": int(x[0].sum()), "whole_loose_lines": int(y[0].sum()),
                   "room_front": list(ratio_band(*room_sum(A))), "room_whole": list(ratio_band(*room_sum(B))), "room_diff": list(gap_band(*room_sum(B), *room_sum(A))),
                   "square_sum_front_over_whole": list(boot_band(lambda a, b: a / b, sq(A), sq(B))), "square_sum_whole_larger_paras": int((sq(B) > sq(A)).sum()),
                   "paras_fewer_pct": pct(mean_band(d < 0)), "paras_same_pct": pct(mean_band(d == 0)), "paras_more_pct": pct(mean_band(d > 0)),
                   "paras_same_breaks_pct": pct(mean_band((sf == sw).all(1))), "paras_more_lines_pct": pct(mean_band(B["m"] > A["m"])), "paras_fewer_lines": int((B["m"] < A["m"]).sum()),
                   "loose_per_para": [list(mean_band(x[0])), list(mean_band(y[0]))]}
    # ---- 線の引き方 ----
    lines = [{"line": nm, "over_chars": WIDTH * a / b, **pair(over(A, WIDTH, a, b), over(B, WIDTH, a, b))} for nm, a, b in SHARES]
    room = []
    for c in range(13):
        e = [((T["room"] == c) & body(T)).sum(1) for T in (A, B)]; g = [((T["room"] > c) & body(T)).sum(1) for T in (A, B)]
        p, q = pair((e[0], x[1]), (e[1], y[1])), pair((g[0], x[1]), (g[1], y[1]))
        room.append({"room": c, **p, **{"over_" + k: v for k, v in q.items()}})
    out["max_room"] = [int(np.where(body(T), T["room"], -1).max()) for T in (A, B)]
    # ---- 置き方 ----
    rob = [{"setting": "主な場（幅30字・80語）", "width": WIDTH, **quarter_tenth(A, B, WIDTH)}]
    rob += [{"setting": "幅%d字" % w, "width": w, **quarter_tenth(*both(L, w), w)} for w in (20, 24, 40, 60)]
    for nm, k in (("短い語が多い", dict(share=SHORT)), ("1本40語", dict(words=40)), ("1本160語", dict(words=160))):
        rob.append({"setting": nm, "width": WIDTH, **quarter_tenth(*both(make_field(**k)[0]), WIDTH)})
    T = lines_of(L, wrap_whole(L, tie="back")); rob.append({"setting": "同点を逆に決める", "width": WIDTH, **quarter_tenth(A, T, WIDTH)})
    remake = [{"seed": s, **quarter_tenth(*both(make_field(s)[0]), WIDTH)} for s in REMAKE]
    out.update(by_line=lines, by_room=room, robust=rob, remake=remake)
    with open(RES / "a3105_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(RES / "by_line.csv", lines); write_csv(RES / "by_room.csv", room); write_csv(RES / "robust.csv", rob); write_csv(RES / "remake.csv", remake)
    write_csv(DATA / "paragraphs_loose_lines.csv", [{"paragraph": i + 1, "lines_front": int(x[1][i]), "loose_front": int(x[0][i]), "lines_whole": int(y[1][i]), "loose_whole": int(y[0][i])} for i in range(len(L))])

    # ---- 図1：線の引き方ごと ----
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); t = np.arange(len(lines))
    for o, key, c, s in ((-.2, "front_pct", ORANGE, "前から詰める"), (.2, "whole_pct", BLUE, "段落全体で決める")):
        ax.bar(t + o, [r[key] for r in lines], width=.38, color=c, yerr=err(lines, key), ecolor=INK, error_kw={"elinewidth": 1}, label=s)
        for a, r in zip(t, lines):
            ax.text(a + o, r[key + "_hi"] + .8, show(r[key]) + "%", ha="center", fontsize=9.5)
    ax.set_xticks(t); ax.set_xticklabels(["幅の10分の1\n（4字以上）", "幅の5分の1\n（7字以上）", "幅の4分の1\n（8字以上）", "幅の3分の1\n（11字以上）"]); ax.set_ylim(0, 64)
    ax.set_xlabel("「ひどい行」とする余りの線（カッコの中は、線を超える余り）"); ax.set_ylabel("線を超える行の割合（%）"); ax.legend(frameon=False, fontsize=10)
    ax.set_title("線を幅の10分の1にすると、多い方が入れかわる", fontsize=12.5)
    save(fig, "a3105_by_line.png", SRC + "幅30字、80語の段落20,000本、最後の行を除く。細い線は値の幅（±1.96×標準誤差）", y=-0.04)

    # ---- 図2：余りの字数ごと ----
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); t = np.arange(13)
    for o, key, c, s in ((-.2, "front_pct", ORANGE, "前から詰める"), (.2, "whole_pct", BLUE, "段落全体で決める")):
        ax.bar(t + o, [r[key] for r in room], width=.38, color=c, yerr=err(room, key), ecolor=INK, error_kw={"elinewidth": 1}, label=s)
    for v, s in ((3, "10分の1"), (7.5, "4分の1")):
        v = v + .5 if v == 3 else v; ax.axvline(v, color=INK, ls=":", lw=1.3); ax.text(v + .08, 17.1, "幅の" + s + "の線\n右が線を超える行", fontsize=9, va="top")
    ax.set_xticks(t); ax.set_ylim(0, 17.5); ax.set_xlabel("行の余り（字）"); ax.set_ylabel("その余りの行の割合（%）"); ax.legend(frameon=False, fontsize=10, loc="upper right", bbox_to_anchor=(1, .8))
    ax.set_title("全体で決めると、余りの小さい行と大きい行が減り、中ほどの行が増える", fontsize=12)
    save(fig, "a3105_by_room.png", SRC + "幅30字、80語の段落20,000本、最後の行を除く。全体で決めたときの13・14字の行（合わせて0.02%未満）は略した。細い線は値の幅（±1.96×標準誤差）")

    # ---- 図3：1本目の段落の折り返し ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), sharey=True)
    for ax, st, T, c, s in ((axes[0], sf, A, ORANGE, "前から詰める"), (axes[1], sw, B, BLUE, "段落全体で決める")):
        r, col = -1, 0
        for i in range(L.shape[1]):
            if st[0, i]: r, col = r + 1, 0
            ax.add_patch(Rectangle((col, r + .14), L[0, i], .72, color=GRAY, lw=0, alpha=.75)); col += L[0, i] + 1
        m = int(T["m"][0]); n = 0
        for i in range(m - 1):
            v = int(T["room"][0, i]); hard = v > WIDTH / 4; n += hard
            if v: ax.add_patch(Rectangle((WIDTH - v, i + .14), v, .72, facecolor=c if hard else "white", edgecolor=c, lw=1.1))
            ax.text(WIDTH + .7, i + .5, str(v), va="center", fontsize=8.5, color=INK, fontweight="bold" if hard else "normal")
        ax.text(WIDTH + .7, m - .5, "最後の行（数えない）", va="center", ha="right", fontsize=8.5, color=INK)
        ax.set_xlim(0, WIDTH + 3); ax.set_ylim(m + .2, -.2); ax.set_xticks((0, 10, 20, 30)); ax.set_yticks([.5, 4.5, 9.5, 14.5, 19.5]); ax.set_yticklabels([1, 5, 10, 15, 20])
        ax.set_xlabel("字（右の数字は余り）"); ax.set_title(f"{s}：8字以上余る行は{n}本", fontsize=12)
    axes[0].set_ylabel("行"); ax = axes[0]
    fig.legend(handles=[Rectangle((0, 0), 1, 1, color=GRAY, alpha=.75, lw=0), Rectangle((0, 0), 1, 1, fc="white", ec=INK), Rectangle((0, 0), 1, 1, fc=INK)],
               labels=["語", "余り（7字まで。白抜き）", "余り（8字以上。塗りつぶし）"], loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, -.045))
    save(fig, "a3105_example.png", SRC + "20,000本の1本目。1本だけの見本で、差の大きさは段落ごとに違う", y=-0.06)

    # ---- 図4：置き方ごと ----
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 7), sharex=True); t = np.arange(len(rob)); lab = ["主な場\n（30字）", "幅20字", "幅24字", "幅40字", "幅60字", "短い語が\n多い", "1本\n40語", "1本\n160語", "同点を\n逆に"]
    for ax, pre, top, s in ((axes[0], "", 43, "余りが幅の4分の1を超える行"), (axes[1], "tenth_", 86, "余りが幅の10分の1を超える行")):
        for o, key, c, nm in ((-.2, pre + "front_pct", ORANGE, "前から詰める"), (.2, pre + "whole_pct", BLUE, "段落全体で決める")):
            ax.bar(t + o, [r[key] for r in rob], width=.38, color=c, yerr=err(rob, key), ecolor=INK, error_kw={"elinewidth": 1}, label=nm)
            for a, r in zip(t, rob):
                ax.text(a + o, r[key + "_hi"] + top * .012, "0" if r[key] == 0 else show(r[key]), ha="center", fontsize=8.5)
        ax.set_ylim(0, top); ax.set_ylabel("行の割合（%）"); ax.set_title(s, fontsize=11.5, loc="left")
    axes[0].legend(frameon=False, fontsize=9.5, loc="upper right"); axes[1].set_xticks(t); axes[1].set_xticklabels(lab, fontsize=9.5); fig.tight_layout()
    save(fig, "a3105_settings.png", SRC + "書いていない所は幅30字・80語、20,000本、最後の行を除く。細い線は値の幅（±1.96×標準誤差）", y=-0.01)


if __name__ == "__main__":
    main()
