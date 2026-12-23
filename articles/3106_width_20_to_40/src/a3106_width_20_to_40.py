"""3106 前から詰める決め方で、行の幅を20字から40字に広げると、余りが幅の4分の1を超える行の割合は何分の1になるのか（行の折り返し）

同じ段落20,000本を幅20〜50字と60字で前から詰め、最後の行を除いた行のうち、余りが線を超える行の割合を数える。
線を幅の割合で決めた場合と、字数で決めた場合を並べる。とても長い段落の割合は、行の頭の語の長さの割合から計算する。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, wrap_front, wrap_whole, lines_of, body, room_sum, ratio_band, gap_band, boot_band,
                    round_half_up, field_check, rounded, save, FIELD_EXPECTED, EVEN, SHORT, DATA, RES, ORANGE, BLUE, GRAY, INK)

NO = 3106
NARROW, BROAD = 20, 40
SWEEP = tuple(range(20, 51)) + (60,)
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


def over(T, num, den=1):
    """余りが num/den 字を超える行の数と、行の数（段落ごと）。整数のまま比べる"""
    b = body(T); return ((T["room"] * den > num) & b).sum(1), b.sum(1)


def times(x, y):
    """割合 x が割合 y の何倍か（段落を選び直した幅を付ける）。y が0%なら出せないので空にする"""
    if y[0].sum() == 0:
        return [None] * 3
    return list(boot_band(lambda a, b, c, d: (a / b) / (c / d), *x, *y))


def long_run(w, share=EVEN):
    """とても長い段落を前から詰めたときの、余りの字数ごとの行の割合［0〜w］（式）。
    行の頭の語の長さ→次の行の頭の語の長さの移り方を作り、落ち着いた割合で余りを合わせる"""
    p = np.zeros(13); p[1:] = np.array(share) / sum(share); P = np.zeros((13, 13)); S = np.zeros((13, w + 1))
    for a in range(1, 13):
        at = np.zeros(w + 1); at[a] = 1
        for col in range(a, w + 1):
            for l in range(1, 13):
                if col + 1 + l <= w:
                    at[col + 1 + l] += at[col] * p[l]
                else:
                    P[a, l] += at[col] * p[l]; S[a, w - col] += at[col] * p[l]
    q = p.copy()
    for _ in range(500):
        q = q @ P
    return q @ S


def formula_pct(w, share=EVEN):
    s = long_run(w, share); return float(100 * s[4 * np.arange(w + 1) > w].sum())


def compare(L, wrap=wrap_front, num=None, den=1, parts=4):
    """幅20字と40字の割合・何倍か・差。num があれば線は num/den 字、なければ幅の parts 分の1"""
    r = [over(lines_of(L, wrap(L, w), w), *((w, parts) if num is None else (num, den))) for w in (NARROW, BROAD)]
    return {**flat("narrow_pct", pct(ratio_band(*r[0]))), **flat("broad_pct", pct(ratio_band(*r[1]))), **flat("times", times(*r)), **flat("diff_pt", pt(gap_band(*r[1], *r[0])))}


def main():
    out = {"field_check": check_field()}; L, _ = make_field()
    # ---- 幅ごと ----
    sweep, keep = [], {}
    for w in SWEEP:
        T = lines_of(L, wrap_front(L, w), w); q = keep[w] = over(T, w, 4); f = long_run(w)
        sweep.append({"width": w, "least_room_over": w // 4 + 1, **flat("loose_pct", pct(ratio_band(*q))), "formula_pct": formula_pct(w), **flat("over5_pct", pct(ratio_band(*over(T, 5)))),
                      **flat("room_mean", list(ratio_band(*room_sum(T)))), "formula_room_mean": float(f @ np.arange(w + 1)), "max_room": int(np.where(body(T), T["room"], -1).max())})
    steps = [{"from": a, "to": a + 1, **flat("diff_pt", pt(gap_band(*keep[a + 1], *keep[a])))} for a in range(20, 50)]
    # ---- 主な値と線の引き方 ----
    m = compare(L); r = {x["width"]: x for x in sweep}
    out["main"] = {**m, "one_over": [1 / m["times"], 1 / m["times_hi"], 1 / m["times_lo"]], "formula_narrow_pct": r[NARROW]["formula_pct"], "formula_broad_pct": r[BROAD]["formula_pct"],
                   "formula_times": r[NARROW]["formula_pct"] / r[BROAD]["formula_pct"], "room_mean_narrow": [r[NARROW][k] for k in ("room_mean", "room_mean_lo", "room_mean_hi")],
                   "room_mean_broad": [r[BROAD][k] for k in ("room_mean", "room_mean_lo", "room_mean_hi")]}
    lines = [{"line": "幅の4分の1（5字→10字）", **m}] + [{"line": "幅の%d分の1" % k, **compare(L, parts=k)} for k in (3, 5)]
    lines += [{"line": s + "字に決める", **compare(L, num=a, den=b)} for s, a, b in (("5", 5, 1), ("7.5", 15, 2), ("10", 10, 1))]
    # ---- 置き方 ----
    rob = [{"setting": "主な場（前から詰める）", **m, "formula_times": out["main"]["formula_times"]}, {"setting": "段落全体で決める", **compare(L, wrap_whole), "formula_times": None}]
    for nm, k in (("短い語が多い", dict(share=SHORT)), ("1本40語", dict(words=40)), ("1本160語", dict(words=160))):
        s = k.get("share", EVEN); rob.append({"setting": nm, **compare(make_field(**k)[0]), "formula_times": formula_pct(NARROW, s) / formula_pct(BROAD, s)})
    remake = [{"seed": s, **compare(make_field(s)[0])} for s in REMAKE]
    out.update(by_width=sweep, steps=steps, by_line=lines, robust=rob, remake=remake)
    with open(RES / "a3106_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(RES / "by_width.csv", sweep); write_csv(RES / "steps.csv", steps); write_csv(RES / "by_line.csv", lines); write_csv(RES / "robust.csv", rob); write_csv(RES / "remake.csv", remake)
    a, b = keep[NARROW], keep[BROAD]
    write_csv(DATA / "paragraphs_loose_lines.csv", [{"paragraph": i + 1, "lines_w20": int(a[1][i]), "loose_w20": int(a[0][i]), "lines_w40": int(b[1][i]), "loose_w40": int(b[0][i])} for i in range(len(L))])

    # ---- 図1：線を割合で決めるか、字数で決めるか ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True); by = {x["line"]: x for x in lines}
    for ax, s, tt, tick in ((axes[0], "幅の4分の1（5字→10字）", "線を幅の4分の1にする", ("幅20字\n（線は5字）", "幅40字\n（線は10字）")), (axes[1], "5字に決める", "線を5字のまま動かさない", ("幅20字\n（線は5字）", "幅40字\n（線は5字）"))):
        x = by[s]; v = [x["narrow_pct"], x["broad_pct"]]; e = [[x[k] - x[k + "_lo"] for k in ("narrow_pct", "broad_pct")], [x[k + "_hi"] - x[k] for k in ("narrow_pct", "broad_pct")]]
        ax.bar([0, 1], v, color=ORANGE, width=.55, yerr=e, ecolor=INK, error_kw={"elinewidth": 1}, label="前から詰める")
        for i, q in enumerate(v): ax.text(i, q + .7, show(q) + "%", ha="center", fontsize=11)
        ax.set_xticks([0, 1]); ax.set_xticklabels(tick); ax.set_xlim(-.6, 1.6); ax.set_title(tt, fontsize=12)
    axes[0].set_ylim(0, 40); axes[0].set_ylabel("線を超える行の割合（%）"); axes[1].legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle("幅を2倍にしたときの減りは、ほとんどが線の動いた分", y=1.02, fontsize=12.5)
    save(fig, "a3106_line_moves.png", SRC + "80語の段落20,000本を前から詰める。最後の行を除く。細い線は値の幅（±1.96×標準誤差）")

    # ---- 図2：幅ごと ----
    fig, ax = plt.subplots(figsize=(9.4, 4.6)); z = [x for x in sweep if x["width"] <= 50]; t = [x["width"] for x in z]
    ax.plot(t, [x["over5_pct"] for x in z], color=ORANGE, ls="--", marker="s", ms=4, mfc="white", lw=1.5, label="余りが5字を超える行（線を動かさない）")
    ax.plot(t, [x["loose_pct"] for x in z], color=ORANGE, ls="-", marker="o", ms=5, lw=1.8, label="余りが幅の4分の1を超える行")
    ax.plot(t, [x["formula_pct"] for x in z], color=GRAY, ls="none", marker="x", ms=7, mew=1.6, label="同じ、とても長い段落の式の値", zorder=4)
    ax.set_ylim(0, 47); ax.set_xticks(range(20, 51, 4)); ax.set_xlabel("行の幅（字）"); ax.set_ylabel("行の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("幅の4分の1を超える行は、4字ごとに段を下りるように減る", fontsize=12.5)
    save(fig, "a3106_by_width.png", SRC + "80語の段落20,000本を前から詰める。最後の行を除く。語の長さは最大12字なので、48字からは0%")

    # ---- 図3：置き方ごと ----
    fig, ax = plt.subplots(figsize=(9, 4.4)); t = np.arange(len(rob)); col = [BLUE if x["setting"] == "段落全体で決める" else ORANGE for x in rob]
    ax.bar(t, [x["times"] for x in rob], color=col, width=.55, yerr=err(rob, "times"), ecolor=INK, error_kw={"elinewidth": 1.2})
    for a, x in zip(t, rob):
        ax.text(a, x["times_hi"] + .6, f"{show(x['times'])}倍\n（{show(x['narrow_pct'])}→{show(x['broad_pct'])}%）", ha="center", fontsize=9.5)
    ax.set_xticks(t); ax.set_xticklabels(["主な場", "主な場の段落を\n全体で決める", "短い語が多い", "1本40語", "1本160語"]); ax.set_ylim(0, 38); ax.set_ylabel("幅20字の割合÷幅40字の割合（倍）")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)], labels=["前から詰める", "段落全体で決める"], frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("何分の1になるかは、語の長さと決め方で変わる", fontsize=12.5)
    save(fig, "a3106_settings.png", SRC + "余りが幅の4分の1を超える行の割合。カッコの中は幅20字→40字。細い線は段落を選び直した幅", y=-0.04)


if __name__ == "__main__":
    main()
