"""3252 0.2ずつ動く機械で、直し始める線を±1・±2・±3・±4と広げると、散らばりと直す回数はそれぞれ何倍になるのか？（設定の直しすぎ）

共通の場（場の種3249）の500個・10,000回を使う。外れが線を越えたら全部直し、線±1のときを1とした倍を数える。
機械の動きの大きさを変えると、散らばりの向きがどう変わるかも数える。場面の種は使わない。
1つの線の記録は、回ごとの2つの数（2乗の平均・直す回数）に縮めてから次の線を流す（メモリを1GB以内にするため）。
"""
import json
import numpy as np
from common import (make_noise, still, wander, make, square, spread_band, spread_ratio, mean_band, ratio_band, field_check, rounded, round_half_up,
                    FIELD_EXPECTED, RES, DATA, save, plt, BLUE, ORANGE, GREEN, GRAY, INK, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3252。乱数の種 3249）"
MAIN = (1, 2, 3, 4)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def put(o, name, band):
    o[name], o[name + "_low"], o[name + "_high"] = band


def lab(v, nd=4):
    return f"{round_half_up(v, nd):.{nd}f}"


def small(z, m, share, line=0.0):
    """回ごとの、品の外れの2乗の平均と、直した回数だけを残す"""
    R = make(z, m, share, line)
    return square(R["out"]), R["turn"].sum(0)


def by_line(z, m, lines, share=1, **tag):
    """線ごとの散らばり・直す回数と、線±1（lines に1が要る）の何倍か"""
    A = {L: small(z, m, share, L) for L in lines}; rows = []
    for L, (a, c) in A.items():
        o = {**tag, "line": L}
        put(o, "spread", spread_band(a)); put(o, "spread_times", spread_ratio(a, A[1][0])); put(o, "turns", mean_band(c)); put(o, "turns_times", ratio_band(c, A[1][1]))
        rows.append(o)
    return rows, A


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    z, w = make_noise(), wander(); fifth = small(z, w, .2)[0]
    rows, A = by_line(z, w, (0, 1, 2, 3, 4, 5, 6))
    for o in rows:
        put(o, "over_fifth", spread_ratio(A[o["line"]][0], fifth))
    out["main"] = rows; wcsv(RES / "by_line.csv", rows)
    out["turns_one_over_four"] = list(ratio_band(A[1][1], A[4][1])); out["fifth_every_time"] = list(spread_band(fifth)); out["none"] = list(spread_band(small(z, w, 0)[0])); del A
    # ---- 動きの大きさ ----
    rows = []; out["none_by_move"] = []
    for d in (0, .05, .06, .07, .08, .1, .2, .5, 1):
        m = wander(d) if d else still(); r, A = by_line(z, m, MAIN, move=d); rows += r; b = small(z, m, 0)[0]
        out["none_by_move"].append({"move": d, "none": list(spread_band(b)), "none_over_line1": list(spread_ratio(b, A[1][0])), "none_over_line4": list(spread_ratio(b, A[4][0]))})
    out["by_move"] = rows; wcsv(RES / "by_move.csv", rows); del A, m
    # ---- 直す割合・ばらつきの形 ----
    rows = by_line(z, w, MAIN, .2, case="2割だけ直す")[0] + by_line(z, w, MAIN, .5, case="半分だけ直す")[0]
    for sh, nm in (("flat", "均しいばらつき"), ("tails", "時々大きいばらつき"), ("alike", "隣どうしが似るばらつき")):
        rows += by_line(make_noise(shape=sh), w, MAIN, case=nm)[0]
    out["cases"] = rows; wcsv(RES / "cases.csv", rows)
    # ---- 場の作り直し ----
    out["remake"] = []
    for s in range(324901, 324906):
        y, m = make_noise(s), wander(seed=s); r = by_line(y, m, MAIN)[0]; q = by_line(y, m / .2 * .05, MAIN)[0]
        out["remake"].append({"seed": s, "spread_times": [o["spread_times"] for o in r], "turns_times": [o["turns_times"] for o in r], "spread_times_move005": [o["spread_times"] for o in q]})
    with open(RES / "a3252_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    M = out["main"][1:]; wcsv(DATA / "main_four_lines.csv", [{k: o[k] for k in ("line", "spread", "spread_times", "turns", "turns_times")} for o in M[:4]])

    # ---- 図1：散らばりと回数の倍 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4)); x = range(4)
    for ax, k, t in ((axes[0], "spread", "散らばり"), (axes[1], "turns", "直す回数")):
        for i, o in enumerate(M[:4]):
            v = o[k + "_times"]; ax.bar(i, v, .6, color=GREEN, label="線を越えたら全部直す" if i == 0 else None); ax.text(i, v + .02, "1" if i == 0 else lab(v), ha="center", fontsize=10)
            ax.errorbar(i, v, [[v - o[k + "_times_low"]], [o[k + "_times_high"] - v]], color=INK, lw=1, capsize=3)
        ax.axhline(1, color=INK, ls=":", lw=1); ax.set_xticks(list(x)); ax.set_xticklabels([f"±{L}" for L in MAIN]); ax.set_ylim(0, 1.45); ax.set_xlabel("直し始める線"); ax.set_ylabel("線±1のときの何倍か"); ax.set_title(t, fontsize=12)
        ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle("1個ごとに0.2ずつ動く機械で、線を広げたとき", fontsize=12.5, y=1.0); fig.tight_layout()
    save(fig, "a3252_spread_and_turns.png", SRC + "。500個×10,000回")

    # ---- 図2：動きの大きさで向きが変わる ----
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for d, ls, mk, fc in ((.05, ":", "v", "white"), (.1, "--", "s", "white"), (.2, "-", "o", GREEN), (.5, "-.", "^", GREEN)):
        q = [o for o in out["by_move"] if o["move"] == d]; ax.plot(MAIN, [o["spread_times"] for o in q], ls, marker=mk, color=GREEN, mfc=fc, ms=8, label=f"1個ごとの動き {d:g}")
        ax.text(4.07, q[-1]["spread_times"], lab(q[-1]["spread_times"]), va="center", fontsize=9.5)
    ax.axhline(1, color=INK, ls=":", lw=1); ax.set_xlim(.85, 4.5); ax.set_xticks(MAIN); ax.set_xticklabels([f"±{L}" for L in MAIN]); ax.set_xlabel("直し始める線（越えたら全部直す）"); ax.set_ylabel("散らばり（線±1のときの何倍か）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("線を広げたときの散らばりは、動き0.05の機械では逆に減る", fontsize=12.5)
    save(fig, "a3252_direction_by_move.png", SRC + "。500個×10,000回。縦軸は0からではない")

    # ---- 図3：回数と散らばり ----
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); o0 = out["main"][0]
    ax.plot([o["turns"] for o in M], [o["spread"] for o in M], "-o", color=GREEN, ms=8, label="線を越えたら全部直す（±1〜±6）")
    for o in M:
        ax.annotate(f"±{o['line']}", (o["turns"], o["spread"]), xytext=(6, 7), textcoords="offset points", fontsize=10)
    ax.plot([500], [o0["spread"]], "o", color=ORANGE, ms=9, label="毎回、全部を直す"); ax.plot([500], [out["fifth_every_time"][0]], "o", color=BLUE, ms=9, label="毎回、2割を直す")
    ax.annotate(lab(o0["spread"]), (500, o0["spread"]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9.5); ax.annotate(lab(out["fifth_every_time"][0]), (500, out["fifth_every_time"][0]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9.5)
    ax.set_xscale("log"); ax.set_xticks([1, 3, 10, 30, 100, 300, 500]); ax.set_xticklabels(["1", "3", "10", "30", "100", "300", "500"]); ax.minorticks_off(); ax.set_xlim(.8, 800); ax.set_ylim(1, 2.35)
    ax.set_xlabel("500個のうちに直す回数（平均。横軸は等しい倍ごと）"); ax.set_ylabel("散らばり（1個ごとのばらつきの何倍か）", fontsize=10); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("1個ごとに0.2ずつ動く機械での、直す回数と散らばり", fontsize=12.5); save(fig, "a3252_turns_against_spread.png", SRC + "。500個×10,000回。縦軸は1から")


if __name__ == "__main__":
    main()
