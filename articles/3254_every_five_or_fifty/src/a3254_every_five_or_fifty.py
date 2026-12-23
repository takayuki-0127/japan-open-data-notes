"""3254 0.2ずつ動く機械で、1個ごと・5個の平均ごと・50個の平均ごとに全部直すと、散らばりがいちばん小さいのはどれで、いちばん大きいのと何倍違うのか？（設定の直しすぎ）

共通の場（場の種3249）の10,000回をそのまま使う。まとめて全部直すときの散らばりは式で決まるので、式の値と数えた値を分けて出す。
場面の種は使わない。
"""
import json
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 3249）"
SEEDS = [324901, 324902, 324903, 324904, 324905]


def L3(t, k=1):
    """（値・幅の下・幅の上）を k 倍した列にする"""
    return [float(k * v) for v in t]


def flat_row(name, d):
    o = {"case": name}
    for k, v in d.items():
        if isinstance(v, list):
            o[k], o[k + "_low"], o[k + "_high"] = v
        else:
            o[k] = v
    return o


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(v, nd):.{nd}f}".replace("-", "−")


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


KS = (1, 5, 50)
MANY = (1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 30, 50, 100)


def by_every(z, m, ks=KS, share=1):
    return {k: square(make(z, m, share, every=k)["out"]) for k in ks}


def rule_500(k, size=WANDER):
    """1個目から500個目までの散らばりの式。500が k で割り切れないときは、最後の半端な個数を作るあいだに進む分を1個ずつ足す"""
    if ITEMS % k == 0:
        return spread_by_batch(k, size, ITEMS)
    total = 0.0
    for t in range(ITEMS):
        b, j = divmod(t, k)
        total += 1 + (size ** 2 * j if b == 0 else 1 / k + size ** 2 * ((k - 1) * (2 * k - 1) / (6 * k) + j + 1))
    return float(np.sqrt(total / ITEMS))


def main():
    out = {"field_check": checked()}
    z, w = make_noise(), wander(); A = by_every(z, w, MANY); fifth = square(make(z, w, SHARE)["out"])
    out["rule"] = {str(k): rule_500(k) for k in KS}; out["rule"]["50_over_5"] = rule_500(50) / rule_500(5)
    out["rule"]["long"] = {str(k): spread_by_batch(k, WANDER) for k in KS}
    out["main"] = {str(k): L3(spread_band(A[k])) for k in KS}
    out["main"].update({"50_over_5": L3(spread_ratio(A[50], A[5])), "1_over_5": L3(spread_ratio(A[1], A[5])), "50_over_1": L3(spread_ratio(A[50], A[1])),
                        "6_over_5": L3(spread_ratio(A[6], A[5])), "4_over_5": L3(spread_ratio(A[4], A[5])), "fifth_every_piece": L3(spread_band(fifth)), "5_over_fifth": L3(spread_ratio(A[5], fifth))})
    many = [flat_row(f"{k}個ごと", {"every": k, "spread": L3(spread_band(A[k])), "over_5": L3(spread_ratio(A[k], A[5])), "rule_500": rule_500(k),
                                  "noise_left": 1 / k, "moved": WANDER ** 2 * ((k + 1) / 2 + (k - 1) * (2 * k - 1) / (6 * k)), "rule_long": spread_by_batch(k, WANDER)}) for k in MANY]
    out["many"] = many; wcsv(DATA / "by_every.csv", many); del A
    # ---- 動きの大きさを変える（式と、数えた値） ----
    size = []
    for d in (0, .05, .1, .2, .3, .5, .6, 1):
        B = by_every(z, wander(d) if d else still()); r = {k: rule_500(k, d) for k in KS}
        o = {"size": float(d)}
        for k in KS:
            o[f"rule_{k}"] = r[k]; o[f"spread_{k}"] = L3(spread_band(B[k]))
        o.update({"rule_smallest": min(r, key=r.get), "rule_largest": max(r, key=r.get), "rule_ratio": max(r.values()) / min(r.values()),
                  "counted_smallest": min(KS, key=lambda k: B[k].mean()), "counted_largest": max(KS, key=lambda k: B[k].mean()),
                  "ratio_5_over_1": L3(spread_ratio(B[5], B[1]))})
        size.append(flat_row(f"動き{d:g}", o))
    out["sizes"] = size; wcsv(DATA / "by_size.csv", size)
    # 式で、3つのうちいちばん小さい決まりが入れかわる動きの大きさ（0.001刻み）
    g = [round(i / 1000, 3) for i in range(0, 1001)]; best = [min(KS, key=lambda k: rule_500(k, d)) for d in g]
    out["rule_change"] = [{"from": best[i - 1], "to": best[i], "last_size": g[i - 1], "first_size": g[i]} for i in range(1, len(g)) if best[i] != best[i - 1]]
    # ---- ばらつきの形・作り直し ----
    rows = []; del z
    for sh, nm in (("flat", "均しいばらつき"), ("tails", "時々大きいばらつき"), ("alike", "隣どうしが似るばらつき")):
        B = by_every(make_noise(shape=sh), w); rows.append(flat_row(nm, {**{f"spread_{k}": L3(spread_band(B[k])) for k in KS}, "50_over_5": L3(spread_ratio(B[50], B[5])), "50_over_1": L3(spread_ratio(B[50], B[1]))}))
    out["cases"] = rows; wcsv(RES / "cases.csv", rows); del w
    out["remake"] = []
    for s in SEEDS:
        B = by_every(make_noise(s), wander(seed=s))
        out["remake"].append(flat_row(str(s), {**{f"spread_{k}": L3(spread_band(B[k])) for k in KS}, "50_over_5": L3(spread_ratio(B[50], B[5]))}))
    dump("a3254_main.json", out)

    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.5)); x = [m["every"] for m in many]
    ax.plot(x, [m["rule_500"] for m in many], "-", color=GRAY, lw=2, label="式の値（500個分）"); ax.plot(x, [m["spread"] for m in many], "o", color=ORANGE, ms=7, label="数えた値（10,000回）")
    for m in many:
        if m["every"] in (1, 2, 5, 10, 20, 50, 100):
            b = m["every"] in KS; ax.text(m["every"] * (.8 if m["every"] >= 20 else 1), m["spread"] + (.05 if m["every"] != 5 else -.09), lab(m["spread"], 4), ha="center", fontsize=10 if b else 8.5, fontweight="bold" if b else None)
    ax.set_xscale("log"); ax.set_xticks([1, 2, 3, 5, 10, 20, 50, 100]); ax.set_xticklabels(["1", "2", "3", "5", "10", "20", "50", "100"]); ax.minorticks_off()
    ax.set_ylim(1, 2.2); ax.set_xlabel("何個の平均ごとに全部直すか（目盛りは比でそろえた）"); ax.set_ylabel("散らばり（1個ごとのばらつき＝1）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("動き0.2の機械では、5個ごとのあたりがいちばん小さい", fontsize=12)
    save(fig, "a3254_by_every.png", SRC + "。1個ごとに0.2動く機械、500個。縦の軸は1から")

    # ---- 図2：式の2つの項 ----
    ks = np.arange(1, 51); fig, ax = plt.subplots(figsize=(8.5, 4.4)); a = 1 / ks; b = WANDER ** 2 * ((ks + 1) / 2 + (ks - 1) * (2 * ks - 1) / (6 * ks))
    ax.plot(ks, a, "--", color=GRAY, lw=2, label="平均に残る1個ごとのばらつき（1÷個数）"); ax.plot(ks, b, ":", color=GRAY, lw=2.6, label="待つあいだに機械が動いた分"); ax.plot(ks, a + b, "-", color=GRAY, lw=2.2, label="2つの合計")
    for k in KS:
        i = k - 1; ax.plot([k], [a[i] + b[i]], "o", color=GRAY, mec=INK, ms=8); ax.text(k + 1, a[i] + b[i] + {1: .03, 5: .27, 50: -.02}[k], f"{k}個ごと {lab(a[i] + b[i], 4)}", fontsize=9.5, ha="left", va="bottom" if k != 50 else "center")
    ax.set_xlim(0, 60); ax.set_xticks([1, 5, 10, 20, 30, 40, 50]); ax.set_ylim(0, 1.8); ax.set_xlabel("何個の平均ごとに全部直すか"); ax.set_ylabel("散らばりの2乗に足される分（式）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center"); ax.set_title("短いとばらつきが残り、長いと動いた分がたまる", fontsize=12)
    save(fig, "a3254_two_parts.png", SRC + "。1個ごとに0.2動く機械を長く続けたときの式の値")

    # ---- 図3：動きの大きさ ----
    fig, axes = plt.subplots(2, 4, figsize=(11, 6), sharey=False)
    for ax, s in zip(axes.flat, size):
        v = [s[f"spread_{k}"] for k in KS]; r = [s[f"rule_{k}"] for k in KS]
        ax.bar(range(3), v, .62, color=ORANGE, label="数えた値"); ax.plot(range(3), r, "D", color=GRAY, mec=INK, mew=.6, ms=6, label="式の値")
        for j, y in enumerate(v):
            ax.text(j, max(y, r[j]) + max(v) * .05, lab(y, 4 if s["case"] == "動き0.5" and j < 2 else 2), ha="center", fontsize=8.5, fontweight="bold" if KS[j] == s["counted_smallest"] else None)
        ax.set_ylim(0, max(v) * 1.25); ax.set_xticks(range(3)); ax.set_xticklabels(["1個", "5個", "50個"], fontsize=9); ax.set_title(f"動き {s['size']:g}", fontsize=11)
    for ax in axes[:, 0]:
        ax.set_ylabel("散らばり", fontsize=9.5)
    h, l = axes.flat[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=9.5, loc="upper right", ncol=2, bbox_to_anchor=(.99, .985))
    fig.suptitle("いちばん小さい決まり（太字）は、1個ごとの動きの大きさで入れかわる", fontsize=12, x=.01, ha="left"); fig.tight_layout(rect=(0, 0, 1, .97))
    save(fig, "a3254_by_size.png", SRC + "。500個×10,000回。縦の軸の目盛りは図ごとに違う")


if __name__ == "__main__":
    main()
