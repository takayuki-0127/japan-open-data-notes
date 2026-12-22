"""2984 窓口が4のときと10のときとで、頭の音で分けたいちばん多い窓口の偏りの倍率はどう変わるのか？（受付の窓口）

共通の場（場の種2973、催し1,000回）。窓口の数4〜10のそれぞれで、いちばんそろう区切りを使う。
偏り＝いちばん多い窓口の人数÷1窓口あたりの平均の人数。名簿の割合から出す式の値と、来た2,000人で数えた値を分け、
数えて加わった分（数えた値−式の値）を出す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2984
SRC = "出典：作成者が置いた架空の場（記事2984、乱数の種 2973・2984）"
KS = range(4, 11)
REMAKE = (297301, 297302, 297303)          # 場を作り直す確かめの種
MIN = 60.0


def m3(v):
    """催しごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、催しを束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回の催しの振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def wmean(w):
    """催しごとの待ちの平均（分）"""
    return w.mean(1) / MIN


def wmax(w):
    """催しごとの待ちの最大（分）"""
    return w.max(1) / MIN


def part(w, who):
    """催しごとの、who に入る人だけの待ちの平均（分）"""
    return (w * who).sum(1) / np.maximum(who.sum(1), 1) / MIN


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif isinstance(v, list):
                o[k + "_p10"], o[k + "_p90"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(rows, key):
    """棒や折れ線に付ける幅（平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t2(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def random_shares(g, spread):
    """割合の置き直し：10の行の重みを、平均1・標準偏差 spread の右に少し長い形で引いて、合計を1に直す"""
    w = g.standard_gamma(1 / spread ** 2, 10); return w / w.sum()


def by_windows(F):
    """窓口の数ごとの、式の値と、来た人で数えた値。催しごとの偏りも返す"""
    rows, R = [], {}
    for k in KS:
        m = best_cut(k); L = np.round(cut_loads(m[None], SHARES)[0], 9); top = window_counts(m[F["row"]], k).max(1); r = top * k / PEOPLE; R[k] = r; f = float(L.max() * k)
        rows.append({"windows": k, "cut": cut_text(m), "window_shares_pct": "・".join(str(round(100 * x)) for x in L), "windows_near_top": int((L >= L.max() - .0151).sum()),
                     "formula": f, "floor_top_row": float(SHARES.max() * k), "counted": m3(r), "swing": swing(r), "counted_minus_formula": m3(r - f),
                     "top_people": m3(top), "formula_top_people": float(L.max() * PEOPLE), "mean_people": PEOPLE / k})
    return rows, R


def excess(x, y):
    """平均を超える分（倍率−1）どうしの比"""
    return (x - 1) / (y - 1)


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); rows, R = by_windows(F); res["by_windows"] = rows; f = {r["windows"]: r["formula"] for r in rows}
    res["main"] = {"counted_4": m3(R[4]), "counted_10": m3(R[10]), "counted_10_minus_4": m3(R[10] - R[4]), "formula_10_minus_4": f[10] - f[4],
                   "excess_ratio_counted": b3(excess, R[10], R[4]), "excess_ratio_formula": float(excess(f[10], f[4])),
                   "step_counted": {f"{k}→{k+1}": m3(R[k + 1] - R[k]) for k in range(4, 10)}, "step_formula": {f"{k}→{k+1}": f[k + 1] - f[k] for k in range(4, 10)},
                   "top_people_8_minus_10": m3(R[8] * 250 - R[10] * 200), "added_share_of_rise_pct": 100 * float((R[10] - R[4]).mean() - (f[10] - f[4])) / float((R[10] - R[4]).mean())}
    # 名簿の割合を1,000通り置き直す（式の値だけ）
    g = np.random.default_rng([NO, 4]); S = [random_shares(g, .44) for _ in range(1000)]; Q = {}
    for k in KS:
        c = all_cuts(k); Q[k] = np.array([cut_loads(c, s).max(1).min() * k for s in S])
    M = np.stack([Q[k] for k in KS], 1); down = np.diff(M, axis=1) < -1e-9
    res["other_lists"] = {"rows": [{"windows": k, "formula_mean": m3(Q[k]), "swing": swing(Q[k])} for k in KS],
                          "lists_with_a_fall_pct": m3(100. * down.any(1)), "fall_by_step_pct": {f"{k}→{k+1}": m3(100. * down[:, i]) for i, k in enumerate(range(4, 10))},
                          "lists": 1000, "ten_larger_than_four_lists": int((Q[10] > Q[4]).sum()), "lists_with_a_fall": int(down.any(1).sum()), "top_row_decides_lists": {str(k): int((abs(Q[k] - np.array([s.max() for s in S]) * k) < 1e-9).sum()) for k in KS}}
    # 受付番号を窓口の数で割った余りで分ける
    res["number_remainder"] = []
    for k in KS:
        x = np.stack([np.bincount(np.random.default_rng([NO, 5, i]).permutation(ROSTER)[:PEOPLE] % k, minlength=k) for i in range(RUNS)]); r = x.max(1) * k / PEOPLE
        res["number_remainder"].append({"windows": k, "counted": m3(r), "swing": swing(r)})
    res["remake"] = []
    for sd in REMAKE:
        q, RR = by_windows(make_field(sd)); res["remake"].append({"seed": sd, "counted": {str(r["windows"]): r["counted"] for r in q}, "rise_4_to_10": m3(RR[10] - RR[4])})

    json.dump(res, open(RES / "a2984_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_windows.csv", rows); write_csv(RES / "other_lists.csv", res["other_lists"]["rows"]); write_csv(DATA / "number_remainder.csv", res["number_remainder"])

    x = np.array(list(KS)); fv = np.array([r["formula"] for r in rows]); y, e = err(rows, "counted")
    # 図1：窓口の数と偏り
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.errorbar(x, y, yerr=e, color=BLUE, marker="o", ecolor=INK, elinewidth=1, label="来た2,000人で数えた値"); ax.plot(x, fv, color=GRAY, marker="D", ms=6, ls="-", label="名簿の割合で決まる値（式）", zorder=1)
    z = [r["formula_mean"][0] for r in res["other_lists"]["rows"]]; ax.plot(x, z, color=PURPLE, ls="--", marker="s", mfc="white", label="名簿の割合を1,000通り置き直した平均（式）")
    at = {4: (0, -17), 8: (-13, 4), 9: (15, -13), 10: (6, -17)}
    for a, b in zip(x, y): ax.annotate(t2(b), (a, b), xytext=at.get(int(a), (0, 8)), textcoords="offset points", ha="center", fontsize=9.5, color=BLUE)
    ax.axhline(1, color=INK, ls=":", lw=1.2); ax.text(10.2, 1.012, "1倍（どの窓口も同じ）", ha="right", fontsize=9.5)
    ax.set_xticks(x); ax.set_xlabel("窓口の数"); ax.set_ylabel("いちばん多い窓口の人数÷平均（倍）"); ax.set_ylim(.95, 1.95); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("窓口が多いほど偏るが、まっすぐには上がらない")
    save(fig, "a2984_ratio.png", SRC + "。縦の目盛りは0からではない")

    # 図2：1倍を超える分の内わけ
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); ad = np.array([r["counted_minus_formula"][0] for r in rows])
    ax.bar(x, fv - 1, .62, color=GRAY, label="名簿の割合と区切りで決まる分（式）"); ax.bar(x, ad, .62, bottom=fv - 1, color=BLUE, hatch="//", edgecolor="white", label="数えて加わった分（たまたまの振れ）")
    for a, b, c in zip(x, fv - 1, ad): ax.text(a, b + c + .012, f"{t2(b)}＋{t2(c, 3)}", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_ylim(0, .82); ax.set_xlabel("窓口の数"); ax.set_ylabel("1倍を超える分（倍率−1）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("1倍を超える分は、多くが置いた割合と区切りで決まる")
    save(fig, "a2984_breakdown.png", SRC + "。棒の上の数字は、式の分＋数えて加わった分")

    # 図3：いちばん多い窓口の人数
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); mp = np.array([r["mean_people"] for r in rows]); y, e = err(rows, "top_people")
    ax.bar(x - .2, mp, .38, color=GRAY, label="1窓口あたりの平均の人数"); ax.bar(x + .2, y, .38, yerr=e, color=BLUE, error_kw={"ecolor": INK, "elinewidth": 1}, label="いちばん多い窓口の人数")
    for a, b, c in zip(x, mp, y): ax.text(a - .2, b + 8, str(int(round_half_up(b, 0))), ha="center", fontsize=9); ax.text(a + .2, c + 8, str(int(round_half_up(c, 0))), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_ylim(0, 680); ax.set_xlabel("窓口の数"); ax.set_ylabel("人数（人）"); ax.legend(frameon=False); ax.set_title("窓口を8から10に増やしても、いちばん多い窓口は10人ほどしか減らない")
    save(fig, "a2984_people.png", SRC + "。棒の先の細い線は1,000回の平均の幅")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
