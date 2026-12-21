"""2507 色と模様がそれぞれ子の4分の1に出るとき、両方そろう子は16分の1なのか、2つの印が同じ組で伝わる決まりにすると何分の1になるのか？（掛け合わせ）

企画143の共通の場（場の種2505）の掛け合わせ（cross）で、両親とも色と模様が（強・弱）、同じ組に強どうし・弱どうしが乗っている
（色 [0,1]、模様 [0,1]）。別々に伝わる決まりと、同じ組で伝わる決まり（link_r＝入れかわる割合 0・0.1・0.25・0.5）で、
10,000回×4匹の子のうち色と模様の両方が珍しい子の割合を数える。
比べる式：別々なら 1/16、同じ組なら ((1−r)/2)²。組の乗り方が逆（色 [0,1]・模様 [1,0]）なら (r/2)²。
乱数：np.random.default_rng(2507)。別々 → 同じ組 r＝0・0.1・0.25・0.5 → 逆の乗り方 r＝0・0.1 の順に（10,000, 4, 4特徴, 2）を引く。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (cross, is_rare, make_freqs, p_linked_both, field_check, FIELD_EXPECTED, N_TRAITS, KIDS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2507
N = 10000
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の箱庭の生き物、色と模様が（強・弱）の親どうしを10,000回×4匹（乱数 seed {NO}）"
FR = make_freqs()
CASES = [("indep", "same", None), ("link0", "same", 0.0), ("link10", "same", 0.1), ("link25", "same", 0.25),
         ("link50", "same", 0.5), ("rep0", "opposite", 0.0), ("rep10", "opposite", 0.1)]


def parent(kind):
    g = np.zeros((N_TRAITS, 2), np.int8)
    g[0] = [0, 1]
    g[1] = [0, 1] if kind == "same" else [1, 0]
    return g


def formula(kind, r):
    if r is None:
        return 1 / 16
    return p_linked_both(r) if kind == "same" else (r / 2) ** 2


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0].keys()) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r.values()) + "\n")


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    rng = np.random.default_rng(NO)
    rows = []
    for name, kind, r in CASES:
        P = np.broadcast_to(parent(kind), (N, KIDS, N_TRAITS, 2))
        kid = cross(P, P, rng.random((N, KIDS, N_TRAITS, 2)), link_r=r)
        rr = is_rare(kid, FR)
        both = rr[..., 0] & rr[..., 1]
        f = formula(kind, r)
        rows.append({"case": name, "arrangement": kind, "link_r": "" if r is None else r,
                     "both_sim": float(both.mean()), "both_formula": f, "times_1_16_formula": f * 16,
                     "one_in_formula": (1 / f) if f > 0 else "",
                     "color_sim": float(rr[..., 0].mean()), "pattern_sim": float(rr[..., 1].mean()),
                     "pattern_given_color_sim": float(both.sum() / rr[..., 0].sum()),
                     "at_least_one_both_of4_sim": float(both.any(1).mean())})
    out = {"field_check": fc, "cases": rows,
           "main": {"indep": rows[0], "link0": rows[1]}}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    wcsv(RES / "cases.csv", rows)
    rs = np.round(np.arange(0, 0.51, 0.05), 2)
    wcsv(DATA / "curve_r.csv", [{"link_r": float(r), "same_formula": p_linked_both(r), "opposite_formula": (r / 2) ** 2} for r in rs])

    # 図1：別々と同じ組（r＝0）
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    sel = [rows[0], rows[1], rows[5]]
    labels = ["別々に伝わる", "同じ組で伝わる\n（強どうし・弱どうし）", "同じ組で伝わる\n（強・弱が逆に乗る）"]
    x = np.arange(3)
    ax.bar(x - 0.2, [100 * s["both_formula"] for s in sel], 0.4, color=LIGHT, label="式")
    ax.bar(x + 0.2, [100 * s["both_sim"] for s in sel], 0.4, color=BLUE, label="10,000回×4匹")
    for i, s in enumerate(sel):
        ax.text(i - 0.2, 100 * s["both_formula"] + 0.5, f"{100 * s['both_formula']:.2f}", ha="center", fontsize=9)
        ax.text(i + 0.2, 100 * s["both_sim"] + 0.5, f"{100 * s['both_sim']:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("色と模様の両方が珍しい子の割合（%）")
    ax.set_ylim(0, 30)
    ax.set_title("同じ組で伝わると、両方そろう子は1/16から1/4にも0にもなる")
    ax.legend(frameon=False, fontsize=9)
    save(fig, f"a{NO}_both_three_ways.png", SRC + "。入れかわりなし（r＝0）")

    # 図2：入れかわる割合と両方そろう子
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    rr_ = np.linspace(0, 0.5, 101)
    ax.plot(rr_, 100 * p_linked_both(rr_), color=BLUE, lw=2, label="式 ((1−r)/2)²（強どうし・弱どうし）")
    ax.plot(rr_, 100 * (rr_ / 2) ** 2, color=ORANGE, lw=2, label="式 (r/2)²（強・弱が逆に乗る）")
    ax.axhline(100 / 16, color=GRAY, ls="--", lw=1.2, label="別々に伝わる 1/16")
    same = [s for s in rows if s["arrangement"] == "same" and s["link_r"] != ""]
    opp = [s for s in rows if s["arrangement"] == "opposite"]
    ax.scatter([s["link_r"] for s in same], [100 * s["both_sim"] for s in same], color=BLUE, edgecolor=INK, zorder=5, s=36, label="10,000回×4匹")
    ax.scatter([s["link_r"] for s in opp], [100 * s["both_sim"] for s in opp], color=ORANGE, edgecolor=INK, zorder=5, s=36)
    ax.set_xlabel("色と模様の組が入れかわる割合 r")
    ax.set_ylabel("色と模様の両方が珍しい子の割合（%）")
    ax.set_ylim(0, 27)
    ax.set_title("入れかわりが半々（r＝0.5）になると1/16に戻る")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, f"a{NO}_both_by_r.png", SRC)

    # 図3：1つずつ見ると、どの決まりでも1/4
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    lab = ["別々", "同じ組\nr＝0", "r＝0.1", "r＝0.25", "r＝0.5", "逆の乗り方\nr＝0", "逆の乗り方\nr＝0.1"]
    x = np.arange(len(rows))
    ax.bar(x - 0.27, [100 * s["color_sim"] for s in rows], 0.27, color=LIGHT, label="色が珍しい子")
    ax.bar(x, [100 * s["pattern_sim"] for s in rows], 0.27, color=GRAY, label="模様が珍しい子")
    ax.bar(x + 0.27, [100 * s["both_sim"] for s in rows], 0.27, color=BLUE, label="両方が珍しい子")
    ax.axhline(25, color=INK, lw=0.8, ls=":")
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9)
    ax.set_ylabel("子の割合（%）")
    ax.set_ylim(0, 32)
    ax.set_title("1つずつ見るとどれも1/4。違うのは両方そろう割合だけ")
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center")
    save(fig, f"a{NO}_single_vs_both.png", SRC + "。点線は25%")
    print(json.dumps({"all_equal": fc["all_equal"], "rows": rows}, ensure_ascii=False))
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
