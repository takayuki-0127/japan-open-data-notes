"""2785 基準より1打少なく入る穴の割合は、腕前が上位1割の選手と真ん中の選手とで何倍違うのか？（打数の数え方）

企画166の共通の場（場の種2781、上限なしの打数）をそのまま使い、腕前の順で1〜6位と28〜33位の、
打数がちょうど「基準−1」の穴の割合を比べる。場を作り直す確かめの種は 2785×100＋k（k＝1〜5）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT

T0 = time.time()
R = lambda x, n=4: c.round_half_up(x, n)


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def check():
    got = c.field_check()
    return {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}


def dump(no, out):
    with open(RES / f"a{no}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - T0, 1))


SRC = "出典：作成者が置いた架空のデータ（記事2785）"
GROUPS = {"top6": slice(0, 6), "mid6": slice(27, 33), "bottom6": slice(54, 60)}
JP = {"top6": "上位1割\n（1〜6位）", "mid6": "真ん中\n（28〜33位）", "bottom6": "下位1割\n（55〜60位）"}


def shares(o):
    """o：打数−基準。割合（%）と平均"""
    return {"minus1_pct": R((o == -1).mean() * 100), "minus1_or_less_pct": R((o <= -1).mean() * 100),
            "minus2_or_less_pct": R((o <= -2).mean() * 100), "par_pct": R((o == 0).mean() * 100),
            "over_pct": R((o >= 1).mean() * 100), "mean_over": R(o.mean())}


def ratio(o, a, b, f=lambda x: x == -1):
    return R(f(o[:, :, a]).mean() / f(o[:, :, b]).mean())


def main():
    out = {"field_check": check()}
    holes, pl, S = c.simulate_field()
    par = holes["par"]
    o = S - par
    order = np.argsort(-pl["a"], kind="stable")
    g = {k: order[s] for k, s in GROUPS.items()}
    m = {}
    for k, idx in g.items():
        m[k] = {"players": [f"P{i + 1:02d}" for i in idx], "skill_mean": R(pl["a"][idx].mean()),
                "near_p_mean": R(pl["p"][idx].mean()), **shares(o[:, :, idx])}
        m[k]["minus1_per_day"] = R((o[:, :, idx] == -1).sum(axis=3).mean())
    m["ratio_top_over_mid"] = ratio(o, g["top6"], g["mid6"])
    m["ratio_mid_over_bottom"] = ratio(o, g["mid6"], g["bottom6"])
    m["ratio_top_over_bottom"] = ratio(o, g["top6"], g["bottom6"])
    m["diff_points_top_mid"] = R(((o[:, :, g["top6"]] == -1).mean() - (o[:, :, g["mid6"]] == -1).mean()) * 100)
    m["ratio_minus1_or_less"] = ratio(o, g["top6"], g["mid6"], lambda x: x <= -1)
    m["ratio_over_mid_over_top"] = ratio(o, g["mid6"], g["top6"], lambda x: x >= 1)
    # 大会ごと（6人×72穴）
    nt = (o[:, :, g["top6"]] == -1).sum(axis=(1, 2, 3)); nm = (o[:, :, g["mid6"]] == -1).sum(axis=(1, 2, 3))
    m["tour_top_more_pct"] = R((nt > nm).mean() * 100); m["tour_equal_pct"] = R((nt == nm).mean() * 100)
    q = nt / nm
    m["tour_ratio_q10_q90"] = [R(c.q_inv(q, 0.1)), R(c.q_inv(q, 0.9))]
    # 1日・1人の数
    dt = (o[:, :, g["top6"]] == -1).sum(axis=3); dm = (o[:, :, g["mid6"]] == -1).sum(axis=3)
    m["day_zero_pct_top_mid"] = [R((dt == 0).mean() * 100), R((dm == 0).mean() * 100)]
    out["main"] = m

    by_par = []
    for k in (3, 4, 5):
        h = par == k
        r = {"par": k, "holes": int(h.sum())}
        for n in g:
            r[n + "_minus1_pct"] = R((o[:, :, g[n]][..., h] == -1).mean() * 100)
        r["ratio_top_over_mid"] = ratio(o[..., h], g["top6"], g["mid6"])
        by_par.append(r)
    out["by_par"] = by_par

    # 組の切り方
    cut = []
    for name, a, b in [("上位1〜6位と28〜33位（主な比べ）", (0, 6), (27, 33)), ("上位1〜3位と28〜33位", (0, 3), (27, 33)),
                       ("上位1〜10位と26〜35位", (0, 10), (25, 35)), ("上位1〜6位と21〜40位", (0, 6), (20, 40))]:
        A, B = order[slice(*a)], order[slice(*b)]
        cut.append({"variant": name, "top_pct": R((o[:, :, A] == -1).mean() * 100), "mid_pct": R((o[:, :, B] == -1).mean() * 100),
                    "ratio": ratio(o, A, B)})
    out["group_cut"] = cut

    players = [{"player": f"P{i + 1:02d}", "skill_rank": n + 1, "skill_a": R(pl["a"][i]),
                "minus1_pct": R((o[:, :, i] == -1).mean() * 100), "over_pct": R((o[:, :, i] >= 1).mean() * 100)}
               for n, i in enumerate(order)]
    del S, o

    reb = []
    for k in range(1, 6):
        h2, p2, S2 = c.simulate_field(seed=2785 * 100 + k)
        o2 = S2 - h2["par"]; od = np.argsort(-p2["a"], kind="stable")
        A, B = od[:6], od[27:33]
        reb.append({"seed": 278500 + k, "skill_top6": R(p2["a"][A].mean()), "skill_mid6": R(p2["a"][B].mean()),
                    "top6_pct": R((o2[:, :, A] == -1).mean() * 100), "mid6_pct": R((o2[:, :, B] == -1).mean() * 100),
                    "ratio": ratio(o2, A, B)})
        del S2, o2
    out["rebuild"] = reb
    wcsv(RES / "by_par.csv", by_par); wcsv(RES / "rebuild.csv", reb); wcsv(RES / "group_cut.csv", cut)
    wcsv(DATA / "players_minus1.csv", players)

    # 図1：打数の内わけ
    fig, ax = plt.subplots(figsize=(8, 4))
    keys = list(g); y = np.arange(3); left = np.zeros(3)
    parts = [("minus1_or_less_pct", "基準より少ない", BLUE, "white"), ("par_pct", "基準ちょうど", LIGHT, INK), ("over_pct", "基準より多い", ORANGE, INK)]
    for f, lab, col, tc in parts:
        v = np.array([m[k][f] for k in keys])
        ax.barh(y, v, left=left, color=col, label=lab, height=0.55, edgecolor="white", linewidth=2)
        for i in range(3):
            ax.text(left[i] + v[i] / 2, i, f"{v[i]:.2f}%", ha="center", va="center", fontsize=9.5, color=tc)
        left += v
    ax.set_yticks(y); ax.set_yticklabels([JP[k] for k in keys]); ax.invert_yaxis(); ax.set_xlim(0, 100)
    ax.set_xlabel("穴の割合（%）"); ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=9)
    ax.set_title("腕前の3つの組の、穴ごとの打数の内わけ")
    save(fig, "a2785_breakdown.png", SRC + "。基準より少ない穴には2打以上少ない穴も含む", y=-0.14)

    # 図2：60人
    fig, ax = plt.subplots(figsize=(8, 4.4))
    v = np.array([p["minus1_pct"] for p in players]); a = np.array([p["skill_a"] for p in players])
    for lab, s, cc in [("ほかの選手", None, GRAY), ("上位1割（1〜6位）", slice(0, 6), BLUE), ("真ん中（28〜33位）", slice(27, 33), ORANGE)]:
        if s is None:
            mk = np.ones(60, bool); mk[0:6] = False; mk[27:33] = False
            ax.scatter(a[mk], v[mk], s=28, color=cc, label=lab)
        else:
            ax.scatter(a[s], v[s], s=42, color=cc, label=lab)
    ax.set_ylim(0, None); ax.set_xlabel("腕前 a（大きいほど上手）"); ax.set_ylabel("基準より1打少ない穴の割合（%）")
    ax.legend(frameon=False, loc="lower right", fontsize=9); ax.set_title("60人の腕前と、基準より1打少ない穴の割合")
    save(fig, "a2785_players.png", SRC)

    # 図3：基準ごと
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(3)
    for j, (n, cc, lab) in enumerate([("top6", BLUE, "上位1割"), ("mid6", ORANGE, "真ん中")]):
        vv = [r[n + "_minus1_pct"] for r in by_par]
        ax.bar(x + (j - 0.5) * 0.36, vv, 0.34, color=cc, label=lab)
        for i, t in enumerate(vv):
            ax.text(x[i] + (j - 0.5) * 0.36, t + 0.4, f"{t:.2f}%", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"基準{r['par']}（{r['holes']}穴）\n{r['ratio_top_over_mid']:.3f}倍" for r in by_par])
    ax.set_ylim(0, max(r["top6_minus1_pct"] for r in by_par) * 1.2)
    ax.set_ylabel("基準より1打少ない穴の割合（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("基準の打数ごとに見た割合")
    save(fig, "a2785_by_par.png", SRC)
    dump(2785, out)


if __name__ == "__main__":
    main()
