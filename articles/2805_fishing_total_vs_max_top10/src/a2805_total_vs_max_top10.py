"""2805 合計の重さで並べるのと1匹の最大で並べるのとで、100人の上位10人は何人入れかわるのか？（釣り大会の重さ）

共通の場（場の種2805、選手100人・5時間・1,000大会）で、合計の上位10人のうち1匹の最大の上位10人に入らない人の数を
大会ごとに数える。確かめに、匹数・重い順5匹の合計との入れかわり、重さの山の幅、大会の時間、上位の人数、
場の作り直し（種 280501〜280505）を並べる。"""
import json
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import BLUE, ORANGE, GRAY, INK, LIGHT, RES, DATA, save

R = lambda x, n=4: c.round_half_up(x, n)
SE = lambda x: R(np.std(x, ddof=1) / np.sqrt(len(x)))
SRC = "出典：作成者が置いた架空のデータ（記事2805）。架空の釣り大会、乱数の種 2805"


def swap(s, other="max", k=10):
    """合計の上位k人のうち、もう1つの物差しの上位k人に入らない人の数（大会ごと）"""
    return k - (c.top_k(s["total"], k) & c.top_k(s[other], k)).sum(axis=1)


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in ks) + "\n")


def main():
    got = c.field_check()
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}
    f = c.make_field()
    s = c.scores(c.catch(f))
    d = swap(s)
    tt, tm = c.top_k(s["total"]), c.top_k(s["max"])
    rt, rm = c.rank_avg(s["total"]), c.rank_avg(s["max"])
    out_only, in_only = tt & ~tm, tm & ~tt        # 合計だけの上位、最大だけの上位
    out["main"] = {
        "swap_mean": R(d.mean()), "swap_se": SE(d), "swap_median": int(c.q_inv(d, .5)),
        "swap_q10": int(c.q_inv(d, .1)), "swap_q90": int(c.q_inv(d, .9)), "swap_min": int(d.min()), "swap_max": int(d.max()),
        "random_formula": 9.0, "stay_mean": R(10 - d.mean()),
        "share_5_or_more_pct": R((d >= 5).mean() * 100),
        "same_first_pct": R((s["total"].argmax(1) == s["max"].argmax(1)).mean() * 100),
        "total_only_people": int(out_only.sum()), "total_only_rank_in_max_mean": R(rm[out_only].mean()),
        "total_only_rank_in_max_median": R(c.q_inv(rm[out_only], .5)),
        "max_only_rank_in_total_mean": R(rt[in_only].mean()), "max_only_rank_in_total_median": R(c.q_inv(rt[in_only], .5)),
        "total_only_count_mean": R(s["count"][out_only].mean()), "both_count_mean": R(s["count"][tt & tm].mean()),
        "max_only_count_mean": R(s["count"][in_only].mean()),
        "total_only_max_g_mean": R(s["max"][out_only].mean()), "both_max_g_mean": R(s["max"][tt & tm].mean()),
        "max_only_max_g_mean": R(s["max"][in_only].mean()),
        "tenth_tie_total_tours": int((np.sort(s["total"], 1)[:, -10] == np.sort(s["total"], 1)[:, -11]).sum()),
        "tenth_tie_max_tours": int((np.sort(s["max"], 1)[:, -10] == np.sort(s["max"], 1)[:, -11]).sum())}
    out["vs_other"] = {q: {"mean": R(swap(s, q).mean()), "se": SE(swap(s, q))} for q in ("max", "count", "top5")}
    rob = []

    def add(name, dd, k=10):
        rob.append({"variant": name, "top_n": k, "swap_mean": R(dd.mean()), "swap_se": SE(dd),
                    "swap_pct_of_top": R(dd.mean() / k * 100), "random_formula": R(k * (1 - k / 100))})
    add("主な置き方", d)
    for sg in (.3, .9): add(f"重さの山の幅{sg}", swap(c.scores(c.catch(f, sig=sg))))
    for h in (2.5, 10): add(f"大会の時間{h:g}時間", swap(c.scores(c.catch(f, hours=h))))
    for k in (5, 20): add(f"上位{k}人", swap(s, k=k), k)
    for k in range(1, 6): add(f"場の作り直し{k}", swap(c.scores(c.catch(c.make_field(seed=280500 + k)))))
    out["robust"] = rob
    with open(RES / "a2805_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", rob)
    cnt = np.bincount(d, minlength=11)
    wcsv(DATA / "swap_distribution.csv", [{"swapped": i, "tournaments": int(v)} for i, v in enumerate(cnt)])
    wcsv(DATA / "tournament1.csv", [{"angler": f"A{i + 1:03d}", "total_g": int(s["total"][0, i]), "max_g": int(s["max"][0, i]),
         "count": int(s["count"][0, i]), "top10_total": int(tt[0, i]), "top10_max": int(tm[0, i])} for i in range(100)])

    # 図1：入れかわる人数の分布
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(range(11), cnt, color=BLUE, width=.7)
    for i, v in enumerate(cnt):
        if v: ax.text(i, v + 4, f"{v}", ha="center", fontsize=9, zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
    m = out["main"]["swap_mean"]
    ax.axvline(m, color=ORANGE, lw=1.8, label=f"1,000大会の平均 {m:.3f}人")
    ax.axvline(9, color=GRAY, lw=1.6, ls="--", label="でたらめに選び直したときの平均 9人（式）")
    ax.set_xticks(range(11)); ax.set_ylim(0, cnt.max() * 1.32)
    ax.set_xlabel("合計の上位10人のうち、1匹の最大の上位10人に入らない人の数"); ax.set_ylabel("大会の数（1,000大会のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("上位10人のうち入れかわる人数の散らばり")
    save(fig, "a2805_swap_distribution.png", SRC)

    # 図2：大会1の100人
    fig, ax = plt.subplots(figsize=(7.6, 5))
    T, M = s["total"][0], s["max"][0]; a, b = tt[0], tm[0]
    for mask, col, lab in [(~a & ~b, LIGHT, "どちらの上位10人でもない"), (a & ~b, BLUE, "合計だけ上位10人"),
                           (~a & b, ORANGE, "1匹の最大だけ上位10人"), (a & b, INK, "両方で上位10人")]:
        ax.scatter(T[mask], M[mask], s=34, color=col, label=f"{lab}（{mask.sum()}人）")
    ax.set_xlim(-150, None); ax.set_ylim(-80, M.max() * 1.3)
    ax.set_xlabel("合計の重さ（g）"); ax.set_ylabel("1匹の最大（g）")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2); ax.set_title("1つ目の大会の100人")
    save(fig, "a2805_tournament1.png", SRC + "（1つ目の大会）")

    # 図3：置き方を変える（上位10人のもの）
    rows = [("重い順5匹の合計と比べる", out["vs_other"]["top5"]["mean"], LIGHT), ("匹数と比べる", out["vs_other"]["count"]["mean"], LIGHT),
            ("1匹の最大と比べる（主）", m, BLUE)] + [(r["variant"], r["swap_mean"], ORANGE) for r in rob[1:5]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=.62)
    for yy, r in zip(y, rows): ax.text(r[1] + .08, yy, f"{r[1]:.3f}人", va="center", fontsize=9)
    ax.axvline(9, color=GRAY, ls="--", lw=1.4); ax.text(9.05, len(rows) - .45, "でたらめ 9人", fontsize=8.5, color=GRAY)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=9.5); ax.set_xlim(0, 10.4)
    ax.set_xlabel("合計の上位10人のうち入れかわる人数（1,000大会の平均）")
    ax.set_title("比べる物差しと置き方を変えたとき", pad=16)
    save(fig, "a2805_variants.png", SRC + "。橙は1匹の最大と比べ、置き方を1つだけ変えた値")
    print(json.dumps({k: v for k, v in out.items() if k != "field_check"}, ensure_ascii=False, indent=0), got == c.FIELD_EXPECTED)


if __name__ == "__main__":
    main()
