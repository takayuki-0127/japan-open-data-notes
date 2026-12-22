"""2783 1つの穴の打数に基準＋3の上限を置くと、上限で打ち切られる穴は全体の何%で、4日の合計は平均何打少なく記録されるのか？（打数の数え方）

共通の場（種2781、1,000大会×4日×60人×18の穴）の打数をそのまま使い、基準＋3を超えた穴を基準＋3と記録し直す。
打ち切られた穴の割合と、4日の合計が少なく記録された打数を数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT

SRC = "出典：作成者が置いた架空のデータ（記事2783）"
NO = 2783
R = lambda x, n=4: c.round_half_up(x, n)


def measure(S, holes, a, add):
    par = holes["par"]
    ex = np.maximum(S - (par + add), 0)                 # 上限を超えた打数
    cut = ex.sum(axis=(1, 3))                           # 選手・大会ごとの、少なく記録される打数
    tot, totc = c.totals(S), c.totals(c.cap(S, holes, add))
    assert (tot - totc == cut).all() and (totc <= tot).all()
    od = np.argsort(-a, kind="stable")
    hit = ex > 0
    return {"cap_add": add, "capped_holes": int(hit.sum()), "capped_share_pct": R(hit.mean() * 100),
            "capped_holes_per_player_tour": R(hit.sum(axis=(1, 3)).mean()), "excess_per_capped_hole": R(ex[hit].mean()),
            "cut_total4_mean": R(cut.mean()), "players_cut_pct": R((cut > 0).mean() * 100),
            "cut_mean_if_any": R(cut[cut > 0].mean()), "cut_max": int(cut.max()),
            "cut_top10": R(cut[:, od[:10]].mean()), "cut_bottom10": R(cut[:, od[-10:]].mean()),
            "share_top10_pct": R(hit[:, :, od[:10]].mean() * 100), "share_bottom10_pct": R(hit[:, :, od[-10:]].mean() * 100)}, ex, cut


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = c.field_check()
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}
    holes, pl, S = c.simulate_field()
    par, a = holes["par"], pl["a"]
    m, ex, cut = measure(S, holes, a, c.CAP_ADD)
    tot = c.totals(S)
    m.update({"all_holes": int(S.size), "total4_mean": R(tot.mean()), "total4_capped_mean": R((tot - cut).mean())})
    out["main"] = m
    # 1つの大会で少なく記録された打数の分かれ方
    dist = [{"cut_strokes": (str(k) if k < 6 else "6以上"), "players_pct": R(((cut == k) if k < 6 else (cut >= 6)).mean() * 100)} for k in range(7)]
    out["cut_dist"] = dist
    wcsv(DATA / "cut_dist.csv", dist)
    # 超えた打数の分かれ方（打ち切られた穴の中）
    v = ex[ex > 0]
    out["excess_dist_pct"] = {("1", "2", "3", "4以上")[k - 1]: R(((v == k) if k < 4 else (v >= 4)).mean() * 100) for k in range(1, 5)}
    byp = [{"par": k, "capped_share_pct": R((ex[..., par == k] > 0).mean() * 100),
            "cut_total4_part": R(ex[..., par == k].sum(axis=(1, 3)).mean())} for k in (3, 4, 5)]
    out["by_par"] = byp
    # 腕前の順に10人ずつ
    od = np.argsort(-a, kind="stable")
    grp = []
    for g in range(6):
        ids = od[g * 10:(g + 1) * 10]
        grp.append({"skill_rank": f"{g * 10 + 1}〜{g * 10 + 10}位", "a_mean": R(a[ids].mean()), "capped_share_pct": R((ex[:, :, ids] > 0).mean() * 100),
                    "cut_total4": R(cut[:, ids].mean()), "players_cut_pct": R((cut[:, ids] > 0).mean() * 100),
                    "total4_mean": R(tot[:, ids].mean()), "total4_capped_mean": R((tot - cut)[:, ids].mean())})
    out["by_skill"] = grp
    gap0 = tot[:, od[-10:]].mean() - tot[:, od[:10]].mean()
    gap1 = (tot - cut)[:, od[-10:]].mean() - (tot - cut)[:, od[:10]].mean()
    out["gap_bottom10_top10"] = {"no_cap": R(gap0), "capped": R(gap1), "shrink": R(gap0 - gap1)}
    wcsv(RES / "by_skill.csv", grp)
    wcsv(DATA / "players.csv", [{"player": f"P{i + 1:02d}", "a": R(a[i]), "skill_rank": int(np.where(od == i)[0][0]) + 1,
                                 "capped_share_pct": R((ex[:, :, i] > 0).mean() * 100), "cut_total4": R(cut[:, i].mean())} for i in range(60)])
    # 確かめ：上限の置き方
    caps = [m if k == 3 else measure(S, holes, a, k)[0] for k in (2, 3, 4)]
    caps = [{k: v for k, v in x.items() if k not in ("all_holes", "total4_mean", "total4_capped_mean")} for x in caps]
    out["by_cap"] = caps
    wcsv(RES / "by_cap.csv", caps)
    pcut = cut.mean(axis=0)
    del S, ex
    print("main", round(time.time() - t0, 1), m)
    ref = []
    for k in range(1, 6):
        sd = NO * 100 + k
        h2, p2, S2 = c.simulate_field(seed=sd)
        ref.append({"seed": sd, "a_mean": R(p2["a"].mean()), **measure(S2, h2, p2["a"], 3)[0]})
        del S2
    out["refield"] = ref
    wcsv(RES / "refield.csv", ref)
    with open(RES / "a2783_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # 図1：少なく記録された打数の分かれ方
    fig, ax = plt.subplots(figsize=(8.4, 4.1))
    y = [d["players_pct"] for d in dist]
    ax.bar(range(7), y, color=[GRAY] + [BLUE] * 6, width=0.62)
    for i, q in enumerate(y):
        ax.text(i, q + 1, f"{q:.4f}%", ha="center", fontsize=9)
    ax.set_xticks(range(7)); ax.set_xticklabels([d["cut_strokes"] for d in dist]); ax.set_ylim(0, max(y) * 1.15)
    ax.set_xlabel("上限で少なく記録された打数（4日の合計）"); ax.set_ylabel("選手・大会の割合（%）")
    ax.set_title(f"平均は{m['cut_total4_mean']:.4f}打。約6割の選手・大会では1打も減らない")
    save(fig, "a2783_cut_dist.png", SRC)
    # 図2：腕前ごと
    fig, ax = plt.subplots(figsize=(8.4, 4.1))
    ax.scatter(a, pcut, color=BLUE, s=32, zorder=3)
    ax.axhline(m["cut_total4_mean"], color=ORANGE, lw=1.4)
    ax.text(a.max(), m["cut_total4_mean"] + .03, f"60人の平均{m['cut_total4_mean']:.4f}打", ha="right", fontsize=9)
    ax.set_ylim(0, pcut.max() * 1.1); ax.set_xlabel("腕前 a（右ほど上手）"); ax.set_ylabel("少なく記録された打数（4日、1,000大会の平均）")
    ax.set_title("腕前の下の選手ほど、上限で多く減る（点は選手60人）")
    save(fig, "a2783_cut_by_skill.png", SRC)
    # 図3：上限の置き方
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    for ax, key, yl, fm in [(axes[0], "capped_share_pct", "打ち切られた穴の割合（%）", "{:.4f}%"), (axes[1], "cut_total4_mean", "4日の合計で減る打数（平均）", "{:.4f}打")]:
        z = [q[key] for q in caps]
        ax.bar(range(3), z, color=[LIGHT, BLUE, LIGHT], width=0.58)
        for i, q in enumerate(z):
            ax.text(i, q + max(z) * .02, fm.format(q), ha="center", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(["基準＋2", "基準＋3", "基準＋4"]); ax.set_ylim(0, max(z) * 1.14); ax.set_ylabel(yl)
    fig.suptitle("上限を1打動かすと、割合も減る打数も数倍変わる", fontsize=13); fig.tight_layout()
    save(fig, "a2783_by_cap.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
