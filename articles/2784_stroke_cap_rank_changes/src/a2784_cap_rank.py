"""2784 上限を置くと、60人の順位は上限なしの順位と何人入れかわり、入れかわるのは上位と下位のどちらに多いのか？（打数の数え方）

共通の場（種2781）の同じ打数から、上限なしと上限あり（基準＋3）の4日の合計を作り、同じ合計は同じ順位として
順位が変わった人の数を数える。順が逆になった組の数と、順位の動きの大きさを並べる。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT

SRC = "出典：作成者が置いた架空のデータ（記事2784）"
NO = 2784
R = lambda x, n=4: c.round_half_up(x, n)


def rank_symbol(tot):
    """同じ合計を記号の若い順に分けた順位（1〜60が1人ずつ）"""
    return c.rank_min(tot.astype(np.int64) * 100 + np.arange(tot.shape[1])[None, :])


def measure(S, holes, add):
    C = c.cap(S, holes, add)
    t, u = c.totals(S).astype(np.int64), c.totals(C).astype(np.int64)
    rk, rc = c.rank_min(t), c.rank_min(u)
    ch, mv, top, cut = rk != rc, np.abs(rk - rc), rk <= 30, t > u
    lt, ltc = t[:, :, None] < t[:, None, :], u[:, :, None] < u[:, None, :]       # [大会, i, j]：i が j より上
    rev = lt & ltc.transpose(0, 2, 1)                                            # 上限なしで i が上、上限ありで j が上
    n_rev = rev.sum(axis=(1, 2))
    rev_top = (rev & top[:, :, None] & top[:, None, :]).sum(axis=(1, 2)).mean()
    rev_bot = (rev & ~top[:, :, None] & ~top[:, None, :]).sum(axis=(1, 2)).mean()
    in_rev = rev.any(axis=2) | rev.any(axis=1)                                   # 逆になった組に1つでも入っている人
    iu = np.triu_indices(t.shape[1], 1)
    tie0, tie1 = (t[:, :, None] == t[:, None, :])[:, iu[0], iu[1]], (u[:, :, None] == u[:, None, :])[:, iu[0], iu[1]]
    s0, s1 = rank_symbol(t), rank_symbol(u)
    chs = s0 != s1
    res = {"cap_add": add, "changed_people": R(ch.sum(1).mean()), "changed_top": R((ch & top).sum(1).mean()), "changed_bottom": R((ch & ~top).sum(1).mean()),
           "people_top": R(top.sum(1).mean()), "people_bottom": R((~top).sum(1).mean()),
           "changed_top_pct": R(ch[top].mean() * 100), "changed_bottom_pct": R(ch[~top].mean() * 100),
           "reversed_pairs": R(n_rev.mean()), "reversed_pairs_share_pct": R(n_rev.mean() / 1770 * 100),
           "reversed_both_top": R(rev_top), "reversed_both_bottom": R(rev_bot), "reversed_across": R(n_rev.mean() - rev_top - rev_bot),
           "tour_any_reversed_pct": R((n_rev > 0).mean() * 100), "people_in_reversed": R(in_rev.sum(1).mean()),
           "changed_not_in_reversed": R((ch & ~in_rev).sum(1).mean()),
           "tied_to_split_pairs": R((tie0 & ~tie1).sum(1).mean()), "split_to_tied_pairs": R((~tie0 & tie1).sum(1).mean()),
           "people_own_cut": R(cut.sum(1).mean()), "changed_own_cut": R((ch & cut).sum(1).mean()), "changed_own_uncut": R((ch & ~cut).sum(1).mean()),
           "mean_abs_move": R(mv.mean()), "mean_abs_move_top": R(mv[top].mean()), "mean_abs_move_bottom": R(mv[~top].mean()),
           "max_move": int(mv.max()), "moved_1_pct": R((mv == 1).mean() * 100), "moved_2_pct": R((mv == 2).mean() * 100),
           "moved_3_4_pct": R(((mv >= 3) & (mv <= 4)).mean() * 100), "moved_5plus_pct": R((mv >= 5).mean() * 100),
           "changed_people_symbol": R(chs.sum(1).mean()), "changed_top_symbol": R((chs & (s0 <= 30)).sum(1).mean()),
           "changed_bottom_symbol": R((chs & (s0 > 30)).sum(1).mean()),
           "winner_changed_pct": R((c.winner_countback(S, c.ORDER_LAST9) != c.winner_countback(C, c.ORDER_LAST9)).mean() * 100)}
    return res, rk, rc, ch, n_rev, rev, in_rev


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
    m, rk, rc, ch, n_rev, rev, in_rev = measure(S, holes, c.CAP_ADD)
    out["main"] = m
    mv = np.abs(rk - rc)
    # 上限なしの順位の10位ごと。逆になった組は、組の2人を半分ずつその人の順位の所に入れる
    half = (rev.sum(axis=2) + rev.sum(axis=1)) / 2
    bands = []
    for g in range(6):
        b = (rk > g * 10) & (rk <= g * 10 + 10)
        bands.append({"rank_no_cap": f"{g * 10 + 1}〜{g * 10 + 10}位", "people_per_tour": R(b.sum(1).mean()), "changed_per_tour": R((ch & b).sum(1).mean()),
                      "changed_pct": R(ch[b].mean() * 100), "mean_abs_move": R(mv[b].mean()), "reversed_pairs_half": R((half * b).sum(1).mean()),
                      "reversed_per_person": R(half[b].mean())})
    out["by_band"] = bands
    wcsv(RES / "by_band.csv", bands)
    per = ch.sum(1)
    out["per_tour"] = {k: {"q10": int(c.q_inv(x, .1)), "q50": int(c.q_inv(x, .5)), "q90": int(c.q_inv(x, .9)), "min": int(x.min()), "max": int(x.max())}
                       for k, x in (("changed_people", per), ("reversed_pairs", n_rev))}
    wcsv(DATA / "per_tour.csv", [{"tour": i + 1, "changed_people": int(per[i]), "reversed_pairs": int(n_rev[i])} for i in range(len(per))])
    # 確かめ：上限の置き方
    caps = [m if k == 3 else measure(S, holes, k)[0] for k in (2, 3, 4)]
    out["by_cap"] = caps
    wcsv(RES / "by_cap.csv", caps)
    del S, rev, in_rev, half
    print("main", round(time.time() - t0, 1), m)
    ref = []
    for k in range(1, 6):
        sd = NO * 100 + k
        h2, _, S2 = c.simulate_field(seed=sd)
        ref.append({"seed": sd, **measure(S2, h2, 3)[0]})
        del S2
    out["refield"] = ref
    wcsv(RES / "refield.csv", ref)
    with open(RES / "a2784_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    x = np.arange(6); lab = [b["rank_no_cap"] for b in bands]
    # 図1：順位帯ごとの人数と組
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0))
    for ax, key, yl, tt in [(axes[0], "changed_per_tour", "順位が変わった人（1大会の平均、人）", f"順位が変わった人：合計{m['changed_people']:.3f}人"),
                            (axes[1], "reversed_pairs_half", "順が逆になった組（1大会の平均、組）", f"順が逆になった組：合計{m['reversed_pairs']:.3f}組")]:
        z = [b[key] for b in bands]
        ax.bar(x, z, color=[BLUE] * 3 + [ORANGE] * 3, width=.64)
        for i, q in enumerate(z):
            ax.text(i, q + max(z) * .02, f"{R(q, 3):.3f}", ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=8.5); ax.set_ylim(0, max(z) * 1.14); ax.set_ylabel(yl, fontsize=10); ax.set_title(tt, fontsize=12)
        ax.set_xlabel("上限なしの順位", fontsize=10)
    fig.tight_layout()
    save(fig, "a2784_by_band.png", SRC + "。右の図は、組の2人を0.5組ずつそれぞれの順位の所に入れた")
    # 図2：1大会ごとの2つの数
    fig, ax = plt.subplots(figsize=(8.4, 4.3))
    ax.scatter(per, n_rev, s=14, color=BLUE, alpha=.35, edgecolors="none")
    ax.plot(m["changed_people"], m["reversed_pairs"], "D", color=ORANGE, ms=9, mec="white")
    ax.annotate(f"平均：{m['changed_people']:.3f}人・{m['reversed_pairs']:.3f}組", (m["changed_people"], m["reversed_pairs"]), xytext=(2, 41),
                fontsize=9.5, arrowprops={"arrowstyle": "-", "color": INK, "lw": .8})
    ax.set_xlim(0, 60); ax.set_ylim(0, n_rev.max() * 1.06)
    ax.set_xlabel("順位が変わった人（人、60人のうち）"); ax.set_ylabel("順が逆になった組（組、1,770組のうち）")
    ax.set_title("人の数は大きく、順が逆になった組は少なく出る（点は1大会）")
    save(fig, "a2784_people_vs_pairs.png", SRC)
    # 図3：上限の置き方
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9))
    for ax, key, yl in [(axes[0], "changed_people", "順位が変わった人（人）"), (axes[1], "reversed_pairs", "順が逆になった組（組）")]:
        z = [q[key] for q in caps]
        ax.bar(range(3), z, color=[LIGHT, BLUE, LIGHT], width=.58)
        for i, q in enumerate(z):
            ax.text(i, q + max(z) * .02, f"{R(q, 3):.3f}", ha="center", fontsize=9)
        ax.set_xticks(range(3)); ax.set_xticklabels(["基準＋2", "基準＋3", "基準＋4"]); ax.set_ylim(0, max(z) * 1.14); ax.set_ylabel(yl)
    fig.suptitle("上限を低くするほど、人も組も増える", fontsize=13); fig.tight_layout()
    save(fig, "a2784_by_cap.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
