"""2972 100人が遊んで1人も詰まなかった面のうち、本当は詰む開け方がある面は何%なのか？（鍵と扉）

1枚の面で遊ぶ人が詰む割合を p とすると、100人が別々に遊んで1人も詰まない割合は (1−p) の100乗。これを面で足して数える。
実際に乱数で100人ずつ遊ばせる確かめ、人数・遊び方・置き方を変えた確かめ、種を変えた場での確かめも行う。
"""
import json
import numpy as np
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 2961）。部屋20・扉8・鍵8"
M = 40_000
PEOPLE = (1, 3, 5, 10, 20, 30, 50, 100, 200, 500, 1000)
SEEDS = (296_101, 296_102, 296_103)


def pc(b, s=100):
    """幅つきの値 (平均, 下, 上) を s 倍する"""
    return [float(x) * s for x in b]


def wcsv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check():
    """共通の場の確かめの値と照らし合わせる"""
    got = rounded(field_check())
    return dict(expected=FIELD_EXPECTED, got=got, all_equal=got == FIELD_EXPECTED)


def field(play=False, **k):
    """面を作り、全部の開け方を調べる。最後の値は「面」の印"""
    L = make_levels(**k); R = solve(L, False, play)
    return L, R, usable(L, R)


def miss(R, u, m, scale=1.0):
    """m 人が遊んで1人も詰まない面のうち詰む面の割合と、詰む面のうち m 人で1人も詰まない割合。
    scale は、どの面でも詰む割合を同じ倍率で下げた遊ぶ人"""
    t = R["trap"][u]; q = np.where(t, (1 - np.clip(R["p"][u], 0, 1) * scale) ** m, 1.0)
    return pc(sum_ratio_band(q * t, q)), pc(mean_band(q[t])), float(q.sum()), float((q * t).sum())


def played(R, u, key):
    """実際に乱数で100人ずつ遊ばせる"""
    n = np.random.default_rng(key).binomial(100, np.clip(R["p"][u], 0, 1)); z = n == 0; t = R["trap"][u]
    return dict(n_none=int(z.sum()), n_trap=int((z & t).sum()), pct=pc(mean_band(t[z])))


def main():
    out = dict(field_check=check()); L, R, u = field(play=True); t = u & R["trap"]; p = R["p"][t]
    rows = []
    for m in PEOPLE:
        for name, s in (("でたらめ", 1.0), ("詰む割合が半分", .5), ("詰む割合が1割", .1)):
            a, b, n, k = miss(R, u, m, s)
            rows.append(dict(people=m, player=name, pct=a[0], low=a[1], high=a[2], unseen_pct=b[0], unseen_low=b[1], unseen_high=b[2], n_none=n, n_none_trap=k))
    get = {(r["people"], r["player"]): r for r in rows}; g = get[100, "でたらめ"]
    out["main"] = dict(n_use=int(u.sum()), n_trap=int(t.sum()), n_safe=int((u & ~t).sum()), trap_pct_of_use=pc(mean_band(R["trap"][u])),
                       pct=[g["pct"], g["low"], g["high"]], unseen=[g["unseen_pct"], g["unseen_low"], g["unseen_high"]],
                       n_none=g["n_none"], n_none_trap=g["n_none_trap"], played=played(R, u, [2972, 7]))
    # どんな面が見つからないで残るか：詰む割合ごと
    q = (1 - np.clip(p, 0, 1)) ** 100; edges = (0, .02, .03, .05, .1, 1.01); lev = []
    for a, b in zip(edges[:-1], edges[1:]):
        w = (p >= a) & (p < b)
        lev.append(dict(p_from_pct=a * 100, p_to_pct=min(b, 1) * 100, levels=int(w.sum()), share_of_trap_pct=float(w.mean() * 100),
                        none_stuck_pct=float(q[w].mean() * 100), share_of_missed_pct=float(q[w].sum() / q.sum() * 100)))
    out["by_p"] = lev; out["p_min_pct"] = float(p.min() * 100); out["p_median_pct"] = float(q_inv(p, .5) * 100)
    out["p_min_none_stuck_pct"] = float((1 - p.min()) ** 100 * 100)
    # ---- 種を変える ----
    out["other_seeds"] = []
    for i, sd in enumerate(SEEDS):
        L, S, v = field(play=True, seed=sd)
        out["other_seeds"].append(dict(seed=sd, levels=LEVELS, n_use=int(v.sum()), p100=miss(S, v, 100)[0], p10=miss(S, v, 10)[0],
                                       tenth100=miss(S, v, 100, .1)[0], played=played(S, v, [2972, 8 + i])))
        del L, S
    # ---- 置き方を変える ----
    var = []
    for name, k in (("鍵9本", dict(keys=9)), ("鍵10本", dict(keys=10)), ("鍵12本", dict(keys=12)), ("手前に置く決まり", dict(place="front")),
                    ("扉10・鍵10", dict(doors=10, keys=10, n=20_000)), ("出口でたらめ", dict(exit_rule="any")), ("輪2本", dict(loops=2)),
                    ("部屋15", dict(rooms=15)), ("部屋30", dict(rooms=30)), ("扉6・鍵6", dict(doors=6, keys=6)), ("扉7・鍵7", dict(doors=7, keys=7))):
        L, S, v = field(play=True, **{"n": M, **k}); a, b = miss(S, v, 100)[0], miss(S, v, 10)[0]
        var.append(dict(name=name, n_use=int(v.sum()), trap_pct=float(S["trap"][v].mean() * 100), pct100=a[0], low100=a[1], high100=a[2], pct10=b[0], low10=b[1], high10=b[2]))
        del L, S
    out["variants"] = var
    with open(RES / "a2972_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    wcsv(RES / "by_people.csv", rows); wcsv(RES / "variants.csv", var); wcsv(RES / "by_stuck_share.csv", lev)
    h, e = np.histogram(p * 100, bins=np.arange(0, 101, 5))
    wcsv(DATA / "stuck_share_hist.csv", [dict(from_pct=int(a), to_pct=int(b), levels=int(c)) for a, b, c in zip(e[:-1], e[1:], h)])

    # ---- 図1：人数ごとの中身 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); ms = (1, 5, 10, 30, 100); x = np.arange(len(ms))
    tr = np.array([get[m, "でたらめ"]["n_none_trap"] for m in ms]); al = np.array([get[m, "でたらめ"]["n_none"] for m in ms])
    ax.bar(x, al - tr, color=C_SAFE, width=.6, label="詰まない面"); ax.bar(x, tr, bottom=al - tr, color=C_TRAP, width=.6, label="詰む面（まだ誰も詰んでいないだけ）")
    for a, y, m in zip(x, al, ms):
        ax.text(a, y + 900, f"うち詰む面\n{round_half_up(get[m, 'でたらめ']['pct'], 2)}%", ha="center", fontsize=9.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{m}人" for m in ms]); ax.set_ylim(0, al[0] * 1.18); ax.yaxis.set_major_formatter(lambda v, _: f"{int(v):,}")
    ax.set_xlabel("1枚の面を遊んだ人の数"); ax.set_ylabel("1人も詰まなかった面の数（見込み）"); ax.legend(frameon=False)
    ax.set_title("人数が少ないと、1人も詰まない面に詰む面が多くまざる")
    save(fig, "a2972_none_stuck_mix.png", SRC + "、輪のない面79,610枚", y=-0.03)
    # ---- 図2：人数と遊び方 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for name, st, mk, lb in (("詰む割合が1割", ":", "^", "詰む割合が、でたらめの1割の人"), ("詰む割合が半分", "--", "s", "詰む割合が、でたらめの半分の人"), ("でたらめ", "-", "o", "でたらめに開ける人")):
        ax.plot(PEOPLE, [get[m, name]["pct"] for m in PEOPLE], color=C_TRAP, ls=st, marker=mk, ms=6, lw=2, label=f"{lb}（100人で{round_half_up(get[100, name]['pct'], 2)}%）")
    ax.set_xscale("log"); ax.set_xticks([1, 3, 10, 30, 100, 300, 1000]); ax.set_xticklabels(["1", "3", "10", "30", "100", "300", "1,000"]); ax.minorticks_off()
    ax.set_ylim(0, 92); ax.set_yticks(range(0, 81, 10)); ax.plot([100, 100], [0, 70], color=GRAY, lw=.8)
    ax.set_xlabel("1枚の面を遊んだ人の数（目盛りはおよそ3倍ずつ）"); ax.set_ylabel("1人も詰まなかった面のうち、\n詰む面の割合（%）"); ax.legend(frameon=False, loc="upper right", fontsize=10)
    ax.set_title("詰みにくい人ばかりだと、100人でも詰む面が残る")
    save(fig, "a2972_people_and_players.png", SRC + "、輪のない面", y=-0.03)
    # ---- 図3：見つからないで残るのはどんな面か ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); xx = np.arange(len(lev)); w = .38
    a = [r["share_of_trap_pct"] for r in lev]; b = [r["share_of_missed_pct"] for r in lev]
    ax.bar(xx - w / 2, a, w, color=C_TRAP, label="詰む面の全部"); ax.bar(xx + w / 2, b, w, color="white", edgecolor=C_TRAP, hatch="///", label="100人で1人も詰まなかった詰む面")
    for i, (c, d) in enumerate(zip(a, b)):
        ax.text(i - w / 2, c + 1.5, f"{round_half_up(c, 1)}%", ha="center", fontsize=9); ax.text(i + w / 2, d + 1.5, f"{round_half_up(d, 1)}%", ha="center", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels(["2%未満", "2〜3%", "3〜5%", "5〜10%", "10%以上"]); ax.set_ylim(0, 105)
    ax.set_xlabel("その面で、でたらめに開ける人が詰む割合"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("100人で見つからないのは、詰む割合の小さい面")
    save(fig, "a2972_which_levels_are_missed.png", SRC + "、輪のない面", y=-0.03)
    print("一致", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
