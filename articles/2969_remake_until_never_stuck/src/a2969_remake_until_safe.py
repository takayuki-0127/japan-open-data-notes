"""2969 詰む面を作り直す決まりで、詰まない面を1枚作るまでに平均何回作り直すのか？（鍵と扉）

共通の場の100,000枚を番号の順に作ったとみなし、詰まない面が出るまでに捨てた枚数を数える。
そのうえで、面ごと作り直すのと、つながりと扉を残して鍵だけ置き直すのとで、長く続く割合がどう違うかを比べる。
"""
import json
import numpy as np
from common import *

SRC = "出典：作成者が置いた架空の場（乱数の種 2961・2969000〜2969199）"
M = 40_000                       # 確かめの面の数
REKEY_N, REKEY_T = 4_000, 200    # 鍵だけ置き直す面の数と、鍵を置く回数の上限
MARKS = (5, 10, 20, 50, 100)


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


def tries(good):
    """番号の順に見て、good の面が出るまでに捨てた枚数（1枚目で出たら0回）"""
    w = np.nonzero(good)[0]
    return np.diff(np.concatenate([[-1], w])) - 1


def summary(r, q):
    """作り直した回数 r のまとめ。q は1枚が詰まない面になる割合"""
    return dict(n=len(r), good_pct=q * 100, mean=pc(mean_band(r), 1), formula=1 / q - 1,
                q50=int(q_inv(r, .5)), q90=int(q_inv(r, .9)), max=int(r.max()),
                over_pct={str(z): pc(mean_band(r > z)) for z in MARKS[:4]},
                over_formula_pct={str(z): float((1 - q) ** (z + 1) * 100) for z in MARKS})


def rekey(layout_seed, key_seed, n, rounds):
    """扉なしの面を除いた n 枚のつながり・扉・出口を残し、鍵だけを rounds 回置く。
    返り値：面と、回×面の「詰まない面になったか」"""
    L0 = make_levels(seed=layout_seed, n=n * 2)
    L0 = take(L0, np.nonzero(L0["xreg"] != 0)[0][:n])
    good = np.zeros((rounds, n), bool)
    for t in range(rounds):
        L = make_levels(seed=key_seed + t, n=n, layout=L0); R = solve(L, False, False)
        good[t] = R["ok"] & ~R["trap"]
    return L0, good


def first_hit(good):
    """初めて詰まない面になるまでに置き直した回数。一度も出なければ rounds"""
    return np.where(good.any(0), good.argmax(0), len(good))


def main():
    out = dict(field_check=check())
    # ---- 面ごと作り直す ----
    L, R, u = field(); safe = u & ~R["trap"]; nodoor = L["xreg"] == 0; r0 = tries(safe)
    out["main"] = summary(r0, float(safe.mean()))
    out["main"].update(n_levels=len(safe), n_use=int(u.sum()), n_safe=int(safe.sum()),
                       thrown=dict(trap=int((u & R["trap"]).sum()), nosol=int((~nodoor & ~R["ok"]).sum()), nodoor=int(nodoor.sum())),
                       trap_pct_of_use=pc(mean_band(R["trap"][u])))
    # 何を「作り直し」に数えるか
    count_rule = []
    for name, m in (("詰む面・着けない面・扉なしの面", np.ones(len(u), bool)), ("詰む面・着けない面", ~nodoor), ("詰む面だけ", u)):
        r = tries(safe[m]); q = float(safe[m].mean())
        count_rule.append(dict(rule=name, good_pct=q * 100, mean=pc(mean_band(r), 1), formula=1 / q - 1,
                               over20=pc(mean_band(r > 20)), over20_formula=float((1 - q) ** 21 * 100), over50_formula=float((1 - q) ** 51 * 100)))
    out["count_rule"] = count_rule
    del L, R

    # ---- 置き方を変える ----
    var = []; rf = None
    for name, k in (("手前に置く決まり", dict(place="front")), ("鍵9本", dict(keys=9)), ("鍵10本", dict(keys=10)), ("2色", dict(colors=2)),
                    ("出口でたらめ", dict(exit_rule="any", n=M)), ("輪2本", dict(loops=2, n=M)), ("部屋15", dict(rooms=15, n=M)),
                    ("部屋30", dict(rooms=30, n=M)), ("扉6・鍵6", dict(doors=6, keys=6, n=M)), ("扉7・鍵7", dict(doors=7, keys=7, n=M))):
        L, R, u = field(**k); g = u & ~R["trap"]; r = tries(g); b = mean_band(r)
        if rf is None:
            rf = r
        var.append(dict(name=name, levels=len(g), good_pct=float(g.mean() * 100), mean=float(b[0]), low=float(b[1]), high=float(b[2]),
                        q90=int(q_inv(r, .9)), over20_pct=float((r > 20).mean() * 100)))
        del L, R
    out["variants"] = var
    # ---- 種を変える ----
    out["other_seeds"] = []
    for sd in (296101, 296102, 296103):
        L, R, u = field(seed=sd); g = u & ~R["trap"]; r = tries(g)
        out["other_seeds"].append(dict(seed=sd, levels=len(g), good_pct=float(g.mean() * 100), mean=pc(mean_band(r), 1), over20=pc(mean_band(r > 20))))
        del L, R

    # ---- 鍵だけ置き直す ----
    L0, good = rekey(FIELD_SEED, 2969_000, REKEY_N, REKEY_T); f = first_hit(good); p = good.mean(0)
    out["rekey"] = dict(n=REKEY_N, rounds=REKEY_T, one_try_pct=pc(mean_band(p)), p_q10=float(q_inv(p, .1) * 100), p_q50=float(q_inv(p, .5) * 100),
                        p_q90=float(q_inv(p, .9) * 100), q50=int(q_inv(f, .5)), q90=int(q_inv(f, .9)),
                        over={str(z): pc(mean_band(f > z)) for z in MARKS}, never=pc(mean_band(~good.any(0))), n_never=int((~good.any(0)).sum()),
                        mean_at_least=pc(mean_band(f), 1))
    start = (L0["region"] == 0).sum(1); rows = []
    for a, b in ((1, 1), (2, 2), (3, 4), (5, 7), (8, 20)):
        m = (start >= a) & (start <= b)
        rows.append(dict(start_rooms=f"{a}" if a == b else (f"{a}〜{b}" if b < 20 else f"{a}以上"), n=int(m.sum()), one_try=pc(mean_band(p[m])),
                         over20=pc(mean_band(f[m] > 20)), n_over20=int((f[m] > 20).sum())))
    out["rekey"]["by_start_rooms"] = rows
    out["rekey"]["other_seeds"] = []
    for i, sd in enumerate((296101, 296102, 296103)):
        _, g2 = rekey(sd, 2969_200 + 60 * i, 1_500, 60); f2 = first_hit(g2)
        out["rekey"]["other_seeds"].append(dict(seed=sd, n=1500, rounds=60, one_try_pct=pc(mean_band(g2.mean(0))),
                                                over20=pc(mean_band(f2 > 20)), over50=pc(mean_band(f2 > 50))))

    with open(RES / "a2969_main.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    wcsv(RES / "variants.csv", var)
    wcsv(RES / "rekey_by_start_rooms.csv", [dict(start_rooms=r["start_rooms"], n=r["n"], one_try_pct=r["one_try"][0], one_low=r["one_try"][1],
         one_high=r["one_try"][2], over20_pct=r["over20"][0], over20_low=r["over20"][1], over20_high=r["over20"][2]) for r in rows])
    q = safe.mean(); zs = np.arange(0, REKEY_T)
    curve = [dict(remakes=int(z), whole_pct=float((r0 > z).mean() * 100), whole_formula_pct=float((1 - q) ** (z + 1) * 100),
                  front_pct=float((rf > z).mean() * 100), rekey_pct=float((f > z).mean() * 100)) for z in zs]
    wcsv(RES / "still_going.csv", curve)
    wcsv(DATA / "remake_counts.csv", [dict(remakes=k, times=int((r0 == k).sum()), formula_times=float(len(r0) * q * (1 - q) ** k)) for k in range(int(r0.max()) + 1)])
    edges = np.arange(0, 21); h = np.histogram(p * 100, bins=edges * 5)[0]
    wcsv(DATA / "rekey_one_try_hist.csv", [dict(from_pct=int(a * 5), to_pct=int(a * 5 + 5), levels=int(c)) for a, c in zip(edges[:-1], h)])

    # ---- 図1：作り直した回数 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); K = 16; x = np.arange(K); tot = len(r0)
    y = np.array([(r0 == k).mean() for k in range(K - 1)] + [(r0 >= K - 1).mean()]) * 100
    fy = np.array([q * (1 - q) ** k for k in range(K - 1)] + [(1 - q) ** (K - 1)]) * 100
    ax.bar(x, y, color=C_SAFE, width=.88, label=f"数えた値（詰まない面{tot:,}枚分）")
    ax.plot(x[:-1], fy[:-1], "--", color=C_FORMULA, lw=1.3, label="式の値（毎回同じ割合で出るとき）")
    ax.plot([K - 1.4, K - .6], [fy[-1]] * 2, "--", color=C_FORMULA, lw=1.3)
    for a, b in zip(x[:4], y[:4]):
        ax.text(a, b - 3.6, f"{round_half_up(b, 1)}%", ha="center", fontsize=8, color="white")
    ax.set_xticks(x); ax.set_xticklabels([str(k) for k in range(K - 1)] + ["15〜"]); ax.set_ylim(0, 29)
    ax.set_xlabel("詰まない面が1枚出るまでに作り直した回数"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False)
    ax.set_title(f"平均は{round_half_up(r0.mean(), 2)}回、いちばん多いのは0回")
    save(fig, "a2969_remake_counts.png", "出典：作成者が置いた架空の場（乱数の種 2961）。部屋20・扉8・鍵8、輪のない面。面ごと作り直す", y=-0.03)
    # ---- 図2：まだ出ていない割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); z = zs[:101]
    whole = np.array([c["whole_pct"] for c in curve])[:101]; whole[whole < .02] = np.nan
    ax.plot(z, [c["rekey_pct"] for c in curve][:101], color=C_REKEY, lw=3, label="鍵だけ置き直す（つながりと扉は残す）")
    ax.plot(z, whole, color=C_SAFE, lw=2.2, label="面ごと作り直す")
    ax.plot(z, [c["whole_formula_pct"] for c in curve][:101], "--", color=C_FORMULA, lw=1.1, label="式の値（面ごと）")
    ax.set_yscale("log"); ax.set_ylim(.02, 100); ax.set_xlim(0, 100)
    ax.set_yticks([.1, 1, 10, 100]); ax.set_yticklabels(["0.1", "1", "10", "100"])
    v20 = (f > 20).mean() * 100, (r0 > 20).mean() * 100
    ax.annotate(f"20回直しても出ない\n{round_half_up(v20[0], 2)}%", (20, v20[0]), (27, 18), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.7))
    ax.annotate(f"{round_half_up(v20[1], 2)}%", (20, v20[1]), (26, .5), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.7))
    ax.set_xlabel("作り直した（置き直した）回数"); ax.set_ylabel("まだ詰まない面が出ていない割合（%）\n目盛りは1つ上がるごとに10倍")
    ax.legend(frameon=False, loc="upper right"); ax.set_title("鍵だけ置き直すと、長く続く面が残る")
    save(fig, "a2969_still_going.png", SRC + "。輪のない面。面ごとは24,368回分、鍵だけは4,000枚の面", y=-0.03)
    # ---- 図3：面ごとの、1回で詰まない面になる割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.bar(edges[:-1] * 5 + 2.5, h, width=4.5, color=C_REKEY, label="鍵だけ置き直した4,000枚の面")
    ax.axvline(q * 100, ls="--", color=C_FORMULA, lw=1.3, label=f"面ごと作り直すときは、毎回{round_half_up(q * 100, 2)}%")
    ax.set_xlim(0, 100); ax.set_xticks(range(0, 101, 10)); ax.legend(frameon=False)
    ax.set_xlabel("鍵を1回置いて詰まない面になる割合（200回置いて数えた、%）"); ax.set_ylabel("面の数")
    ax.set_title("つながりと扉しだいで、出やすさが大きく違う")
    save(fig, "a2969_one_try_by_layout.png", SRC + "。輪のない面。鍵だけの側は扉なしの面を除いた（破線は除かない値）", y=-0.03)
    print("一致", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
