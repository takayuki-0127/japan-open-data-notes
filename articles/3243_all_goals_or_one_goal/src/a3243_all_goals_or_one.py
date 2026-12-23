"""3243 目的の所が4か所あるとき、1枚に4か所とも書く16枚と、1枚に1か所だけ書く16枚とで、縮む歩数は何倍違うのか？（案内板の置き場所）

共通の場（場の種3237）で、目的の所を (7,7)・(7,3)・(3,7)・(4,4) の4か所にし、同じ人数ずつ向かう。
1か所だけの板は、置いた順に4か所を1枚ずつ回して4枚ずつ。別の行き先の板は何も助けない（板なしと同じ）。
"""
import json
import numpy as np
from common import (make_net, know_with, turn, mean_steps, mean_passes, walk, mean_band, ratio_boot, q_inv, round_half_up, rounded,
                    field_check, FIELD_EXPECTED, FIELD_SEED, PLACES, GOALS4, BOARD, KNOW, START, RES, DATA, save, plt, BLUE, ORANGE, INK, LIGHT, GRAY)

SRC = "出典：作成者が置いた架空のデータ（記事3243。乱数の種 3237）"
NONE = np.empty((1, 0), int)


def st(net, corners, board=BOARD, base=KNOW, wrong=None):
    """入口 (0,0) から目的の所までの歩数の平均［置き方］。式で解く"""
    return mean_steps(net, turn(net, know_with(corners, board, base), wrong))[:, START]


def orders(seed, n):
    """でたらめな置き方の角の順（共通の場と同じ引き方の、先頭の n 通り）"""
    return np.random.default_rng([seed, 0]).random((n, 63)).argsort(1)


def spread(v):
    """置き方ごとの違い：10%点・真ん中・90%点"""
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入（round half up）で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(v, nd):.{nd}f}".replace("-", "−")


def spots(seed, n, goals=GOALS4):
    """4か所を除いた60か所の角を、でたらめに並べた順［置き方×60］"""
    fr = np.array([c for c in range(64) if c not in goals])
    return fr[np.random.default_rng([seed, 0]).random((n, 63))[:, :60].argsort(1)]


class Four:
    """目的の所が4か所の会場"""
    def __init__(self, goals=GOALS4):
        self.goals = goals; self.nets = [make_net(g) for g in goals]; self.none = np.array([st(n, NONE)[0] for n in self.nets])

    def all4(self, corners):
        """どの板にも4か所とも書いたときに縮む歩数［目的の所×置き方］"""
        return np.array([z - st(n, corners) for z, n in zip(self.none, self.nets)])

    def one_each(self, corners):
        """置いた順に4か所を1枚ずつ回して書いたときに縮む歩数［目的の所×置き方］"""
        return np.array([z - st(n, corners[:, i::4]) for i, (z, n) in enumerate(zip(self.none, self.nets))])


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = Four(); o = spots(FIELD_SEED, PLACES); A4, B4 = F.all4(o[:, :16]), F.one_each(o[:, :16]); A, B = A4.mean(0), B4.mean(0)
    out["main"] = {"places": PLACES, "steps_none": float(F.none.mean()), "all4_cut": mean_band(A), "one_each_cut": mean_band(B), "times": ratio_boot(A, B),
                   "all4_q10_q50_q90": spread(A), "one_each_q10_q50_q90": spread(B), "times_4_or_more_pct": float(100 * (A >= 4 * B).mean()),
                   "times_q10_q50_q90": spread(A / B), "one_each_never_negative": bool((B > 0).all()),
                   "four_boards_with_all4_cut": mean_band(F.all4(o[:, :4]).mean(0))}
    by = [{"goal": f"({g % 8},{g // 8})", "shortest": int(n["far"][0]), "none": float(F.none[i]), "all4_cut": float(A4[i].mean()),
           "one_each_cut": float(B4[i].mean()), "times": float(A4[i].mean() / B4[i].mean())} for i, (g, n) in enumerate(zip(GOALS4, F.nets))]
    out["by_goal"] = by; wcsv(DATA / "by_goal.csv", by)
    out["remake"] = []
    for k in range(1, 6):
        s = FIELD_SEED * 100 + k; c = spots(s, 4000)[:, :16]; a, b = F.all4(c).mean(), F.one_each(c).mean()
        out["remake"].append({"seed": s, "all4_cut": float(a), "one_each_cut": float(b), "times": float(a / b)})
    # ---- 角を選んで置く（通る回数は式で出す） ----
    v = [mean_passes(n, turn(n, know_with(NONE)))[0] for n in F.nets]
    busy = lambda w: [int(c) for c in np.argsort(-np.round(w, 9), kind="stable") if c not in GOALS4]
    t = busy(np.mean(v, 0))[:16]; own = [busy(w)[:4] for w in v]; a = float(F.all4(np.array([t])).mean())
    b = float(np.mean([F.none[i] - st(n, np.array([own[i]]))[0] for i, n in enumerate(F.nets)])); c = float(F.one_each(np.array([t])).mean())
    out["chosen"] = {"corners_all4": t, "corners_own": own, "all4_cut": a, "own_corners_cut": b, "times_own": a / b, "same_corners_rotated_cut": c, "times_rotated": a / c}
    # ---- 枚数・目的の所の置き方を変える ----
    rows = []
    for m in (4, 8, 16, 32):
        q = spots(FIELD_SEED, 3000)[:, :m]; r = ratio_boot(F.all4(q).mean(0), F.one_each(q).mean(0))
        rows.append({"case": f"{m}枚", "all4_cut": float(F.all4(q).mean()), "one_each_cut": float(F.one_each(q).mean()), "times": r[0], "times_low": r[1], "times_high": r[2]})
    for nm, G in (("目的の所が (7,7)・(7,0)・(0,7)・(4,4)", (63, 7, 56, 36)), ("目的の所が (7,7)・(6,7)・(7,6)・(6,6)", (63, 62, 55, 54))):
        H = Four(G); q = spots(FIELD_SEED, 3000, G)[:, :16]; x, y = H.all4(q).mean(0), H.one_each(q).mean(0); r = ratio_boot(x, y)
        rows.append({"case": nm, "all4_cut": float(x.mean()), "one_each_cut": float(y.mean()), "times": r[0], "times_low": r[1], "times_high": r[2]})
    out["cases"] = rows; wcsv(RES / "cases.csv", [{**r, "case": '"' + r["case"] + '"'} for r in rows])
    # ---- 人を歩かせた値との照らし合わせ：目的の所ごとに5,000人、1人ずつ違う置き方 ----
    n = 5000; chk = {}
    for nm, k, solved in (("all4", 1, A4), ("one_each", 4, B4)):
        x = [walk(N, turn(N, know_with(o[:n, :16] if k == 1 else o[:n, i:16:4])), n, np.random.default_rng([3243, k, i]))[0] for i, N in enumerate(F.nets)]
        chk[nm] = {"people": 4 * n, "walk_mean": mean_band(np.concatenate(x)), "solved_mean": float(F.none.mean() - solved[:, :n].mean())}
    out["walk_check"] = chk
    with open(RES / "a3243_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---- 図1：縮む歩数 ----
    M, C = out["main"], out["chosen"]; fig, ax = plt.subplots(figsize=(9.8, 4.8))
    bars = [(0, M["all4_cut"], BLUE, None), (.8, M["one_each_cut"], BLUE, "///"), (2.2, [C["all4_cut"]] * 3, ORANGE, None), (3, [C["own_corners_cut"]] * 3, ORANGE, "///"),
            (3.8, [C["same_corners_rotated_cut"]] * 3, ORANGE, "...")]
    for x, v_, col, h in bars:
        ax.bar(x, v_[0], width=.68, color=col if h is None else "white", edgecolor=col, hatch=h)
        if v_[1] != v_[0]:
            ax.errorbar(x, v_[0], yerr=[[v_[0] - v_[1]], [v_[2] - v_[0]]], color=INK, lw=1, capsize=4)
        ax.text(x, v_[0] + .07, lab(v_[0]) + "歩", ha="center", fontsize=10.5)
    ax.text(.4, 2.75, f"{lab(M['times'][0])}倍", ha="center", fontsize=13); ax.text(3.0, 4.1, f"左の棒は、斜線の{lab(C['times_own'])}倍・点の{lab(C['times_rotated'])}倍", ha="center", fontsize=11)
    ax.set_xticks([b_[0] for b_ in bars]); ax.set_xticklabels(["4か所とも\n書く", "1か所だけ\n書く", "4か所とも\n書く", "行き先ごとに\n人の多い角4つ", "4か所とも書く板と\n同じ角に1か所ずつ"], fontsize=9.5)
    h = [plt.Rectangle((0, 0), 1, 1, fc=c_, ec=c_) for c_ in (BLUE, ORANGE)]; ax.legend(h, ["でたらめな角に置く", "人の多く通る角に置く"], frameon=False, fontsize=9.5, loc="upper left")
    ax.set_ylim(0, 5.0); ax.set_ylabel("縮む歩数（目的の所4か所の平均）"); ax.set_title("4か所とも書く板の差は、置く角を選ぶかどうかで大きく変わる")
    save(fig, "a3243_cut_steps.png", SRC + "。どれも16枚。青は10,000通りの平均、細い線は平均の幅")

    # ---- 図2：置き方ごとの倍 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); q = A / B; w = np.arange(1.5, 9.01, .25); ax.hist(np.clip(q, 1.5, 8.99), bins=w, color=BLUE, edgecolor="white", lw=.5, label="でたらめな置き方")
    ax.axvline(4, color=INK, lw=1.2, ls=":"); top = ax.get_ylim()[1]; ax.text(4.1, top * .97, f"4倍（枚数だけで出す見込み）\n4倍以上は{lab(M['times_4_or_more_pct'])}%", va="top", fontsize=10)
    ax.set_xlabel("置き方ごとの倍（4か所とも書く÷1か所だけ書く。右端は8.75倍以上）"); ax.set_ylabel("置き方の数（10,000通りのうち）"); ax.legend(frameon=False, loc="center right")
    ax.set_title("平均どうしの比は4倍に届かないが、置き方ごとには広く散らばる")
    save(fig, "a3243_times_by_place.png", SRC)

    # ---- 図3：枚数ごとの倍 ----
    fig, ax = plt.subplots(figsize=(7.8, 4.4)); r = rows[:4]; x = np.arange(4); y = np.array([k["times"] for k in r])
    ax.bar(x, y, color="white", edgecolor=INK, width=.55, label="でたらめな角（3,000通り）")
    ax.errorbar(x, y, yerr=[y - [k["times_low"] for k in r], np.array([k["times_high"] for k in r]) - y], color=INK, lw=1, capsize=4, ls="")
    for i, k in enumerate(r):
        ax.text(i, 3.1, lab(k["times"]), ha="center", fontsize=10.5)
    ax.plot([-.45, 3.45], [4, 4], color=INK, lw=4); ax.plot([-.44, 3.44], [4, 4], color=LIGHT, lw=2.4, label="枚数だけで出す見込み（4倍）")
    ax.set_xticks(x); ax.set_xticklabels([k["case"] for k in r]); ax.set_xlabel("板の枚数"); ax.set_ylabel("縮む歩数の倍"); ax.set_ylim(0, 5.4); ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2)
    ax.set_title("どの枚数でも、平均どうしの比は4倍に届かない")
    save(fig, "a3243_times_by_count.png", SRC + "。細い線は平均どうしの比の幅")


if __name__ == "__main__":
    main()
