"""2815 上位1%の重さの大物を1匹釣る選手は大会ごとに何人いて、その1匹で合計の順位は平均何位上がるのか？（釣り大会の重さ）

共通の場（場の種2805）の1,000大会。大物＝1,616g 以上（重さの山の上から1%の点を切り上げた整数）。
その選手のいちばん重い1匹をなかったことにしたときの合計の順位と、本当の順位との差を数える。ほかの選手は変えない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT

SRC = "出典：作成者が置いた架空のデータ（記事2815）。架空の場の乱数の種 2805"
Z5, Z05 = 1.6448536269514722, 2.5758293035489004      # 左右対称の山の上から5%・0.5%の点


def rank_if(T, T2):
    """ほかの選手の合計は T のまま、その人だけ T2 に変えたときの順位（同じ値は平均を分け合う）"""
    gt = (T[:, None, :] > T2[:, :, None]).sum(2) - (T > T2)
    eq = (T[:, None, :] == T2[:, :, None]).sum(2) - (T == T2)
    return 1 + gt + eq / 2


def run(f, z=c.BIG_Z, sig=c.W_SIG, keep=False):
    w = c.catch(f, sig=sig); th = int(np.ceil(c.W_MED * np.exp(sig * z)))
    T, M, N = w.sum(2), w.max(2), (w > 0).sum(2)
    big = M >= th; n = big.sum(1)
    r = c.rank_avg(T); r0 = rank_if(T, T - M); r4 = rank_if(T, T - M + 400)
    up, up4 = r0 - r, r4 - r
    other = ~big & (N > 0)
    per = np.array([up[i][big[i]].mean() for i in range(len(up)) if big[i].any()])
    o = {"threshold_g": th, "fish_share_pct": float((w[w > 0] >= th).mean() * 100), "anglers": float(n.mean()), "anglers_se": float(n.std(ddof=1) / len(n) ** .5),
         "anglers_q10": int(c.q_inv(n, .1)), "anglers_q90": int(c.q_inv(n, .9)), "anglers_max": int(n.max()), "tournaments_none": int((n == 0).sum()),
         "two_or_more": float(((w >= th).sum(2) >= 2).sum(1).mean()), "cases": int(big.sum()),
         "up_removed": float(up[big].mean()), "up_se_by_tournament": float(per.std(ddof=1) / len(per) ** .5),
         "up_median": float(c.q_inv(up[big], .5)), "up_q10": float(c.q_inv(up[big], .1)), "up_q90": float(c.q_inv(up[big], .9)),
         "up_replaced_400g": float(up4[big].mean()), "rank_with": float(r[big].mean()), "rank_without": float(r0[big].mean()), "rank_400g": float(r4[big].mean()),
         "mean_big_g": float(M[big].mean()), "big_in_top10": float((c.top_k(T) & big).sum(1).mean()),
         "top10_among_big_pct": float(100 * (c.top_k(T) & big).sum() / big.sum()),
         "big_winner_pct": float(100 * np.mean(big[np.arange(len(T)), T.argmax(1)])),
         "other_up_max_removed": float(up[other].mean()), "other_rank_with": float(r[other].mean())}
    return (o, n, up[big], r[big], r0[big], M[big], np.nonzero(big)) if keep else o


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as g:
        g.write(",".join(ks) + "\n")
        for x in rows:
            g.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def main():
    t0 = time.time()
    got = c.field_check()
    out = {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}
    f = c.make_field()
    m, n, up, rw, ro, Mb, (ti, ai) = run(f, keep=True)
    out["main"] = m
    out["formula_anglers"] = float((1 - np.exp(-6 * f["skill"] * .01)).sum())
    out["formula_border_g"] = float(c.W_MED * np.exp(c.W_SIG * c.BIG_Z))
    rows = [("大物＝上位1%（主な置き方）", m), ("大物＝上位5%", run(f, Z5)), ("大物＝上位0.5%", run(f, Z05)), ("重さの山の幅0.3", run(f, sig=.3)), ("重さの山の幅0.9", run(f, sig=.9))]
    for k in range(1, 6):
        rows.append((f"場を作り直す（乱数の種 {281500 + k}）", run(c.make_field(seed=281500 + k))))
    out["robust"] = [{"variant": a, **b} for a, b in rows]
    json.dump(out, open(RES / "a2815_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", out["robust"])
    wcsv(DATA / "big_fish_cases.csv", [{"tournament": int(a) + 1, "angler": f"A{int(b) + 1:03d}", "heaviest_g": int(g), "rank_with": float(x), "rank_without": float(y), "up": float(u)}
                                       for a, b, g, x, y, u in zip(ti, ai, Mb, rw, ro, up)])

    R = c.round_half_up
    # 図1：大会ごとの人数
    fig, ax = plt.subplots(figsize=(8, 4.2))
    v = np.bincount(n); ax.bar(range(len(v)), v, color=BLUE, width=0.75)
    for i, t in enumerate(v):
        if t: ax.text(i, t + 2, str(int(t)), ha="center", fontsize=9)
    ax.set_xticks(range(len(v))); ax.set_ylim(0, v.max() * 1.15); ax.set_xlabel(f"大物（{m['threshold_g']:,}g 以上）を釣った選手の数（100人のうち）"); ax.set_ylabel("大会の数（1,000大会のうち）")
    ax.set_title(f"大物を釣る選手は1大会に平均{R(m['anglers'], 3)}人")
    save(fig, "a2815_anglers_hist.png", SRC)

    # 図2：なかったことにするか、ふつうの魚に置きかえるか
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    lab = ["大物の1匹を\nなかったことにする", "大物の1匹を\n400gに置きかえる", "大物なしの選手の\nいちばん重い1匹を\nなかったことにする"]
    y = [m["up_removed"], m["up_replaced_400g"], m["other_up_max_removed"]]
    ax.bar(range(3), y, color=[ORANGE, BLUE, GRAY], width=0.55)
    for i, t in enumerate(y): ax.text(i, t + 0.6, f"{R(t, 4)}位", ha="center", fontsize=10.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=10); ax.set_ylim(0, max(y) * 1.15); ax.set_ylabel("その1匹で上がった順位（平均）")
    ax.set_title("上がる順位は、何と比べるかで変わる")
    save(fig, "a2815_definitions.png", SRC, y=-0.07)

    # 図3：1件ごとの上がった順位
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(up, bins=np.arange(0, 100, 5), color=LIGHT, edgecolor="white"); top = ax.get_ylim()[1] * 1.12; ax.set_ylim(0, top); ax.set_xlim(0, 95)
    ax.axvline(m["up_removed"], color=ORANGE, lw=2); ax.text(m["up_removed"] - 1, top * .97, f"平均 {R(m['up_removed'], 4)}位", color=ORANGE, fontsize=10, va="top", ha="right")
    ax.axvline(m["up_median"], color=INK, lw=1.5, ls="--"); ax.text(m["up_median"] + 1, top * .97, f"中央値 {R(m['up_median'], 1):g}位", fontsize=10, va="top")
    ax.set_xlabel("その1匹で上がった順位（なかったことにしたときとの差）"); ax.set_ylabel(f"件数（全{m['cases']:,}件）")
    ax.set_title("同じ大物1匹でも、上がる順位は人と大会で大きく違う")
    save(fig, "a2815_up_hist.png", SRC)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
