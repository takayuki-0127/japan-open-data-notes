"""2790 2日目のあとに上位30人だけを残す決まりにすると、腕前の順で上位30人のうち落ちる人は平均何人なのか？（打数の数え方）

企画166の共通の場（場の種2781、上限なし）。2日の合計で30位と同じ合計の人までは残す。
確かめの場の作り直しは seed 279001〜279005。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = lambda x, n=4: c.round_half_up(x, n)
TEAL = "#3aa07a"          # common.py の GREEN は転がす打の境（20）に使われているので、緑の色はここで置く
SRC = "出典：作成者が置いた架空のデータ（記事2790）"


def topk_by_total(tot, k):
    """合計の少ない順（同じなら記号の若い順）に k 人の選手番号"""
    key = tot.astype(np.int64) * 1000 + np.arange(tot.shape[1])[None, :]
    return np.argsort(key, axis=1)[:, :k]


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def start():
    got = c.field_check()
    assert got == c.FIELD_EXPECTED
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}


def dump(out):
    with open(c.RES / "a2790_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


CUT = 30


def keep_rule(t, exact=False):
    """残る人（大会, 選手）。exact=False：30位と同じ合計の人も残す。True：同じ合計は記号の若い順でちょうど30人"""
    if exact:
        k = np.zeros(t.shape, dtype=bool)
        np.put_along_axis(k, topk_by_total(t, CUT), True, axis=1)
        return k
    return c.rank_min(t) <= CUT


def measure(S, order, days=(0, 1), exact=False):
    k = keep_rule(c.totals(S, days), exact)
    n = (~k[:, order[:CUT]]).sum(axis=1)
    top4 = topk_by_total(c.totals(S), CUT)
    d = {"kept_mean": R(k.sum(axis=1).mean()), "top30_cut_mean": R(n.mean()), "top30_cut_q10": int(c.q_inv(n, 0.1)), "top30_cut_q90": int(c.q_inv(n, 0.9)),
         "top30_cut_min": int(n.min()), "top30_cut_max": int(n.max()), "share_any_cut_pct": R((n > 0).mean() * 100),
         "top10_cut_mean": R((~k[:, order[:10]]).sum(axis=1).mean()), "lower30_kept_mean": R(k[:, order[CUT:]].sum(axis=1).mean()),
         "final30_cut_mean": R((~np.take_along_axis(k, top4, axis=1)).sum(axis=1).mean())}
    return d, n, k


def main():
    t0 = time.time()
    out = start()
    holes, pl, S = c.simulate_field()
    order = np.argsort(-pl["a"], kind="stable")
    m, n, k = measure(S, order)
    t2 = c.totals(S, (0, 1)); ks = k.sum(axis=1)
    m["kept_max"] = int(ks.max()); m["share_exact30_pct"] = R((ks == CUT).mean() * 100)
    m["random_cut_formula"] = R(CUT * (1 - ks.mean() / c.N_PLAYER))
    line = np.sort(t2, axis=1)[:, CUT - 1][:, None]
    over = (t2 - line)[:, order[:CUT]]; cut = ~k[:, order[:CUT]]
    m["cut_top30_strokes_over_line_mean"] = R(over[cut].mean())
    m["cut_top30_within_2_strokes_pct"] = R((over[cut] <= 2).mean() * 100)
    out["main"] = m
    rate = (~k[:, order]).mean(axis=0) * 100
    out["cut_rate_by_skill_band"] = [{"skill_rank": f"{i+1}〜{i+10}位", "cut_pct": R(rate[i:i+10].mean())} for i in range(0, 60, 10)]
    by_day = []
    for q in range(1, 5):
        x, _, _ = measure(S, order, tuple(range(q)))
        by_day.append({"days": q, "kept_mean": x["kept_mean"], "top30_cut_mean": x["top30_cut_mean"], "top10_cut_mean": x["top10_cut_mean"]})
    out["by_day"] = by_day
    rob = [dict(variant="主な決まり（同じ合計の人も残す・上限なし）", **measure(S, order)[0]),
           dict(variant="同じ合計は記号の若い順でちょうど30人", **measure(S, order, exact=True)[0]),
           dict(variant="上限（基準＋3）あり", **measure(c.cap(S, holes), order)[0])]
    del S
    for j in range(1, 6):
        sd = 2790 * 100 + j
        _, p2, S2 = c.simulate_field(seed=sd)
        rob.append(dict(variant=f"場を作り直す（seed {sd}）", **measure(S2, np.argsort(-p2["a"], kind="stable"))[0]))
        del S2
        print(sd, round(time.time() - t0, 1), flush=True)
    out["robust"] = rob
    dump(out)
    wcsv(c.RES / "robust.csv", rob); wcsv(c.RES / "by_day.csv", by_day)
    wcsv(c.DATA / "cut_rate_by_skill.csv", [{"skill_rank": i + 1, "player": f"P{order[i]+1:02d}", "skill_a": R(pl["a"][order[i]]), "cut_pct": R(rate[i])} for i in range(60)])
    wcsv(c.DATA / "tournaments.csv", [{"tournament": i + 1, "line_total2": int(line[i, 0]), "kept": int(ks[i]), "top30_cut": int(n[i])} for i in range(len(n))])

    fig, ax = plt.subplots(figsize=(8, 4.2))
    v = np.bincount(n, minlength=18)
    ax.bar(np.arange(len(v)), v, color=c.BLUE, width=0.8)
    ax.axvline(n.mean(), color=c.ORANGE, lw=1.8, label=f"平均 {m['top30_cut_mean']:.3f}人")
    ax.axvline(m["random_cut_formula"], color=c.GRAY, lw=1.5, ls="--", label=f"腕前と関係なく残すなら\n{m['random_cut_formula']:.3f}人（式）")
    ax.set_ylim(0, v.max() * 1.15); ax.set_xlim(-0.6, 17.6); ax.set_xticks(range(0, 18)); ax.set_xlabel("腕前の上位30人のうち、2日目のあとに落ちた人（人）"); ax.set_ylabel("大会の数（1,000大会のうち）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("腕前の上位30人からも、平均8人あまりが落ちる")
    c.save(fig, "a2790_cut_count.png", SRC)

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.bar(np.arange(1, 61), rate, color=[c.ORANGE] * 30 + [c.LIGHT] * 30, width=0.8)
    ax.axvline(30.5, color=c.INK, lw=1, ls=":")
    ax.text(29.8, 96, "腕前の上位30人", ha="right", fontsize=10, color=c.ORANGE); ax.text(31.2, 96, "下の30人", fontsize=10, color=c.BLUE)
    ax.set_xlim(0, 61); ax.set_ylim(0, 103); ax.set_xticks([1, 10, 20, 30, 40, 50, 60])
    ax.set_xlabel("腕前の順（1位がいちばん上手）"); ax.set_ylabel("2日目のあとに落ちた大会の割合（%）")
    ax.set_title("30位を境にきれいに分かれず、落ちる割合は少しずつ上がる")
    c.save(fig, "a2790_cut_rate_by_skill.png", SRC)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    xs = [b["days"] for b in by_day]
    ax.plot(xs, [b["top30_cut_mean"] for b in by_day], "o-", color=c.ORANGE, label="腕前の上位30人のうち")
    ax.plot(xs, [b["top10_cut_mean"] for b in by_day], "s-", color=c.BLUE, label="腕前の上位10人のうち")
    for b in by_day:
        ax.text(b["days"], b["top30_cut_mean"] + 0.45, f"{b['top30_cut_mean']:.3f}", ha="center", fontsize=9.5)
        ax.text(b["days"], b["top10_cut_mean"] + 0.45, f"{b['top10_cut_mean']:.3f}", ha="center", fontsize=9.5)
    ax.set_ylim(0, 13); ax.set_xlim(0.7, 4.3); ax.set_xticks(xs); ax.set_xticklabels([f"{x}日の合計" for x in xs])
    ax.set_ylabel("30位の線の下になる人（人、平均）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("足す日数を増やすと減るが、4日足しても0にはならない")
    c.save(fig, "a2790_by_day.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
