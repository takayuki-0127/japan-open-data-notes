"""2812 重い順5匹の合計で並べると、5匹に届かない選手は何%いて、その選手は合計の重さで並べたときより何位上がるのか？（釣り大会の重さ）

企画168の共通の場（場の種2805）で、合計での順位−重い順5匹の合計での順位（正なら上がる）を、釣れた匹数ごとに数える。
場面の乱数は使わない。場の作り直しは種 281201〜281205。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = lambda x, n=4: c.round_half_up(x, n)
SE = lambda x: R(np.std(x, ddof=1) / np.sqrt(len(x)))     # 平均の標準誤差
KEYS = ("total", "max", "count", "top5")
JP = {"total": "合計", "max": "1匹の最大", "count": "匹数", "top5": "重い順5匹の合計"}


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join("" if x.get(k) is None else str(x[k]) for k in ks) + "\n")


def start():
    got = c.field_check()
    assert got == c.FIELD_EXPECTED
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}


def dump(out, name):
    with open(c.RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


SRC = "出典：作成者が置いた架空のデータ（記事2812）"


def ranks(f, k=5, **kw):
    """合計での順位、重い順 k 匹の合計での順位、匹数、上位10人（2通り）"""
    w = c.catch(f, **kw); s = c.scores(w); top = -np.partition(-w, k - 1, axis=2)[:, :, :k].sum(2)
    return c.rank_avg(s["total"]), c.rank_avg(top), s["count"], c.top_k(s["total"]), c.top_k(top)


def few_formula(skill, k=5, hours=5.0):
    """k 匹に届かない割合（%、式）：でたらめに起きる回数が k−1 以下の割合を、100人で平均する"""
    from math import exp, factorial
    mu = c.RATE * hours * np.asarray(skill)
    return R(np.mean([sum(exp(-x) * x ** n / factorial(n) for n in range(k)) for x in mu]) * 100)


def summary(name, f, k=5, **kw):
    a, b, n, ta, tb = ranks(f, k, **kw); d = a - b; few = n < k
    yr = np.array([d[i][few[i]].mean() for i in range(len(d)) if few[i].any()])
    return {"variant": name, "few_pct": R(few.mean() * 100), "few_pct_formula": few_formula(f["skill"], k, kw.get("hours", 5.0)), "rank_total": R(a[few].mean()), "rank_top": R(b[few].mean()),
            "up_mean": R(d[few].mean()), "up_se_by_meet": SE(yr), "went_up_pct": R((d[few] > 0).mean() * 100), "went_down_n": int((d[few] < 0).sum()),
            "just_k_up": R(d[n == k].mean()), "more_than_k_down": R(-d[n > k].mean()), "few_in_top10_total": R((ta & few).sum(1).mean()), "few_in_top10_top": R((tb & few).sum(1).mean())}


def main():
    t0 = time.time(); out = start()
    f = c.make_field(); a, b, n, _, _ = ranks(f); d = a - b; few = n < 5; u = d[few]
    m = summary("", f); del m["variant"]
    m.update({"few_n": int(few.sum()), "up_median": R(np.median(u), 1), "up_q90": R(c.q_inv(u, .9), 1), "up_max": R(u.max(), 1), "up_mean_of_went_up": R(u[u > 0].mean()),
              "ten_or_more_down": R(-d[n >= 10].mean()), "few_people_per_meet": R(few.sum(1).mean()), "sum_of_changes": R(d.sum(1).mean())})
    out["main"] = m
    by = []
    for lab, g in [(f"{i}匹", n == i) for i in range(10)] + [("10匹以上", n >= 10)]:
        by.append({"count": lab, "share_pct": R(g.mean() * 100), "rank_total": R(a[g].mean()), "rank_top5": R(b[g].mean()), "up_mean": R(d[g].mean()), "went_up_pct": R((d[g] > 0).mean() * 100), "went_down_pct": R((d[g] < 0).mean() * 100)})
    out["by_count"] = by
    rob = [summary("重い順5匹（主な値）", f), summary("重い順3匹", f, 3), summary("重い順7匹", f, 7), summary("大会3時間", f, hours=3.0), summary("重さの山の幅0.9", f, sig=0.9)]
    for i in range(1, 6): rob.append(summary(f"場を作り直す（種{281200 + i}）", c.make_field(seed=281200 + i)))
    assert all(r["went_down_n"] == 0 for r in rob)
    out["robust"] = rob
    dump(out, "a2812_main.json"); wcsv(c.RES / "by_count.csv", by); wcsv(c.RES / "robust.csv", rob)
    bins = [(0, 0), (0, 1), (1, 2), (2, 3), (3, 5), (5, 10), (10, 100)]
    hist = [{"up_over": x, "up_to": y, "n": int(((u > x) & (u <= y)).sum() if y else (u == 0).sum())} for x, y in bins]
    assert sum(h["n"] for h in hist) == u.size
    wcsv(c.DATA / "few_up_hist.csv", hist)

    # 図1：匹数ごとの順位の動き
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); x = np.arange(11); v = [r["up_mean"] for r in by]
    ax.bar(x, v, width=0.65, color=[c.ORANGE if i < 5 else (c.GREEN if y > 0 else c.LIGHT) for i, y in enumerate(v)]); ax.axhline(0, color=c.INK, lw=0.8)
    for i, y in enumerate(v): ax.text(i, y + (0.3 if y >= 0 else -0.3), f"{y:+.2f}" if y else "0", ha="center", va="bottom" if y >= 0 else "top", fontsize=9.5)
    ax.axvline(4.5, color=c.GRAY, ls="--", lw=1); ax.text(4.4, 9.2, "5匹に届かない", ha="right", fontsize=9.5, color="#6b6a65"); ax.text(4.6, 9.2, "5匹以上", ha="left", fontsize=9.5, color="#6b6a65")
    ax.set_xticks(x); ax.set_xticklabels([r["count"] for r in by], fontsize=9); ax.set_ylim(-12, 10.5); ax.set_xlabel("その大会で釣れた匹数"); ax.set_ylabel("上がった順位（下向きは下がった）")
    ax.set_title("5匹に届かない選手は下がらず、平均で下がるのは7匹以上の選手"); c.save(fig, "a2812_by_count.png", SRC)

    # 図2：5匹に届かない選手の上がり方の分布
    fig, ax = plt.subplots(figsize=(8, 4.4)); v = [h["n"] / u.size * 100 for h in hist]
    ax.bar(range(7), v, width=0.65, color=[c.GRAY] + [c.ORANGE] * 6)
    for i, y in enumerate(v): ax.text(i, y + 1, f"{R(y, 2):.2f}%", ha="center", fontsize=9.5)
    ax.set_xticks(range(7)); ax.set_xticklabels(["変わらない", "1位まで", "1位超\n2位まで", "2位超\n3位まで", "3位超\n5位まで", "5位超\n10位まで", "10位超"], fontsize=9); ax.set_ylim(0, 72)
    ax.set_xlabel("合計で並べたときより上がった順位"); ax.set_ylabel("5匹に届かない選手に占める割合（%）"); ax.set_title(f"平均{m['up_mean']:.4f}位の中身は、6割あまりが動かない")
    c.save(fig, "a2812_few_hist.png", SRC)

    # 図3：足す匹数を変える
    fig, (p, q) = plt.subplots(1, 2, figsize=(9, 4.1)); rs = [rob[1], rob[0], rob[2]]; x = np.arange(3); col = [c.LIGHT, c.ORANGE, c.LIGHT]
    for ax, key, tl, top, fm in ((p, "few_pct", "届かない選手の割合（%）", 75, "{:.3f}%"), (q, "up_mean", "その選手が上がる順位（平均）", 3.4, "{:.4f}位")):
        ax.bar(x, [r[key] for r in rs], width=0.55, color=col); ax.set_ylim(0, top); ax.set_title(tl, fontsize=11.5); ax.set_xticks(x); ax.set_xticklabels(["3匹", "5匹", "7匹"]); ax.set_xlabel("足す匹数（重い順）")
        for i, r in enumerate(rs): ax.text(i, r[key] + top * 0.015, fm.format(r[key]), ha="center", fontsize=9.5)
    fig.suptitle("足す匹数を増やすと、届かない選手は増え、上がり幅は縮む", fontsize=13, y=1.02); fig.tight_layout(); c.save(fig, "a2812_top_n.png", SRC)
    print(json.dumps({a: b for a, b in out.items() if a != "field_check"}, ensure_ascii=False)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
