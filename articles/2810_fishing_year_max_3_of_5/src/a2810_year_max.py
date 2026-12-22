"""2810 年に5回の大会のいちばん重い1匹で年の順位を付けると、3回しか出ない選手は同じ腕前でも何位下がるのか？（釣り大会の重さ）

企画168の共通の場（場の種2805）の1,000大会を5つずつ200年に分ける。1人だけ最初の3回に出て、ほかの99人は5回とも出ると置き、
その人の年の順位を、5回とも出たときの順位と比べる。100人それぞれについて出す（20,000通り）。場面の乱数は使わない。
場の作り直しは種 281001〜281005。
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


SRC = "出典：作成者が置いた架空のデータ（記事2810）"
YEAR = lambda x: x.reshape(-1, 5, x.shape[1])      # （年, 5回, 選手）


def drop(M, few=3):
    """1人だけ最初の few 回に出たときの順位−5回とも出たときの順位（年, 選手）。同じ値は順位の平均を分け合う"""
    full, part = M.max(1), M[:, :few].max(1)
    gt = (full[:, None, :] > part[:, :, None]).sum(2) - (full > part)      # 自分の5回分は除く
    eq = (full[:, None, :] == part[:, :, None]).sum(2) - (full == part)
    r5 = c.rank_avg(full)
    return r5, 1 + gt + eq / 2 - r5, full == part


def formula(few):
    return 99 * (5 / (5 + few) - 1 / 2)


def formula_skill(few):
    """腕前0.7〜1.3 の差を入れた式：腕前 a の人が few 回、b の人が5回なら、b の最大が重い割合は 5b÷(5b＋few×a)"""
    a = c.SKILL_LO + (c.SKILL_HI - c.SKILL_LO) * np.arange(c.N_ANG) / (c.N_ANG - 1)
    A, B = a[:, None], a[None, :]
    m = 5 * B / (5 * B + few * A) - B / (B + A); np.fill_diagonal(m, 0)
    return m.sum(1).mean()


def summary(name, M, few=3):
    r5, d, _ = drop(M, few); ch = d[d != 0]
    return {"variant": name, "rank_5": R(r5.mean()), "rank_few": R((r5 + d).mean()), "drop_mean": R(d.mean()), "se": SE(d.mean(1)),
            "median": R(np.median(d), 1), "q90": R(c.q_inv(d, .9), 1), "unchanged_pct": R((d == 0).mean() * 100),
            "drop_mean_changed": R(ch.mean()), "formula_equal_skill": R(formula(few))}


def half_gap(M, few_first):
    """100人の半分が3回、半分が5回出る年の、3回の組の平均の順位−5回の組の平均の順位（年ごと）"""
    few = np.arange(100) % 2 == (0 if few_first else 1)
    r = c.rank_avg(np.where(few, M[:, :3].max(1), M.max(1)))
    return r[:, few].mean(1) - r[:, ~few].mean(1)


def main():
    t0 = time.time(); out = start()
    f = c.make_field(); M = YEAR(c.scores(c.catch(f))["max"]); E = YEAR(c.scores(c.catch(f, skill=np.ones(100)))["max"])
    r5, d, same = drop(M); ch = d[d != 0]
    m = summary("3回（主な値）", M); del m["variant"]
    m.update({"n": int(d.size), "changed_pct": R((d != 0).mean() * 100), "changed_median": R(np.median(ch), 1), "changed_q10": R(c.q_inv(ch, .1), 1), "changed_q90": R(c.q_inv(ch, .9), 1),
              "min_drop": R(d.min(), 1), "max_drop": R(d.max(), 1), "drop_20_or_more_pct": R((d >= 20).mean() * 100),
              "best_in_first3_pct": R(same.mean() * 100), "best_in_last2_but_unchanged_pct": R(((d == 0) & ~same).mean() * 100),
              "others_5_heavier_equal_pct": R((np.array([(E.max(1) > E[:, :3].max(1)[:, [i]])[:, np.arange(100) != i].mean() for i in range(100)])).mean() * 100),
              "formula_heavier_pct": R(5 / 8 * 100), "formula_best_in_first3_pct": R(3 / 5 * 100)})
    out["main"] = m
    by = []
    for a, b in ((1, 10), (11, 30), (31, 50), (51, 70), (71, 100)):
        g = (r5 >= a) & (r5 < b + 1)
        by.append({"rank_when_5": f"{a}〜{b}位", "n": int(g.sum()), "drop_mean": R(d[g].mean()), "median": R(np.median(d[g]), 1), "unchanged_pct": R((d[g] == 0).mean() * 100)})
    out["by_rank"] = by
    out["formula_with_skill"] = {f"{k}回": R(formula_skill(k)) for k in (4, 3, 2, 1)}
    rob = [summary("3回（主な値）", M)]
    for k in (4, 2, 1): rob.append(summary(f"{k}回", M, k))
    rob.append(summary("3回・全員同じ腕前", E))
    for k in (4, 2, 1): rob.append(summary(f"{k}回・全員同じ腕前", E, k))
    for i in range(1, 6):
        rob.append(summary(f"場を作り直す（種{281000 + i}）", YEAR(c.scores(c.catch(c.make_field(seed=281000 + i)))["max"])))
    out["robust"] = rob
    g1, g2 = half_gap(E, True), half_gap(E, False)
    out["half_and_half_equal_skill"] = {"odd_numbers_few": R(g1.mean()), "odd_se": SE(g1), "even_numbers_few": R(g2.mean()), "even_se": SE(g2), "both_mean": R((g1.mean() + g2.mean()) / 2), "both_se": SE((g1 + g2) / 2), "formula": R(50 * (5 / 8 - 3 / 8))}
    dump(out, "a2810_main.json"); wcsv(c.RES / "robust.csv", rob); wcsv(c.RES / "by_rank.csv", by)
    hist = [{"drop_from": 0, "drop_to": 0, "n": int((d == 0).sum())}]
    for a in range(0, 100, 5): hist.append({"drop_from": a, "drop_to": a + 5, "n": int(((d > a) & (d <= a + 5)).sum())})
    assert sum(h["n"] for h in hist) == d.size
    wcsv(c.DATA / "drop_hist.csv", hist)
    wcsv(c.DATA / "drop_by_year.csv", [{"year": i + 1, "drop_mean": R(d[i].mean()), "unchanged_n": int((d[i] == 0).sum())} for i in range(len(d))])

    # 図1：下がった順位の分布
    fig, ax = plt.subplots(figsize=(8.5, 4.5)); n = np.array([h["n"] for h in hist]) / d.size * 100
    ax.bar([0], n[:1], width=0.7, color=c.GRAY); ax.bar(np.arange(1, 21), n[1:], width=0.85, color=c.ORANGE)
    ax.text(0.5, n[0] - 1.5, f"{m['unchanged_pct']:.3f}% は変わらない（中央値0位）", fontsize=10.5, va="top")
    ax.text(5, 14, f"平均では {m['drop_mean']:.4f}位下がる\n動いた人だけなら平均 {m['drop_mean_changed']:.4f}位", fontsize=10.5)
    ax.set_xticks([0] + list(range(2, 21, 2))); ax.set_xticklabels(["0"] + [f"〜{5 * i}" for i in range(2, 21, 2)])
    ax.set_xlabel("5回出たときより下がった順位（右の棒は5位ずつ）"); ax.set_ylabel("20,000通りに占める割合（%）")
    ax.set_title("平均12位の中身は、動かない6割と、大きく下がる残り"); c.save(fig, "a2810_drop_hist.png", SRC)

    # 図2：出る回数ごと
    fig, ax = plt.subplots(figsize=(7.8, 4.4)); rs = [rob[3], rob[2], rob[0], rob[1]]; x = np.arange(4)
    ax.bar(x, [r["drop_mean"] for r in rs], width=0.55, color=[c.LIGHT, c.LIGHT, c.ORANGE, c.LIGHT], label="数えた平均（共通の場）")
    ax.plot(x, [r["formula_equal_skill"] for r in rs], "D", color=c.INK, ms=7, mfc="white", label="式（全員同じ腕前）")
    ax.plot(x, [r["median"] for r in rs], "_", color=c.BLUE, ms=22, mew=3, clip_on=False, zorder=5, label="数えた中央値")
    for i, r in enumerate(rs): ax.text(i, max(r["drop_mean"], r["formula_equal_skill"]) + 1.2, f"平均 {r['drop_mean']:.4f}位", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(["1回", "2回", "3回", "4回"]); ax.set_xlabel("年に出た回数（ほかの99人は5回）"); ax.set_ylabel("5回出たときより下がった順位")
    ax.set_ylim(0, 40); ax.legend(frameon=False, fontsize=9.5, handlelength=2.6); ax.set_title("出る回数の比から出した式と、数えた平均はほぼ重なる")
    c.save(fig, "a2810_by_meets.png", SRC)

    # 図3：変わらなかった割合
    fig, ax = plt.subplots(figsize=(7.8, 4.2)); v = [r["unchanged_pct"] for r in rs]
    ax.bar(x, v, width=0.55, color=[c.LIGHT, c.LIGHT, c.ORANGE, c.LIGHT], label="順位が変わらなかった割合")
    ax.plot(x, [20, 40, 60, 80], "D", color=c.INK, ms=7, mfc="white", label="出た回数÷5（作りどおりの分）")
    for i, y in enumerate(v): ax.text(i, y + 3, f"{y:.3f}%", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(["1回", "2回", "3回", "4回"]); ax.set_ylim(0, 100); ax.set_xlabel("年に出た回数（ほかの99人は5回）"); ax.set_ylabel("割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("変わらない人の割合は、出た回数の割合でほぼ決まる")
    c.save(fig, "a2810_unchanged.png", SRC)
    print(json.dumps({a: b for a, b in out.items() if a != "field_check"}, ensure_ascii=False)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
