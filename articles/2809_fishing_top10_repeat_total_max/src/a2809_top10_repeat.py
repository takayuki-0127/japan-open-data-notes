"""2809 1回目の大会の上位10人のうち、2回目も上位10人に入るのは、合計で並べると何人、最大で並べると何人なのか？（釣り大会の重さ）

企画168の共通の場（場の種2805）の1,000大会を、1と2、3と4…の500組に分け、1回目と2回目の両方で上位10人に入った人を数える。
場面の乱数は使わない。場の作り直しは種 280901〜280905。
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


SRC = "出典：作成者が置いた架空のデータ（記事2809）"


def overlap(x):
    t = c.top_k(x)
    return t, (t[0::2] & t[1::2]).sum(1)


def all_pairs(t):
    """1,000大会のどの2つの組み合わせでも、の平均。選手ごとの上位10人に入った割合 p から出す"""
    p = t.mean(0)
    return float((p ** 2).sum() - (p * (1 - p)).sum() / (len(t) - 1))


def summary(name, s):
    r = {"variant": name}
    for q in KEYS:
        t, v = overlap(s[q])
        r[q] = R(v.mean()); r[q + "_se"] = SE(v); r[q + "_all_pairs"] = R(all_pairs(t))
    a, b = overlap(s["total"])[1], overlap(s["max"])[1]
    r["total_minus_max"] = R((a - b).mean()); r["total_minus_max_se"] = SE(a - b)
    return r


def random_dist():
    """100人から10人をでたらめに2回選んだとき、重なる人数が k 人になる割合（式）"""
    from math import comb
    return np.array([comb(10, k) * comb(90, 10 - k) / comb(100, 10) for k in range(11)])


def main():
    t0 = time.time(); out = start()
    f = c.make_field(); s = c.scores(c.catch(f)); sk = f["skill"]; order = np.argsort(-sk)
    pr = random_dist(); k = np.arange(11); m0 = (pr * k).sum(); sd0 = np.sqrt((pr * (k - m0) ** 2).sum())
    out["random"] = {"mean": R(m0), "sd_one_pair": R(sd0), "se_500_pairs": R(sd0 / np.sqrt(500)),
                     "sd_all_pairs": R(sd0 / np.sqrt(1000 * 999 / 2)), "zero_pct": R(pr[0] * 100)}
    main_rows, dist, ent, pairs = [], [], [], {}
    for q in KEYS:
        t, v = overlap(s[q]); pairs[q] = v
        lo, hi = v.mean() - 1.96 * v.std(ddof=1) / np.sqrt(500), v.mean() + 1.96 * v.std(ddof=1) / np.sqrt(500)
        main_rows.append({"measure": JP[q], "both_top10": R(v.mean()), "se": SE(v), "lo95": R(lo), "hi95": R(hi),
                          "gap_from_random_in_se": R((v.mean() - 1) / (sd0 / np.sqrt(500)), 2), "median": int(c.q_inv(v, .5)),
                          "zero_pct": R((v == 0).mean() * 100), "max_people": int(v.max()), "all_pairs": R(all_pairs(t)),
                          "true_top10_in_one": R(t[:, order[:10]].sum(1).mean())})
        for g in range(10):
            ent.append({"measure": JP[q], "skill_group": g + 1, "enter_top10_pct": R(t[:, order[g * 10:g * 10 + 10]].mean() * 100)})
    out["main"] = main_rows
    d = pairs["total"] - pairs["max"]
    out["total_minus_max"] = {"mean": R(d.mean()), "se": SE(d)}
    for j in range(11):
        dist.append({"people": j, **{q: int((pairs[q] == j).sum()) for q in KEYS}, "random_expected": R(pr[j] * 500, 2)})
    out["distribution"] = dist; out["enter_by_skill"] = ent
    rob = [summary("共通の場（主な値）", s)]
    rob.append(summary("大会10時間", c.scores(c.catch(f, hours=10))))
    rob.append(summary("全員同じ腕前", c.scores(c.catch(f, skill=np.ones(100)))))
    for i in range(1, 6):
        rob.append(summary(f"場を作り直す（種{280900 + i}）", c.scores(c.catch(c.make_field(seed=280900 + i)))))
    out["robust"] = rob
    dump(out, "a2809_main.json"); wcsv(c.RES / "main.csv", main_rows); wcsv(c.RES / "robust.csv", rob)
    wcsv(c.DATA / "pairs_overlap.csv", [{"pair": i + 1, **{q: int(pairs[q][i]) for q in KEYS}} for i in range(500)])
    wcsv(c.DATA / "distribution.csv", dist); wcsv(c.DATA / "enter_by_skill.csv", ent)

    # 図1：残った人数の分布
    fig, ax = plt.subplots(figsize=(8, 4.5)); x = np.arange(7)
    for i, (key, col, lab) in enumerate((("total", c.ORANGE, "合計で並べる"), ("max", c.BLUE, "1匹の最大で並べる"), ("random_expected", c.GRAY, "でたらめに10人を選ぶ（式）"))):
        ax.bar(x + (i - 1) * 0.27, [r[key] for r in dist[:7]], width=0.26, color=col, label=lab)
    ax.set_xticks(x); ax.set_xlabel("1回目も2回目も上位10人に入った人数"); ax.set_ylabel("大会の組の数（500組のうち）")
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("最大で並べたときの残り方は、でたらめに選んだときに近い")
    c.save(fig, "a2809_distribution.png", SRC)

    # 図2：平均と幅
    fig, ax = plt.subplots(figsize=(8, 4.2)); cols = [c.ORANGE, c.BLUE, c.GREEN, c.INK]
    for i, r in enumerate(main_rows):
        y = 3 - i
        ax.plot([r["lo95"], r["hi95"]], [y, y], color=cols[i], lw=3, alpha=0.45, solid_capstyle="butt")
        ax.plot(r["both_top10"], y, "o", color=cols[i], ms=8, label="500組の平均（横線は振れの幅）" if i == 3 else None)
        ax.plot(r["all_pairs"], y - 0.22, "D", color=cols[i], ms=5, mfc="white", label="どの2つの組み合わせでもの平均" if i == 3 else None)
        ax.text(r["hi95"] + 0.03, y, f"{r['both_top10']:.3f}人", va="center", fontsize=10)
    ax.axvline(1, color=c.GRAY, ls="--", lw=1.2); ax.text(0.985, 3.45, "でたらめなら1人", ha="right", fontsize=9, color="#6b6a65")
    ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels([r["measure"] for r in main_rows]); ax.set_xlim(0, 2.1); ax.set_ylim(-0.6, 3.75)
    ax.set_xlabel("2回とも上位10人に入った人数"); ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("最大の幅だけが、でたらめの1人をまたぐ")
    c.save(fig, "a2809_mean_range.png", SRC + "。横線は平均±1.96×標準誤差")

    # 図3：腕前の順ごとの、上位10人に入る割合
    fig, ax = plt.subplots(figsize=(8, 4.3)); x = np.arange(1, 11)
    for q, col in (("total", c.ORANGE), ("max", c.BLUE)):
        y = [e["enter_top10_pct"] for e in ent if e["measure"] == JP[q]]
        ax.plot(x, y, marker="o", color=col, label=f"{JP[q]}で並べる")
        ax.text(1.12, y[0] + 0.5, f"{y[0]:.2f}%", fontsize=9.5, color=col)
    ax.axhline(10, color=c.GRAY, ls="--", lw=1.2, label="でたらめなら10%"); ax.set_ylim(0, 25); ax.set_xticks(x)
    ax.set_xticklabels([f"{i * 10 - 9}〜\n{i * 10}" for i in x], fontsize=9); ax.set_xlabel("腕前の順（10人ずつ、左が高い）"); ax.set_ylabel("1回の大会で上位10人に入る割合（%）")
    ax.legend(frameon=False, fontsize=9.5); ax.set_title("上位に入る割合は、合計では腕前で大きく傾き、最大では傾きが小さい")
    c.save(fig, "a2809_enter_by_skill.png", SRC)
    print(json.dumps({a: b for a, b in out.items() if a != "field_check"}, ensure_ascii=False)); print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
