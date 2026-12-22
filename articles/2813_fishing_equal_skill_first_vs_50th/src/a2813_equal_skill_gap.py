"""2813 腕前が全員同じ100人でも、合計の重さの1位と50位の差は何kgになり、その差を腕前の差と読むと腕前を何倍に見るのか？（釣り大会の重さ）

共通の場（場の種2805）の乱数をそのまま使い、全員の腕前を1.0に置きかえて1,000大会を数える。
大会ごとに合計を大きい順に並べ、1番目−50番目（kg）と 1番目÷50番目（倍）を出して平均する。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT

SRC = "出典：作成者が置いた架空のデータ（記事2813）。架空の場の乱数の種 2805"
ONE = np.ones(100)


def sorted_totals(f, skill=ONE, **kw):
    """合計の重さ（kg）を大会ごとに大きい順に並べる"""
    t = c.catch(f, skill=skill, **kw).sum(axis=2)
    return np.sort(t, axis=1)[:, ::-1] / 1000


def summ(t):
    d, r = t[:, 0] - t[:, 49], t[:, 0] / t[:, 49]
    n = len(d)
    return {"n": n, "first_kg": float(t[:, 0].mean()), "p50_kg": float(t[:, 49].mean()), "last_kg": float(t[:, 99].mean()),
            "diff_kg": float(d.mean()), "diff_se": float(d.std(ddof=1) / n ** 0.5),
            "diff_q10": float(c.q_inv(d, .1)), "diff_q50": float(c.q_inv(d, .5)), "diff_q90": float(c.q_inv(d, .9)),
            "ratio": float(r.mean()), "ratio_se": float(r.std(ddof=1) / n ** 0.5),
            "ratio_q10": float(c.q_inv(r, .1)), "ratio_q50": float(c.q_inv(r, .5)), "ratio_q90": float(c.q_inv(r, .9)),
            "ratio_min": float(r.min()), "ratio_of_means": float(t[:, 0].mean() / t[:, 49].mean())}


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
    eq, sk = sorted_totals(f), sorted_totals(f, None)
    out["main"] = summ(eq)
    out["with_skill"] = summ(sk)
    out["diff_share_of_with_skill_pct"] = 100 * out["main"]["diff_kg"] / out["with_skill"]["diff_kg"]
    rows = [("全員同じ腕前（主な置き方）", out["main"]), ("腕前0.7〜1.3の差がある共通の場", out["with_skill"])]
    for sg in (0.3, 0.9):
        rows.append((f"重さの山の幅{sg}", summ(sorted_totals(f, sig=sg))))
    for h in (2.5, 10):
        rows.append((f"大会の時間{h:g}時間", summ(sorted_totals(f, hours=h))))
    # 10大会ずつ足した合計（1,000大会を100組に分ける）
    raw = c.catch(f, skill=ONE).sum(axis=2)
    ten = np.sort(raw.reshape(100, 10, 100).sum(axis=1), axis=1)[:, ::-1] / 1000
    rows.append(("10大会の合計（100組）", summ(ten)))
    for k in range(1, 6):
        rows.append((f"場を作り直す（乱数の種 {281300 + k}）", summ(sorted_totals(c.make_field(seed=281300 + k)))))
    out["robust"] = [{"variant": a, **b} for a, b in rows]
    json.dump(out, open(RES / "a2813_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "robust.csv", out["robust"])
    wcsv(DATA / "total_by_place.csv", [{"place": i + 1, "equal_skill_kg": float(eq[:, i].mean()), "with_skill_kg": float(sk[:, i].mean())} for i in range(100)])
    wcsv(DATA / "gap_per_tournament.csv", [{"tournament": i + 1, "first_kg": float(eq[i, 0]), "p50_kg": float(eq[i, 49]), "diff_kg": float(eq[i, 0] - eq[i, 49]),
                                           "ratio": float(eq[i, 0] / eq[i, 49])} for i in range(len(eq))])

    m = out["main"]
    R = c.round_half_up
    # 図1：順位ごとの合計の平均
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(1, 101)
    ax.plot(x, sk.mean(0), color=ORANGE, lw=2, ls="--", label="腕前0.7〜1.3の差がある場")
    ax.plot(x, eq.mean(0), color=BLUE, lw=2.4, label="全員同じ腕前")
    for p, v, dx in ((1, m["first_kg"], 3), (50, m["p50_kg"], 2)):
        ax.plot([p], [v], "o", color=BLUE, ms=7)
        ax.annotate(f"{p}位 {R(v, 3)}kg", (p, v), xytext=(p + dx, v - 0.75 if p == 1 else v + 0.65), fontsize=10, color=INK)
    ax.set_ylim(0, None); ax.set_xlim(0, 101); ax.set_xticks([1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    ax.set_xlabel("その大会での合計の順位"); ax.set_ylabel("合計の重さ（kg、1,000大会の平均）")
    ax.set_title("腕前が全員同じでも、1位と50位には大きな差が付く"); ax.legend(frameon=False)
    save(fig, "a2813_total_by_place.png", SRC)

    # 図2：大会ごとの倍率
    fig, ax = plt.subplots(figsize=(8, 4.2))
    r = eq[:, 0] / eq[:, 49]
    ax.hist(r, bins=np.arange(1.0, np.ceil(r.max() * 5) / 5 + 0.05, 0.1), color=LIGHT, edgecolor="white")
    top = ax.get_ylim()[1] * 1.12; ax.set_ylim(0, top); ax.set_xlim(0.9, None)
    ax.axvline(1.0, color=INK, lw=2); ax.text(1.03, top * 0.95, "本当の腕前の比 1.0倍", fontsize=10, va="top")
    ax.axvline(m["ratio"], color=ORANGE, lw=2); ax.text(m["ratio"] + 0.05, top * 0.95, f"平均 {R(m['ratio'], 4)}倍", fontsize=10, va="top", color=ORANGE)
    ax.set_xlabel("1位の合計÷50位の合計（倍）"); ax.set_ylabel("大会の数（1,000大会のうち）")
    ax.set_title("合計の比を腕前の比と読んだときの倍率（全員同じ腕前）")
    save(fig, "a2813_ratio_hist.png", SRC)

    # 図3：時間を延ばすと kg の差は広がり、倍率は縮む
    d = {a: b for a, b in rows}
    lab = ["2.5時間", "5時間", "10時間", "5時間×10大会\nの合計"]
    v = [d["大会の時間2.5時間"], m, d["大会の時間10時間"], d["10大会の合計（100組）"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, yl, tt, col, nd in ((axes[0], "diff_kg", "1位−50位（kg）", "kg の差は広がる", BLUE, 3), (axes[1], "ratio", "1位÷50位（倍）", "倍率は1.0に近づく（破線は本当の1.0倍）", ORANGE, 4)):
        y = [q[key] for q in v]
        ax.bar(range(4), y, color=col, width=0.6)
        for i, t in enumerate(y):
            ax.text(i, t + max(y) * 0.02, f"{R(t, nd)}", ha="center", fontsize=9.5)
        ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, max(y) * 1.15); ax.set_ylabel(yl); ax.set_title(tt)
    axes[1].axhline(1.0, color=INK, lw=1.2, ls="--")
    fig.tight_layout()
    save(fig, "a2813_hours.png", SRC + "。全員同じ腕前")
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
