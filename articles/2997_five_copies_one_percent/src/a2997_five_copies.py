"""2997 1回写すごとに語の1%を間違える写しを5回重ねると、もとの文と違う語は5%になるのか、それより少ないのか？（写しの系統）

共通の場（場の種2997、1,000回）。木を使わず、1本の道で続けて写す（写し1→2→…→50）。数えた値を、式の値・足し算の見込みと比べ、
足し算より少ない分を「同じ語にまた当たった分」と「もとの語へ戻った分」に分けて数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2997
SRC = "出典：作成者が置いた架空の場（記事2997、乱数の種 2997）"
REMAKE = (299701, 299702, 299703, 299704)  # 場を作り直す確かめの種


def m3(v):
    """1回ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回ごとの振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）、振れは2列（10%点・90%点）に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif isinstance(v, list):
                o[k + "_p10"], o[k + "_p90"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(rows, key):
    """平均と、図に付ける幅（平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def dump(res, name):
    json.dump(res, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


INKBAR = {"ecolor": INK, "elinewidth": 1, "capsize": 3}


def chain(n, p=P_ERR, alt=ALT, seed=FIELD_SEED):
    """1本の道で n 回続けて写した本文［回×写し×語］。乱数は写しの順に引くので、先の写しは n を変えても同じ"""
    return write_copies(np.tile(np.arange(n) - 1, (RUNS, 1)), seed, p, WORDS, alt)


def formula(n, p=P_ERR, alt=ALT):
    """違う語の割合（%）。1回ごとに e×(1−p÷別の語の数)＋(1−e)×p"""
    e = 0.0
    for _ in range(n):
        e = e * (1 - p / alt) + (1 - e) * p
    return 100 * e


def pct(X, n):
    return 100 * wrong(X[:, n - 1]) / WORDS


def split(X, n):
    """n 回目までの間違いの内わけ（1回ごとの、1,000語のうちの割合%）。
    events 写すときに変わった回数の合計、again そのうち前に変わった語にまた当たった分、back もとの語へ戻っていた語、left 違ったままの語"""
    Y = X[:, :n]; hit = np.zeros((RUNS, WORDS), dtype=np.int16); prev = np.zeros((RUNS, WORDS), dtype=np.int8)
    for c in range(n):
        hit += Y[:, c] != prev; prev = Y[:, c]
    k = 100 / WORDS; ev = hit.sum(1) * k; once = (hit > 0).sum(1) * k; back = ((hit > 0) & (prev == 0)).sum(1) * k; left = wrong(prev) * k
    assert np.allclose(once - back, left)
    return {"copies": n, "events": m3(ev), "again": m3(ev - once), "back": m3(back), "left": m3(left)}


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    X = chain(50); d = pct(X, 5)
    res["main"] = {"five_copies_pct": m3(d), "formula_pct": formula(5), "formula_no_return_pct": 100 * (1 - .99 ** 5), "short_of_5_points": m3(5 - d), "swing": swing(d),
                   "runs_below_5_pct": m3(100. * (d < 5 - 1e-9)), "runs_equal_5_pct": m3(100. * (abs(d - 5) < 1e-9)), "runs_above_5_pct": m3(100. * (d > 5 + 1e-9))}
    rows = [{"copies": n, "sum_pct": float(n), "counted": m3(pct(X, n)), "formula": formula(n), "swing": swing(pct(X, n)), "counted_over_sum_pct": 100 * float(pct(X, n).mean()) / n, "formula_over_sum_pct": 100 * formula(n) / n} for n in range(1, 51)]
    res["by_copies"] = [r for r in rows if r["copies"] in (1, 2, 3, 4, 5, 10, 20, 50)]
    res["split"] = [split(X, n) for n in (5, 10, 20, 50)]
    del X
    res["formula_only"] = {"limit_pct": 100 * ALT / (ALT + 1), "first_copies_under_90pct_of_sum": next(n for n in range(1, 200) if formula(n) < .9 * n), "first_copies_over_half": next(n for n in range(1, 500) if formula(n) > 50)}
    rob = []
    for p, a in ((.005, 4), (.01, 4), (.03, 4), (.1, 4), (.01, 1), (.01, 20)):
        z = pct(chain(5, p, a), 5); rob.append({"error_pct": 100 * p, "other_words": a, "sum_pct": 500 * p, "counted": m3(z), "formula": formula(5, p, a), "swing": swing(z), "counted_over_sum_pct": 100 * float(z.mean()) / (500 * p), "formula_over_sum_pct": 100 * formula(5, p, a) / (500 * p)})
    res["robust"] = rob
    res["remake"] = [{"seed": s, "five_copies_pct": m3(pct(chain(5, seed=s), 5))} for s in REMAKE]
    dump(res, "a2997_main.json"); write_csv(RES / "by_copies.csv", rows); write_csv(RES / "robust.csv", rob)
    write_csv(DATA / "runs_five_copies.csv", [{"run": i + 1, "different_words": int(round(v * WORDS / 100))} for i, v in enumerate(d)])

    # 図1：重ねた回数と違う語の割合
    x = np.arange(1, 51); y, e = err(rows, "counted"); f = np.array([r["formula"] for r in rows])
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.plot(x, x, color=GRAY, ls="--", label="足し算の見込み（1%×回数）"); ax.plot(x, f, color=GRAY, lw=5, alpha=.45, label="式の値（同じ語に重なる分を引く）")
    ax.plot(x, y, color=INK, lw=2.6); ax.plot(x, y, color=LIGHT, lw=1.6, marker="o", ms=4.5, mec=INK, mew=.6, label="数えた値（1,000回の平均）")
    for n, dx, dy in ((5, 12, -14), (10, 12, -14), (20, 12, -14), (50, 6, -34)): ax.annotate(f"{n}回 {t(y[n-1])}%", (n, y[n - 1]), xytext=(dx, dy), textcoords="offset points", ha="right" if n == 50 else "left", fontsize=10)
    ax.set_xlim(0, 52); ax.set_ylim(0, 53); ax.set_xlabel("続けて写した回数"); ax.set_ylabel("もとの文と違う語の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("5回ならほぼ足し算どおり、50回なら大きく離れる")
    save(fig, "a2997_by_copies.png", SRC)

    # 図2：1回ごとの振れ
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); w = np.round(d * 10).astype(int); v, c = np.unique(w, return_counts=True)
    ax.bar(v / 10, c, .085, color=LIGHT, edgecolor=INK, linewidth=.7, label="5回写したあとの1,000回分"); ax.axvline(5, color=INK, ls=":", lw=1.6, label="5%ちょうど"); ax.axvline(formula(5), color=GRAY, lw=2, label=f"式の値 {t(formula(5), 4)}%")
    m = res["main"]; top = c.max() * 1.32; ax.set_ylim(0, top)
    ax.text(3.0, top * .60, f"5%より少ない\n{t(m['runs_below_5_pct'][0], 1)}%", ha="center", fontsize=10.5); ax.text(6.6, top * .60, f"5%より多い\n{t(m['runs_above_5_pct'][0], 1)}%", ha="center", fontsize=10.5)
    ax.set_xlabel("もとの文と違う語の割合（%）"); ax.set_ylabel("回数（回）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("1回ごとに見ると、5%より多い回も約4割ある")
    save(fig, "a2997_runs.png", SRC)

    # 図3：足し算の見込みのうち、どれだけになるか
    A = [r for r in rob if r["other_words"] == 4]; B = [r for r in rows if r["copies"] in (5, 10, 20, 50)]
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4.4), sharey=True)
    for ax, R, lab, xl, tt in ((axs[0], B, [f"{r['copies']}回" for r in B], "続けて写した回数（間違いは1%）", "回数を増やす"), (axs[1], A, [f"{r['error_pct']:g}%" for r in A], "1回写すごとの間違いの割合（5回）", "間違いの割合を変える")):
        h = [r["counted_over_sum_pct"] for r in R]; ff = [r["formula_over_sum_pct"] for r in R]; q = np.arange(len(R))
        ax.bar(q, h, .6, color=LIGHT, edgecolor=INK, linewidth=.8, label="数えた値"); ax.plot(q, ff, ls="", marker="D", color=GRAY, mec=INK, mew=.5, label="式の値"); ax.axhline(100, color=INK, ls=":", lw=1.2)
        for i, z in enumerate(h): ax.text(i, z - 9, t(z, 1), ha="center", fontsize=10)
        ax.set_xticks(q, lab); ax.set_xlabel(xl); ax.set_title(tt, fontsize=12); ax.set_ylim(0, 128)
    axs[0].set_ylabel("足し算の見込みを100としたとき"); axs[1].legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2)
    fig.suptitle("回数が多いほど、間違いが多いほど、足し算より少なくなる", fontsize=13); fig.tight_layout()
    save(fig, "a2997_share_of_sum.png", SRC + "。点線は足し算の見込みどおり（100）")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
