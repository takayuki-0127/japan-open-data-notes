"""3045 1,000人の集まりで10代さかのぼると、1人の先祖は2倍を10回重ねた1,024人でなく平均何人なのか？（先祖の数）

共通の場（場の種3045）の系図を代ごとにさかのぼり、違う人の数を数えて、1代ごとの重なりの式と比べる。
作り直しの乱数の種は 304501〜304505。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import BLUE, GRAY, INK, DATA, RES, save

R = c.round_half_up
SRC = "出典：作成者が置いた架空のデータ（記事3045）。乱数の種 3045"
GENS = 15
REDO = (304501, 304502, 304503, 304504, 304505)


def B(v, nd=4):
    """回ごとの値の平均と幅［平均, 下, 上］"""
    return [R(z, nd) for z in c.mean_band(v)]


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(str(z) for z in r) + "\n")


def check():
    got = c.rounded(c.field_check())
    assert got == c.FIELD_EXPECTED
    return {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}


def main():
    t0 = time.time(); out = {"field_check": check()}
    # ---- 代ごと（全員の平均）と式 ----
    mean, form, rows = {}, {}, []
    for n in c.SIZES:
        mean[n] = c.trace_all(n, gens=GENS)["mean"]; form[n] = c.expect_ancestors(n, GENS)
        for t in range(1, GENS + 1):
            m, lo, hi = B(mean[n][t - 1]); f = R(form[n][t - 1], 4); x = mean[n][t - 1].mean()
            step = x / (mean[n][t - 2].mean() if t > 1 else 1)
            rows.append([n, t, 2 ** t, m, lo, hi, f, R(x - form[n][t - 1], 4), R(100 * x / 2 ** t, 4), R(100 * x / n, 4), R(step, 4)])
    head = ["people", "generation", "doubling", "ancestors", "low", "high", "formula", "counted_minus_formula", "pct_of_doubling", "pct_of_people", "times_previous_generation"]
    wcsv(RES / "by_generation.csv", head, rows)
    pick = {(r[0], r[1]): dict(zip(head[2:], r[2:])) for r in rows}
    out["main_gen10"] = pick[(1000, 10)]
    out["by_size_gen10"] = {n: pick[(n, 10)] for n in c.SIZES}
    out["gen15"] = {n: pick[(n, 15)] for n in c.SIZES}
    # ---- 1人ごとの振れと、1代ずつの式の確かめ（番号0〜9の10人） ----
    prev = np.ones((c.RUNS, c.FOCUS)); one = []
    for t, C, _ in c.trace_focus(1000, 10):
        before = prev; a = c.count_ancestors(C); e = 1000 * (1 - (1 - 2 / 1000) ** prev)
        one.append([t, R(a.mean(), 4), R(e.mean(), 4)] + B((a - e).mean(1)) + [R(1000 * (1 - (1 - 2 / 1000) ** prev.mean()), 4)]); prev = a.astype(float)
    a = prev.astype(int)
    wcsv(RES / "one_step_check.csv", ["generation", "counted_10people", "formula_from_each_person", "difference", "low", "high", "formula_from_mean"], one)
    out["one_step_gen10"] = dict(zip(["generation", "counted_10people", "formula_from_each_person", "difference", "low", "high", "formula_from_mean"], one[-1]))
    z = 1000 * (1 - (1 - 2 / 1000) ** before); out["one_step_gen10"]["from_mean_minus_from_each"] = R(1000 * (1 - (1 - 2 / 1000) ** before.mean()) - z.mean(), 4)
    out["each_person_gen10"] = {"mean": B(a.mean(1)), "q10": int(c.q_inv(a.ravel(), .1)), "median": int(c.q_inv(a.ravel(), .5)), "q90": int(c.q_inv(a.ravel(), .9)), "min": int(a.min()), "max": int(a.max()), "people": int(a.size)}
    # ---- 確かめ：2人ずつの組から親を選ぶ、場の作り直し ----
    p = c.trace_all(1000, gens=10, how="pair")["mean"][9]; out["pair_gen10"] = {"mean": B(p), "minus_main": B(p - mean[1000][9])}
    redo = {s: B(c.trace_all(1000, s, gens=10)["mean"][9]) for s in REDO}; v = [z[0] for z in redo.values()]
    out["redo_gen10"] = {"each": redo, "min": min(v), "max": max(v)}
    (RES / "a3045_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    wcsv(DATA / "runs_gen10.csv", ["run", "mean_200", "mean_500", "mean_1000"] + ["person%d_1000" % i for i in range(10)],
         [[r + 1] + [R(mean[n][9][r], 4) for n in c.SIZES] + [int(z) for z in a[r]] for r in range(c.RUNS)])

    # ---- 図1：代ごと ----
    x = np.arange(1, GENS + 1); y = mean[1000].mean(1)
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    ax.plot(x, 2.0 ** x, "--", color=GRAY, lw=1.8, label="2倍を重ねた数")
    ax.plot(x, y, "-o", color=BLUE, lw=2, ms=6, label="数えた先祖の数（1,000回の平均）")
    ax.plot(x, form[1000], "x", color=GRAY, ms=9, mew=1.6, zorder=5, label="1代ごとの重なりの式")
    ax.axhline(1000, color=INK, ls=":", lw=1); ax.text(1, 1080, "その代の全員（1,000人）", fontsize=9)
    ax.set_yscale("log"); ax.set_yticks([1, 10, 100, 1000, 10000]); ax.set_yticklabels(["1", "10", "100", "1,000", "10,000"]); ax.set_ylim(1, 60000)
    ax.annotate("10代前：1,024", (10, 1024), (7.1, 4200), fontsize=10, arrowprops=dict(arrowstyle="-", color=GRAY))
    ax.annotate("10代前：488.7人", (10, y[9]), (10.4, 110), fontsize=10, arrowprops=dict(arrowstyle="-", color=BLUE))
    ax.annotate("15代前：791.2人", (15, y[14]), (12.9, 230), fontsize=10, arrowprops=dict(arrowstyle="-", color=BLUE))
    ax.set_xticks(x); ax.set_xlabel("何代前か"); ax.set_ylabel("人数（1目盛りで10倍）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("1,000人の集まりでは、先祖は倍々には増えず、15代前でも800人に届かない"); save(fig, "a3045_by_generation.png", SRC)

    # ---- 図2：1人ごとの振れ ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); e = out["each_person_gen10"]
    ax.hist(a.ravel(), bins=np.arange(380, 571, 10), color=BLUE, edgecolor="white", lw=.6, label="1人の10代前の先祖の数（10人×1,000回）")
    ax.axvline(1024, color=GRAY, ls="--", lw=2, label="2倍を10回重ねた1,024人")
    top = ax.get_ylim()[1]
    for q in (e["q10"], e["q90"]):
        ax.axvline(q, color=INK, ls=":", lw=1.2)
    ax.text(e["q90"] + 60, top * .55, "黒い点線は\n10%%点と90%%点\n（%d〜%d人）" % (e["q10"], e["q90"]), fontsize=10)
    ax.set_yticks(range(0, 2501, 500)); ax.set_yticklabels(["0", "500", "1,000", "1,500", "2,000", "2,500"]); ax.set_ylim(0, 2700); ax.set_xlim(360, 1060); ax.set_xlabel("10代前の先祖の数（人。軸は360から）"); ax.set_ylabel("人の数（のべ10,000人のうち）"); ax.legend(frameon=False, fontsize=9.5, loc="upper center")
    ax.set_title("いちばん多い人でも%d人で、1,024人には遠い" % e["max"]); save(fig, "a3045_each_person.png", SRC)

    # ---- 図3：集まりの人数ごと ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); m = [mean[n][9].mean() for n in c.SIZES]; k = np.arange(3)
    ax.bar(k, m, color=BLUE, width=.5, label="数えた先祖の数（1,000回の平均）"); ax.plot(k, [form[n][9] for n in c.SIZES], "x", color=INK, ms=13, mew=4); ax.plot(k, [form[n][9] for n in c.SIZES], "x", color=GRAY, ms=11, mew=2, label="1代ごとの重なりの式")
    ax.axhline(1024, color=GRAY, ls="--", lw=1.8, label="2倍を10回重ねた1,024人")
    for i, n in enumerate(c.SIZES):
        ax.text(i, m[i] + 62, "%.1f人\n（その代の%.1f%%）" % (R(m[i], 1), R(100 * m[i] / n, 1)), ha="center", fontsize=10)
    ax.set_xticks(k); ax.set_xticklabels(["集まりが%s人" % format(n, ",") for n in c.SIZES]); ax.set_ylim(0, 1400); ax.set_ylabel("10代前の先祖の数（人）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("集まりが小さいほど、10代前の先祖は1,024人から遠い"); save(fig, "a3045_by_size.png", SRC)
    print("%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
