"""3251 ずれのない機械で、外れが±2を越えたら全部直す決まりと±3を越えたら全部直す決まりとで、500個のうちに要らない直しは何回ずつ出るのか？（設定の直しすぎ）

共通の場（場の種3249）の500個・10,000回を使う。機械は一度もずれないので、出た直しは全部「要らない直し」と数える。
直しをしないときに線の外に出る個数（式）と比べ、直しが次の直しを呼ぶ分を数える。場面の種は使わない。
"""
import json
from math import erfc, sqrt
import numpy as np
from common import (make_noise, still, make, square, mean_band, ratio_band, spread_band, q_inv, field_check, rounded, round_half_up,
                    FIELD_EXPECTED, ITEMS, RES, DATA, save, plt, GREEN, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3251。乱数の種 3249）"
LINES = (1.5, 2, 2.5, 3, 3.5, 4)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def put(o, name, band):
    o[name], o[name + "_low"], o[name + "_high"] = band


def lab(v, nd=4):
    return f"{round_half_up(v, nd):.{nd}f}"


def pct(b):
    return tuple(100 * v for v in b)


def turns(z, line, share=1):
    return make(z, still(), share, line)["turn"].sum(0)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    z = make_noise(); rows, C = [], {}
    for L in LINES:
        R = make(z, still(), 1, L); T = R["turn"]; c = T.sum(0); f = (np.abs(z) > L).sum(0); C[L] = c; o = {"line": L}
        put(o, "turns", mean_band(c)); o["rule_outside"] = ITEMS * erfc(L / sqrt(2)); put(o, "counted_outside", mean_band(f)); put(o, "times", ratio_band(c, f))
        o["p10"], o["p50"], o["p90"], o["most"] = (int(q_inv(c, .1)), int(q_inv(c, .5)), int(q_inv(c, .9)), int(c.max()))
        put(o, "zero_runs_pct", pct(mean_band(c == 0))); put(o, "next_turn_pct", pct(ratio_band((T[1:] & T[:-1]).sum(0), T[:-1].sum(0))))
        o["outside_rate_rule_pct"] = 100 * erfc(L / sqrt(2)); o["aim_after_turn"] = float(np.abs(R["aim"][1:][T[:-1]]).mean()); put(o, "spread", spread_band(square(R["out"])))
        o["runs_with_turn_mean"] = float(c[c > 0].mean()); rows.append(o)
    out["by_line"] = rows; wcsv(RES / "by_line.csv", rows); out["two_over_three"] = list(ratio_band(C[2], C[3])); del R, T
    top = np.sort(C[3])[::-1]; out["line3_top_tenth_share_pct"] = float(100 * top[:len(top) // 10].sum() / top.sum())
    out["line3_twenty_or_more_pct"] = float(100 * (C[3] >= 20).mean()); out["line3_even_among_turned_pct"] = float(100 * (C[3][C[3] > 0] % 2 == 0).mean())
    # ---- 直す割合・ばらつきの形 ----
    rows = [{"case": "主な場", "shape": "hill", "share": 1.0}, {"case": "半分だけ直す", "shape": "hill", "share": .5}, {"case": "2割だけ直す", "shape": "hill", "share": .2},
            {"case": "均しいばらつき", "shape": "flat", "share": 1.0}, {"case": "時々大きいばらつき", "shape": "tails", "share": 1.0}, {"case": "隣どうしが似るばらつき", "shape": "alike", "share": 1.0}]
    for o in rows:
        y = make_noise(shape=o["shape"])
        for L in (2, 3):
            put(o, f"line{L}", mean_band(turns(y, L, o["share"]))); put(o, f"line{L}_outside", mean_band((np.abs(y) > L).sum(0)))
        if o["shape"] == "flat":
            out["flat_largest"] = float(np.abs(y).max())
    out["cases"] = rows; wcsv(RES / "cases.csv", rows); del y
    # ---- 場の作り直し ----
    out["remake"] = []
    for s in range(324901, 324906):
        y = make_noise(s); a, b = turns(y, 2), turns(y, 3)
        out["remake"].append({"seed": s, "line2": float(a.mean()), "line3": float(b.mean()), "two_over_three": float(a.sum() / b.sum()), "line3_p50": int(q_inv(b, .5)), "line3_zero_pct": float(100 * (b == 0).mean()),
                              "line2_times": float(a.sum() / (np.abs(y) > 2).sum()), "line3_times": float(b.sum() / (np.abs(y) > 3).sum())})
    with open(RES / "a3251_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    k = np.bincount(C[3]); wcsv(DATA / "line3_turns_by_run.csv", [{"turns": i, "runs": int(v)} for i, v in enumerate(k)])

    # ---- 図1：直した回数と、直さないとき線の外に出る個数 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); q = [o for o in out["by_line"] if o["line"] in (2, 3)]
    for i, o in enumerate(q):
        ax.bar(i - .2, o["rule_outside"], .36, color=GRAY, label="直しをしないで線の外に出る個数（式）" if i == 0 else None)
        ax.bar(i + .2, o["turns"], .36, color=GREEN, label="線を越えたら全部直すときの、直す回数（数えた値）" if i == 0 else None)
        ax.errorbar(i + .2, o["turns"], [[o["turns"] - o["turns_low"]], [o["turns_high"] - o["turns"]]], color=INK, lw=1, capsize=3)
        ax.text(i - .2, o["rule_outside"] + 1.5, lab(o["rule_outside"]), ha="center", fontsize=10); ax.text(i + .2, o["turns"] + 1.5, lab(o["turns"]), ha="center", fontsize=10)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["線±2", "線±3"]); ax.set_ylim(0, 100); ax.set_ylabel("500個のうちの回数・個数（10,000回の平均）", fontsize=10)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("ずれのない機械：直しは、線の外に出る個数の式より多く出る", fontsize=12.5)
    save(fig, "a3251_turns_against_rule.png", SRC + "。500個×10,000回")

    # ---- 図2：±3の回ごとの直す回数 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); c = np.minimum(C[3], 50); k = np.bincount(c, minlength=51) / 100
    ax.bar(range(51), k, .85, color=GREEN, label="線±3を越えたら全部直す"); o = next(o for o in out["by_line"] if o["line"] == 3)
    ax.text(1.2, k[0] - .8, f"1回も直さない {round_half_up(k[0], 2):g}%", fontsize=9.5)
    ax.axvline(o["turns"], ymax=.5, color=INK, ls=":", lw=1.2); ax.text(o["turns"] + .5, 13.4, f"平均 {lab(o['turns'])}回", fontsize=9.5); ax.axvline(o["p50"], ymax=.66, color=INK, ls="--", lw=1.2); ax.text(o["p50"] + .5, 18.2, f"真ん中の値 {o['p50']}回", fontsize=9.5)
    ax.set_xticks([0, 10, 20, 30, 40, 50]); ax.set_xticklabels(["0", "10", "20", "30", "40", "50以上"]); ax.set_xlabel("500個のうちに直した回数"); ax.set_ylabel("回の割合（%）"); ax.set_ylim(0, 29)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("線±3では、1回も直さない回と、何十回も直す回が混ざる", fontsize=12.5)
    save(fig, "a3251_line3_by_run.png", SRC + "。10,000回")

    # ---- 図3：置き方を変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4), sharey=True); y = np.arange(len(rows))[::-1]
    for ax, L, top in ((axes[0], 2, 100), (axes[1], 3, 30)):
        v = np.array([o[f"line{L}"] for o in rows]); e = np.array([[o[f"line{L}"] - o[f"line{L}_low"], o[f"line{L}_high"] - o[f"line{L}"]] for o in rows]).T
        ax.barh(y, v, .6, color=GREEN, label="線を越えたら直す（数えた回数）"); ax.errorbar(v, y, xerr=e, fmt="none", color=INK, lw=1, capsize=2)
        for a, b in zip(v, y):
            ax.text(a + top * .015, b, f"{round_half_up(a, 2):g}", va="center", fontsize=9.5)
        ax.set_xlim(0, top); ax.set_title(f"線±{L}", fontsize=12); ax.set_xlabel("500個のうちに直した回数（平均）")
    axes[0].set_yticks(y); axes[0].set_yticklabels(["主な場（全部直す）"] + [o["case"] for o in rows[1:]]); axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.suptitle("ばらつきの形や直す割合で、要らない直しの数は大きく変わる", fontsize=12.5, y=1.0); fig.tight_layout()
    save(fig, "a3251_cases.png", SRC + "。どれもずれのない機械、500個×10,000回。左右で横軸の目盛りが違う")


if __name__ == "__main__":
    main()
