"""3049 2つの村に分かれて行き来が1%のときと10%のときとで、全員に共通の先祖が初めて現れる代は何代違うか（先祖の数）

1,000人を村A・村B の500人ずつに分け、親1人ごとに、決めた割合でもう一方の村から選ぶ。全員の子孫の表を持ってさかのぼり、
全員に共通の先祖が初めて現れる代と、全員の先祖かだれの先祖でもないかに分かれ切る代を1,000回数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (trace_all, parents, mean_band, q_inv, rounded, round_half_up, field_check, save, FIELD_EXPECTED, FIELD_SEED,
                    DATA, RES, GREEN, INK)

NO = 3049
SRC = "出典：作成者が置いた架空のデータ（記事3049）。"
RATES = (.002, .005, .01, .02, .05, .1, .5)                    # もう一方の村から選ぶ割合
REMAKE = (304501, 304502, 304503, 304504, 304505)              # 場を作り直すときの種（親も行き来も引き直す）


def num(v, nd):
    return f"{round_half_up(v, nd):.{nd}f}"


def flat(name, b):
    """［値, 幅の下, 幅の上］を csv の3列に広げる"""
    return {name: b[0], name + "_lo": b[1], name + "_hi": b[2]}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(rows[0]) + "\n")
        for r in rows:
            h.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in r.values()) + "\n")


def swing(v):
    """1回ごとの振れ：10%点・90%点・最小・最大"""
    return [int(q_inv(v, .1)), int(q_inv(v, .9)), int(v.min()), int(v.max())]


def by_gen(v):
    """値ごとの、1,000回のうちの割合%"""
    return {str(k): float(100 * (v == k).mean()) for k in range(int(v.min()), int(v.max()) + 1)}


def two(n, m, seed=FIELD_SEED, extra=NO, gens=None):
    return trace_all(n, seed, gens=gens, how="block", x=(2, m), extra=extra)


def summary(r):
    assert (r["first"] > 0).all() and (r["split"] > 0).all()
    return {"first": mean_band(r["first"]), "first_swing": swing(r["first"]), "split": mean_band(r["split"]), "split_swing": swing(r["split"]),
            "at_split_pct": mean_band(r["at_split"]), "runs_found": int((r["first"] > 0).sum())}


def crossing(m):
    """1代前の親2,000人分のうち、もう一方の村の人の数（1回ごと）"""
    P = parents(1, 1000, 1000, how="block", x=(2, m), extra=NO)
    return ((P // 500) != (np.arange(1000) // 500)[None, :, None]).sum((1, 2))


def draw(out):
    """図3枚。数字は全部 out（results の json と同じ中身）から取る"""
    # ---- 図1：行き来の割合ごとの2つの代 ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4)); fig.subplots_adjust(wspace=.25); x = np.arange(len(RATES))
    for ax, k, mf, t, lim in ((axs[0], "first", GREEN, "全員に共通の先祖が初めて現れる代", (10, 13.2)), (axs[1], "split", "white", "分かれ切る代", (20, 29.6))):
        ax.axhline(out["one_group"][k][0], color=INK, ls=":", lw=1.4, label=f"村に分けない（{num(out['one_group'][k][0], 2)}代前）")
        ax.plot(x, [c[k][0] for c in out["rates"]], color=GREEN, marker="o", mfc=mf, ms=8, label="2つの村", zorder=2)
        for i, c in enumerate(out["rates"]):
            ax.plot([i, i], c[k][1:], color=INK, lw=1.4, zorder=3); ax.text(i + .1, c[k][0] + (lim[1] - lim[0]) * .03, num(c[k][0], 2), ha="left", fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels([f"{100 * m:g}%" for m in RATES]); ax.set_ylim(*lim); ax.set_xlim(-.4, 6.8); ax.set_title(t, fontsize=12); ax.set_xlabel("もう一方の村から親を選ぶ割合"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    axs[0].set_ylabel("何代前か（1,000回の平均）"); fig.suptitle("1,000人の場では、行き来1%と10%で、現れる代の平均の差は1代弱", fontsize=13, y=1.02)
    save(fig, "a3049_by_rate.png", SRC + "細い縦線は95%の幅。縦軸は左が10代、右が20代から始めている", y=-.05)

    # ---- 図2：1回ごとの代 ----
    fig, axs = plt.subplots(2, 1, figsize=(7.6, 5.4), sharex=True); fig.subplots_adjust(hspace=.32)
    for ax, k in zip(axs, ("1", "10")):
        g = out["main"]["first_by_gen_pct"][k]; ax.bar([int(t) for t in g], list(g.values()), color=GREEN, width=.7, label="1,000回のうちの割合")
        for t, p in g.items():
            ax.text(int(t), p + 2, num(p, 1) + "%", ha="center", fontsize=9.5)
        ax.set_ylim(0, 96); ax.set_ylabel("回の割合（%）"); ax.set_title(f"行き来{k}%（平均 {num(out['main'][f'first_{k}pct'][0], 2)}代前）", fontsize=11.5); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    axs[1].set_xticks(range(9, 15)); axs[1].set_xlim(8.5, 14.5); axs[1].set_xlabel("全員に共通の先祖が初めて現れた代（何代前か）")
    fig.suptitle("1回ごとに見た、初めて現れる代（1,000人・1,000回）", fontsize=13, y=.99)
    save(fig, "a3049_by_run.png", SRC + "村A・村Bは500人ずつ")

    # ---- 図3：差の大きさ（主な場・作り直し・200人） ----
    rows = [("1,000人（主な場）", out["main"]["diff"], GREEN)] + [(f"1,000人・作り直し{i + 1}", [r["diff"], r["diff_lo"], r["diff_hi"]], GREEN) for i, r in enumerate(out["remake"])] + [("200人（100人ずつ）", out["n200"]["diff"], GREEN)]
    fig, ax = plt.subplots(figsize=(8, 4.4)); ax.axvline(1, color=INK, ls=":", lw=1.4)
    for i, (nm, b3, c) in enumerate(rows):
        ax.plot(b3[1:], [i, i], color=INK, lw=1.4); ax.plot(b3[0], i, "s" if "200人" in nm else "o", color=c, ms=8, label={0: "1,000人", 6: "200人"}.get(i)); ax.text(b3[1] - .02, i, num(b3[0], 2), va="center", ha="right", fontsize=10)
    ax.text(1.01, -.62, "ちょうど1代", fontsize=9.5, va="center"); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.set_ylim(len(rows) - .5, -.9); ax.set_xlim(0, 1.6); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    ax.set_xlabel("行き来1%のときが、10%のときより何代さかのぼるか"); ax.set_title("1%と10%の差は、1,000人では1代弱、200人では1代を超える")
    save(fig, "a3049_difference.png", SRC + "細い横線は95%の幅。どの場も1,000回")


def main():
    raw = field_check(); got = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}}
    whole = trace_all(); R = {m: two(1000, m) for m in RATES}
    out["one_group"] = summary(whole)
    out["rates"] = [{"rate_pct": 100 * m, **summary(r), "later_than_one_group": mean_band(r["first"] - whole["first"]),
                     "split_later_than_one_group": mean_band(r["split"] - whole["split"])} for m, r in R.items()]
    a, b = R[.01], R[.1]; d = a["first"] - b["first"]
    out["main"] = {"first_1pct": mean_band(a["first"]), "first_10pct": mean_band(b["first"]), "diff": mean_band(d), "diff_by_run_pct": by_gen(d),
                   "split_diff": mean_band(a["split"] - b["split"]), "at_split_diff_points": mean_band(a["at_split"] - b["at_split"]),
                   "first_by_gen_pct": {"1": by_gen(a["first"]), "10": by_gen(b["first"])},
                   "crossing_parents_1gen": {"1": mean_band(crossing(.01)), "10": mean_band(crossing(.1))}}
    s0, s1, s2 = trace_all(200), two(200, .01), two(200, .1)
    out["n200"] = {"one_group": summary(s0), "1": summary(s1), "10": summary(s2), "diff": mean_band(s1["first"] - s2["first"]), "split_diff": mean_band(s1["split"] - s2["split"])}
    out["remake"] = []
    for s in REMAKE:
        x, y = (two(1000, m, s, s, 18)["first"] for m in (.01, .1)); assert min(x.min(), y.min()) > 0
        out["remake"].append({"seed": s, "first_1pct": float(x.mean()), "first_10pct": float(y.mean()), **flat("diff", mean_band(x - y))})
    v = [r["diff"] for r in out["remake"]]; out["remake_range"] = {"low": min(v), "high": max(v), "main": out["main"]["diff"][0], "main_inside": min(v) <= out["main"]["diff"][0] <= max(v)}

    (RES / "a3049_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_rate.csv", [{"rate_pct": c["rate_pct"], **flat("first", c["first"]), **flat("split", c["split"]), **flat("at_split_pct", c["at_split_pct"]), **flat("later_than_one_group", c["later_than_one_group"])} for c in out["rates"]])
    write_csv(RES / "remake.csv", out["remake"])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "first_1pct": int(a["first"][i]), "first_10pct": int(b["first"][i]), "first_one_group": int(whole["first"][i]),
                                     "split_1pct": int(a["split"][i]), "split_10pct": int(b["split"][i]), "split_one_group": int(whole["split"][i])} for i in range(len(d))])
    draw(out)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
