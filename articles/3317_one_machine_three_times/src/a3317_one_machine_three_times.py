"""3317 10台のうち1台だけが3倍よく止まると、残り9台の動く割合は何ポイント下がるのか？（機械の受け持ち）

共通の場（場の種3309）を使う。1台目だけ動く時間の平均を20分にし、直す時間は変えない。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, watch, running_pct, busy_pct, waits, by_formula, by_formula_mixed, mean_band, boot_band, q_inv, field_check, rounded,
                    always, two_kinds, FIELD_EXPECTED, FIELD_SEED, RUN, FIX, WARM, END, DAYS, RES, DATA, save, BLUE, ORANGE, GRAY, INK)

SRC = "出典：作成者が置いた架空の機械（乱数の種 3309）"
REMAKES = (330901, 330902, 330903, 330904, 330905)
ratio = lambda a, b: a / b


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def formula(n=10, short=20.0, fix=FIX):
    """式：ほかの台の動く割合（もと・あと・下がり）と、よく止まる台の動く割合"""
    a = by_formula(n, fix=fix)["up"]; b = by_formula_mixed([short] + [RUN] * (n - 1), fix=fix)
    return {"others_before": a, "others_after": float(b[1]), "drop": float(a - b[1]), "that_machine_after": float(b[0])}


def formula_wait(run):
    """式：機械ごとの、待ちの平均（動く時間の平均÷動く割合−動く時間の平均−直す時間、分）と、待たずに済む止まり（%。どの台も止まっていない時間の割合÷動く割合）"""
    run = np.asarray(run, float); u = by_formula_mixed(run) / 100; busy = (u / run).sum() * FIX
    return [{"wait": float(r / x - r - FIX), "no_wait_pct": float(100 * (1 - busy) / x), "busy_pct": float(100 * busy)} for r, x in zip(run, u)]


def pair(n=10, short=20.0, seed=FIELD_SEED, **k):
    return watch(*make_field(n, seed=seed, **k)), watch(*make_field(n, run=[short] + [RUN] * (n - 1), seed=seed, **k))


def drop(A, B):
    o = list(range(1, A["n"])); a, b = running_pct(A, o), running_pct(B, o)
    return {"others_before": mean_band(a), "others_after": mean_band(b), "drop": mean_band(a - b)}


def wait_view(W, who):
    s, c = waits(W, who); m = (W["stop"] >= WARM) & (W["stop"] < END) & np.isin(W["who"], who); w = (W["begin"] - W["stop"])[m]
    return {"mean": boot_band(ratio, s, c), "p90": float(q_inv(w, .9)), "no_wait_pct": float(100 * (w <= 0).mean()), "stops_per_machine_day": float(c.mean() / DAYS / len(who))}


def main():
    out = checked(); A, B = pair(); o = list(range(1, 10)); f = formula()
    that = running_pct(A, [0]), running_pct(B, [0]); oth = running_pct(A, o), running_pct(B, o)
    w = {k: {"before": wait_view(A, v), "after": wait_view(B, v)} for k, v in (("others", o), ("that_machine", [0]))}
    out["main"] = {"formula": f, **drop(A, B), "that_before": mean_band(that[0]), "that_after": mean_band(that[1]), "that_drop": mean_band(that[0] - that[1]),
                   "lost_machines_that": mean_band((that[0] - that[1]) / 100), "lost_machines_others": mean_band((oth[0] - oth[1]) * 9 / 100),
                   "busy_before": mean_band(busy_pct(A)), "busy_after": mean_band(busy_pct(B)), "waits": w,
                   "others_wait_times": boot_band(lambda a, b, c, d: a / b / (c / d), *waits(B, o), *waits(A, o)),
                   "that_stops_times": w["that_machine"]["after"]["stops_per_machine_day"] / w["that_machine"]["before"]["stops_per_machine_day"]}
    out["formula_lost_machines"] = {"that_machine": (f["others_before"] - f["that_machine_after"]) / 100, "others": f["drop"] * 9 / 100}
    p, q = formula_wait([RUN] * 10), formula_wait([20.0] + [RUN] * 9)
    out["formula_wait"] = {"before": p[1], "others_after": q[1], "that_machine_after": q[0], "others_times": q[1]["wait"] / p[1]["wait"]}
    out["remake"] = [{"seed": s, **drop(*pair(seed=s))} for s in REMAKES]
    out["by_count_formula"] = {str(n): formula(n) for n in (2, 3, 5, 8, 10, 12, 15, 20, 30)}
    out["by_times_formula"] = {str(c): formula(short=RUN / c) for c in (.5, 1, 1.5, 2, 3, 5, 10, 100)}
    out["by_fix_formula"] = {str(x): formula(fix=float(x)) for x in (2, 3, 6, 9, 12)}
    out["counted"] = {"5台": drop(*pair(5)), "15台": drop(*pair(15)), "30台": drop(*pair(30)), "半分しか止まらない": drop(*pair(short=120.0)), "10倍よく止まる": drop(*pair(short=6.0)),
                      "直す時間がいつも6分": drop(*pair(fix_shape=always)), "直す時間が2分と22分": drop(*pair(fix_shape=two_kinds))}
    dump(out, "a3317_main.json")
    write(RES / "formula_sweeps.csv", [{"changed": nm, "value": k, **v} for nm, key in (("台の数", "by_count_formula"), ("何倍よく止まるか", "by_times_formula"), ("直す時間の平均", "by_fix_formula")) for k, v in out[key].items()])
    write(DATA / "runs.csv", [{"run": i + 1, "others_before": float(oth[0][i]), "others_after": float(oth[1][i]), "that_before": float(that[0][i]), "that_after": float(that[1][i])} for i in range(len(oth[0]))])

    # 図
    m = out["main"]; fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(2)
    for dx, c, lab, v in ((-.19, BLUE, "10台とも平均60分で止まる", (m["that_before"], m["others_before"])), (.19, ORANGE, "1台だけ平均20分で止まる", (m["that_after"], m["others_after"]))):
        ax.bar(x + dx, [z[0] for z in v], width=.36, color=c, label=lab); ax.vlines(x + dx, [z[1] for z in v], [z[2] for z in v], color=INK, lw=1.4)
        for i, z in enumerate(v): ax.text(i + dx, z[2] + 1.2, f"{z[0]:.1f}%", ha="center", fontsize=10)
    ax.set_xticks(x, ["よく止まる1台", "残りの9台（平均）"]); ax.set(ylabel="動く割合（%）", ylim=(0, 105)); ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_title("よく止まるのは1台だけでも、残りの9台の動く割合も下がる"); save(fig, "a3317_both_drop.png", SRC + "。10台を1人で受け持つ。細い線は95%の幅")

    fig, ax = plt.subplots(figsize=(8, 3)); a, b = m["lost_machines_that"][0], m["lost_machines_others"][0]
    ax.barh([0], [a], color=ORANGE, height=.5, label="よく止まる1台が失う分"); ax.barh([0], [b], left=[a], color="white", edgecolor=ORANGE, hatch="//", height=.5, label="残りの9台が失う分の合計")
    ax.text(a / 2, 0, f"{a:.3f}台", ha="center", va="center"); ax.text(a + b / 2, 0, f"{b:.3f}台", ha="center", va="center", bbox=dict(fc="white", ec="none", pad=2))
    ax.set_yticks([]); ax.set(xlabel="減った「動いている台の数」（台）", xlim=(0, .5), ylim=(-.4, .8)); ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    ax.set_title("減った分のほぼ半分は、残りの9台から出ている"); save(fig, "a3317_lost_split.png", SRC + "。10台のうち1台だけ平均20分で止まる", y=-.06)

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True); C = out["counted"]
    k = [2, 3, 5, 8, 10, 12, 15, 20, 30]; axs[0].plot(k, [out["by_count_formula"][str(n)]["drop"] for n in k], "-o", color=GRAY, ms=4, label="式の値")
    g = [(5, C["5台"]), (10, m), (15, C["15台"]), (30, C["30台"])]
    axs[0].errorbar([n for n, _ in g], [r["drop"][0] for _, r in g], yerr=[r["drop"][0] - r["drop"][1] for _, r in g], fmt="o", ms=8, mfc="none", mec=ORANGE, mew=1.8, ecolor=INK, elinewidth=1.2, label="数えた値")
    axs[0].set(xlabel="受け持つ台の数（1台だけ3倍よく止まる）", ylabel="残りの台の動く割合の下がり（ポイント）", xlim=(0, 31)); axs[0].set_title("台の数で、増えてから減る")
    k = [.5, 1, 1.5, 2, 3, 5, 10]; axs[1].plot(k, [out["by_times_formula"][str(n)]["drop"] for n in k], "-o", color=GRAY, ms=4, label="式の値")
    g = [(.5, C["半分しか止まらない"]), (3, m), (10, C["10倍よく止まる"])]
    axs[1].errorbar([n for n, _ in g], [r["drop"][0] for _, r in g], yerr=[r["drop"][0] - r["drop"][1] for _, r in g], fmt="o", ms=8, mfc="none", mec=ORANGE, mew=1.8, ecolor=INK, elinewidth=1.2, label="数えた値")
    axs[1].set(xlabel="1台だけ何倍よく止まるか（10台）", xlim=(0, 10.5)); axs[1].set_title("あまり止まらない台なら、逆に上がる")
    for ax in axs: ax.axhline(0, color=INK, ls=":", lw=1); ax.legend(frameon=False, fontsize=9)
    axs[1].tick_params(labelleft=True); save(fig, "a3317_by_count_times.png", SRC + "。直す時間は平均6分。0より下は、残りの台の動く割合が上がったこと")


if __name__ == "__main__":
    main()
