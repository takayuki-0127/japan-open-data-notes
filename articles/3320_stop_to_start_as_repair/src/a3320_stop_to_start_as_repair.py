"""3320 「止まってから動くまで」の記録を直す時間として読むと、10台の持ち場の直す時間を何倍に見て、その値で組んだ受け持ちの台数は何台少なくなるのか？（機械の受け持ち）

共通の場（場の種3309）を使う。受け持ちの台数は、式で動く割合が目安（7割）以上になる最大の台数とする。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, watch, by_formula, mean_band, boot_band, q_inv, field_check, rounded,
                    always, two_kinds, FIELD_EXPECTED, FIELD_SEED, FIX, WARM, END, DAY, RES, DATA, save, BLUE, ORANGE, INK)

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
GOAL = 70


def most(fix, goal=GOAL, shape="long_tail"):
    """動く割合が goal% 以上になる最大の台数（1台でも届かなければ0）"""
    n = 0
    while by_formula(n + 1, fix=fix, shape=shape)["up"] >= goal: n += 1
    return n


def record(W, lo=WARM, hi=END):
    """回ごとの、止まってから動くまでの合計・直す時間の合計・止まりの回数"""
    m = (W["stop"] >= lo) & (W["stop"] < hi); return ((W["back"] - W["stop"]) * m).sum(0), ((W["back"] - W["begin"]) * m).sum(0), m.sum(0)


def view(W):
    rec, fx, c = record(W); v = rec.sum() / c.sum()
    return {"record_min": boot_band(ratio, rec, c), "true_min": boot_band(ratio, fx, c), "times": boot_band(ratio, rec, fx), "machines_true": most(FIX), "machines_misread": most(v)}


def spread(v):
    k, c = np.unique([most(x) for x in v], return_counts=True)
    return {"record_p10_p50_p90": [float(q_inv(v, q)) for q in (.1, .5, .9)], "machines": {str(int(a)): int(b) for a, b in zip(k, c)}}


def main():
    out = checked(); W = watch(*make_field(10)); q = by_formula(10); fr = q["wait"] + FIX; m = view(W); v = m["record_min"][0]
    z = (W["stop"] >= WARM) & (W["stop"] < END); free = z & (W["begin"] <= W["stop"])
    out["main"] = {"goal_pct": GOAL, "formula": {"record_min": fr, "times": fr / FIX, "machines_true": most(FIX), "machines_misread": most(fr), "no_wait_stops_pct": (100 - q["busy"]) * (10 / 60) / (q["busy"] / 100 / FIX), "no_wait_record_min": FIX}, **m,
                   "no_wait_stops_pct": float(100 * free.sum() / z.sum()), "no_wait_record_min": float((W["back"] - W["stop"])[free].mean())}
    out["remake"] = [{"seed": s, **view(watch(*make_field(10, seed=s)))} for s in REMAKES]
    out["up_by_count"] = {str(n): {"true": by_formula(n)["up"], "misread": by_formula(n, fix=fr)["up"]} for n in range(1, 21)}
    out["by_goal"] = {str(g): [most(FIX, g), most(fr, g), most(v, g)] for g in (50, 60, 65, 70, 75, 78, 80, 85, 90)}
    out["by_recorded_count"] = {}
    for n in (1, 2, 5, 8, 10, 15):
        r = by_formula(n)["wait"] + FIX; out["by_recorded_count"][str(n)] = {"formula_record_min": r, "formula_times": r / FIX, "machines_misread": most(r), "counted": view(W if n == 10 else watch(*make_field(n)))["times"]}
    a, _, c = record(W); long = a / c; a, _, c = record(W, WARM, WARM + DAY); one = a / c
    out["by_record_length"] = {"42日": spread(long), "1日": spread(one)}
    out["by_shape"] = {nm: {**view(watch(*make_field(10, fix_shape=s))), "with_own_shape": [most(FIX, shape=k), most(by_formula(10, shape=k)["wait"] + FIX, shape=k)], "formula_times": by_formula(10, shape=k)["wait"] / FIX + 1}
                       for nm, s, k in (("直す時間がいつも6分", always, "always"), ("直す時間が2分と22分", two_kinds, "two_kinds"))}
    dump(out, "a3320_main.json")
    write(RES / "by_goal.csv", [{"goal_pct": int(g), "machines_true": x[0], "machines_misread": x[1], "machines_misread_counted": x[2], "fewer": x[0] - x[1]} for g, x in out["by_goal"].items()])
    write(RES / "up_by_count.csv", [{"machines": int(n), "up_true": x["true"], "up_misread": x["misread"]} for n, x in out["up_by_count"].items()])
    write(DATA / "records.csv", [{"run": i + 1, "record_42days_min": float(long[i]), "machines_42days": most(long[i]), "record_1day_min": float(one[i]), "machines_1day": most(one[i])} for i in range(len(long))])

    # 図
    u = out["up_by_count"]; x = np.arange(1, 21); fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for k, c, st, lab, n in (("true", BLUE, "-o", "直す時間を平均6分と正しく読む", 13), ("misread", ORANGE, "--s", f"止まってから動くまで（平均{fr:.1f}分）を直す時間と読む", 3)):
        ax.plot(x, [u[str(i)][k] for i in x], st, color=c, ms=4, label=lab); y = u[str(n)][k]; ax.plot(n, y, "o", ms=13, mfc="none", mec=INK, mew=1.4); ax.annotate(f"{n}台：{y:.1f}%", (n, y), xytext=(8, 12), textcoords="offset points", fontsize=10, bbox=dict(fc="white", ec="none", pad=1))
    ax.axhline(GOAL, color=INK, ls=":", label="置いた目安（動く割合7割）"); ax.axhline(80, color=INK, ls=(0, (1, 4)), lw=1, label="目安を8割にすると"); ax.set(xlabel="1人が受け持つ台の数", ylabel="式で見込む動く割合（%）", ylim=(0, 128), xticks=range(1, 21), yticks=range(0, 101, 20)); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.set_title("7割の目安で組むと、13台のはずが3台になる"); save(fig, "a3320_up_by_count.png", SRC + "。式の値。丸は目安7割に届く最大の台数。8割の目安だと9台と0台")

    fig, ax = plt.subplots(figsize=(8, 4.4)); g = ["50", "60", "65", "70", "75", "80", "85"]; i = np.arange(len(g))
    for dx, j, c, lab in ((-.19, 0, BLUE, "正しく読んだとき"), (.19, 1, ORANGE, "止まってから動くまでを直す時間と読んだとき")):
        h = [out["by_goal"][k][j] for k in g]; ax.bar(i + dx, h, width=.36, color=c, label=lab)
        for a_, b_ in zip(i, h): ax.text(a_ + dx, b_ + .3, f"{b_}台", ha="center", fontsize=9)
    ax.set_xticks(i, [f"{float(k) / 10:g}割" for k in g]); ax.set(xlabel="動く割合の目安（これ以上になる最大の台数を選ぶ）", ylabel="受け持ちの台数（台）", ylim=(0, 23)); ax.legend(frameon=False, fontsize=9)
    ax.set_title("少なくなる台の数は目安で変わり、8割以上なら0台と出る"); save(fig, "a3320_by_goal.png", SRC + "。記録したのは10台の持ち場。記録の平均は式の値（数えた記録の平均で決めても、7.5割が1台になるほかは同じ）")

    fig, ax = plt.subplots(figsize=(8, 4.4)); i = np.arange(14)
    for dx, k, fc, lab in ((-.2, "42日", ORANGE, "42日の記録で決める"), (.2, "1日", "white", "1日だけの記録で決める")):
        h = out["by_record_length"][k]["machines"]; ax.bar(i + dx, [h.get(str(j), 0) for j in i], width=.38, color=fc, edgecolor=ORANGE, lw=1.4, label=lab)
    ax.axvline(13, ymax=.62, color=INK, ls=":"); ax.text(12.85, 200, "正しく読めば13台", ha="right", fontsize=9)
    ax.set_xticks(i); ax.set(xlabel="決まった受け持ちの台数（台）", ylabel="回の数（400回のうち）", ylim=(0, 340)); ax.legend(frameon=False, fontsize=9); ax.set_title("1日だけの記録だと、決まる台数が大きく散る")
    save(fig, "a3320_record_length.png", SRC + "。10台の持ち場の記録、目安は動く割合7割")


if __name__ == "__main__":
    main()
