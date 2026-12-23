"""3319 直す人の手が8割埋まっている10台の持ち場で、10分以上続けて手の空く時間は、全体の何%なのか？（機械の受け持ち）

共通の場（場の種3309）を使う。直し終えて1台も止まっていない所から、次に1台止まるまでを1回の空きとする。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, watch, busy_pct, inside, by_formula, mean_band, boot_band, q_inv, field_check, rounded,
                    always, two_kinds, even_half, FIELD_EXPECTED, FIELD_SEED, RUN, FIX, WARM, END, DAYS, RES, DATA, save, BLUE, GRAY, INK, LIGHT)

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
SPAN = END - WARM


def gaps(W):
    """手の空きの1回ごとの、始まり・終わり・数える時間に入る分［番目×回］"""
    a = np.concatenate([np.zeros((1, W["go"].shape[1])), W["back"][:-1]]); return a, W["go"], inside(a, W["go"])


def spare(W, line=10.0):
    """1回が line 分以上続く空きの分・全部の空きの分・空きの回数・line 以上の回数（回ごと）"""
    a, b, t = gaps(W); long = b - a >= line; m = (b > a) & (a >= WARM) & (a < END)
    return (t * long).sum(0), t.sum(0), m.sum(0), (m & long).sum(0)


def view(W, line=10.0):
    a, t, c, l = spare(W, line)
    return {"busy": mean_band(busy_pct(W)), "free": mean_band(100 * t / SPAN), "long_free": mean_band(100 * a / SPAN), "long_of_free_pct": boot_band(lambda x, y: 100 * x / y, a, t),
            "mean_gap_min": float(t.sum() / c.sum()), "gaps_per_day": float(c.mean() / DAYS), "long_count_pct": float(100 * l.sum() / c.sum()), "long_gaps_per_day": float(l.mean() / DAYS)}


def formula(n, busy, line=10.0):
    """式：空きの長さは平均 60÷台の数 の右に長い形になる。line 分以上続く空きが全体に占める割合（%）"""
    r = line * n / RUN; return float((100 - busy) * np.exp(-r) * (1 + r))


def same_busy(n, goal):
    """手の埋まりが goal になる、直す時間の平均（分）"""
    lo, hi = .1, 200.0
    for _ in range(60):
        z = (lo + hi) / 2; lo, hi = (z, hi) if by_formula(n, fix=z)["busy"] < goal else (lo, z)
    return z


def main():
    out = checked(); W = watch(*make_field(10)); goal = by_formula(10)["busy"]; a, b, t = gaps(W); g = (b - a)[(b > a) & (a >= WARM) & (a < END)]
    out["main"] = {"formula": {"busy": goal, "free": 100 - goal, "long_free": formula(10, goal), "long_of_free_pct": formula(10, 0), "mean_gap_min": RUN / 10, "gaps_per_day": (100 - goal) / 100 * 480 / (RUN / 10), "long_count_pct": float(100 * np.exp(-10 / (RUN / 10)))}, **view(W),
                   "gap_quantiles_min": {str(q): float(q_inv(g, q)) for q in (.1, .5, .9, .99)}, "gap_max_min": float(g.max())}
    d = np.stack([(inside(a, b, x, x + 480) * (b - a >= 10)).sum(0) for x in range(WARM, END, 480)])
    out["by_day"] = {"mean_min": float(d.mean()), "p10": float(q_inv(d, .1)), "p50": float(q_inv(d, .5)), "p90": float(q_inv(d, .9)), "zero_days_pct": float(100 * (d == 0).mean())}
    out["remake"] = [{"seed": s, **view(watch(*make_field(10, seed=s)))} for s in REMAKES]
    out["by_line"] = {str(x): {"formula": formula(10, goal, x), "counted": view(W, float(x))["long_free"]} for x in (3, 5, 10, 15, 20, 30)}
    out["by_count"] = {}
    for n in (3, 5, 10, 20, 30):
        f = FIX if n == 10 else same_busy(n, goal); out["by_count"][str(n)] = {"fix_min": f, "formula": formula(n, by_formula(n, fix=f)["busy"]), **(view(W) if n == 10 else view(watch(*make_field(n, fix=f))))}
    out["by_shape"] = {nm: view(watch(*make_field(10, **k))) for nm, k in (("直す時間がいつも6分", {"fix_shape": always}), ("直す時間が2分と22分", {"fix_shape": two_kinds}), ("動く時間が30〜90分", {"run_shape": even_half}), ("動く時間がいつも60分", {"run_shape": always}))}
    out["by_shape_formula"] = {nm: {"busy": b, "long_free": formula(10, b)} for nm, b in (("直す時間がいつも6分", by_formula(10, shape="always")["busy"]), ("直す時間が2分と22分", by_formula(10, shape="two_kinds")["busy"]))}
    dump(out, "a3319_main.json")
    write(RES / "by_count.csv", [{"machines": int(n), "fix_min": r["fix_min"], "busy": r["busy"][0], "free": r["free"][0], "long_free": r["long_free"][0], "long_free_formula": r["formula"], "mean_gap_min": r["mean_gap_min"], "gaps_per_day": r["gaps_per_day"]} for n, r in out["by_count"].items()])
    write(RES / "by_line.csv", [{"line_min": int(x), "counted": r["counted"][0], "low": r["counted"][1], "high": r["counted"][2], "formula": r["formula"]} for x, r in out["by_line"].items()])
    e = np.arange(0, 62, 2); lab = np.minimum((g // 2).astype(int), 30); hist = [{"from_min": int(2 * j), "to_min": int(2 * j + 2) if j < 30 else "", "count_pct": float(100 * (lab == j).mean()), "time_pct": float(100 * g[lab == j].sum() / g.sum())} for j in range(31)]
    write(DATA / "gap_lengths.csv", hist)

    # 図
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); k = list(out["by_count"]); r = [out["by_count"][n] for n in k]; y = np.arange(len(k)); bz = np.array([v["busy"][0] for v in r]); lg = np.array([v["long_free"][0] for v in r]); fr = np.array([v["free"][0] for v in r])
    ax.barh(y, bz, color=BLUE, height=.6, label="手が埋まっている時間"); ax.barh(y, lg, left=bz, color=LIGHT, edgecolor=INK, lw=.8, hatch="//", height=.6, label="10分以上続く空き"); ax.barh(y, fr - lg, left=bz + lg, color="white", edgecolor=INK, lw=.8, height=.6, label="10分より短い空き")
    for i in y: ax.text(101, i, f"10分以上 {lg[i]:.1f}%", va="center", fontsize=10)
    ax.set_yticks(y, [f"{n}台（直す時間 平均{v['fix_min']:.1f}分）" for n, v in zip(k, r)]); ax.invert_yaxis(); ax.set(xlabel="全体の時間に占める割合（%）", xlim=(0, 100)); ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(.45, 1), ncol=3)
    ax.set_title("手の埋まりが同じ8割でも、まとまった空きは台の数で変わる", pad=30); save(fig, "a3319_same_busy_by_count.png", SRC + "。手の埋まりが同じになるように、直す時間の平均を台の数ごとに決めた")

    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(0, 30.1, .1); ax.plot(x, [formula(10, goal, v) for v in x], color=GRAY, lw=2, label="式の値"); z = out["by_line"]
    ax.errorbar([int(v) for v in z], [v["counted"][0] for v in z.values()], yerr=[v["counted"][0] - v["counted"][1] for v in z.values()], fmt="o", ms=8, color=BLUE, ecolor=INK, label="数えた値")
    for v, q in z.items(): ax.text(int(v) + .6, q["counted"][0] + .5, f"{int(v)}分以上：{q['counted'][0]:.1f}%", fontsize=9)
    ax.axvline(10, ymax=.42, color=INK, ls=":", lw=1.2); ax.set(xlabel="「まとまった空き」と見なす線（分）", ylabel="全体の時間に占める割合（%）", xlim=(0, 34), ylim=(0, 25)); ax.legend(frameon=False, fontsize=9)
    ax.set_title("線を長くするほど、まとまった空きは減っていく"); save(fig, "a3319_by_line.png", SRC + "。10台。線0分の値が手の空きの全部")

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True); h = hist[:20]
    for ax, key, tt, lft in ((axs[0], "count_pct", "回数で数える", 100 - out["main"]["long_count_pct"]), (axs[1], "time_pct", "時間で数える", 100 - out["main"]["long_of_free_pct"][0])):
        for lo, c, ht, lb in ((True, "white", "", "10分より短い空き"), (False, LIGHT, "//", "10分以上続く空き")):
            q = [v for v in h if (v["from_min"] < 10) == lo]; ax.bar([v["from_min"] + 1 for v in q], [v[key] for v in q], width=2, color=c, edgecolor=INK, lw=.8, hatch=ht, label=f"{lb}（{lft if lo else 100 - lft:.0f}%）")
        ax.axvline(10, color=INK, ls=":", lw=1.2); ax.set(xlabel="空き1回の長さ（分）", xlim=(0, 40)); ax.set_title(tt); ax.legend(frameon=False, fontsize=9)
    axs[0].set_ylabel("空き全体に占める割合（%）"); axs[1].tick_params(labelleft=True); save(fig, "a3319_gap_lengths.png", SRC + "。10台。2分ごと。40分より長い空きは図の外")


if __name__ == "__main__":
    main()
