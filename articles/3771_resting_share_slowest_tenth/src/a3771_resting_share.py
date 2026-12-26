"""3771 100m先に着くまでの時間のうち、岸で止まっていた時間は、全部の葉を合わせると何%で、着くのが遅い1割の葉では何%を占めるのか？（流れる葉）

共通の場の、でたらめな所から放した葉（乱数の種 3765）をそのまま使う。割合は、時間の合計どうしで出す。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

RULES = [("ゆれ半分（1秒0.045m）", {"sway": 0.045}), ("ゆれ2倍（1秒0.18m）", {"sway": 0.18}),
         ("真ん中が平らな流れ（4乗）", {"shape": 4}), ("止まる割合2倍（1秒0.04）", {"catch": 0.04}),
         ("止まる時間2倍（平均120秒）", {"rest": 120.0}), ("止まらない（割合0）", {"catch": 0.0})]
STEPS = (0.5, 0.125, 0.0625)
MU = mean_flow()


def clean(v):
    """json に書く前に、丸めの端だけを落とす（小数10桁）"""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [clean(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    return round(float(v), 10) if isinstance(v, (float, np.floating)) else v


def write_csv(path, rows):
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(keys)
        for r in rows:
            w.writerow([f"{r[k]:.6f}" if isinstance(r[k], (float, np.floating)) else r[k] for k in keys])
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(keys)}


def check():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def show(v, nd=2):
    """図に書く数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}".replace("-", "−")


def bars(ax, x, vals, **kw):
    """棒と幅の線。vals は [値, 下, 上] の並び"""
    v = np.array(vals, float)
    b = ax.bar(x, v[:, 0], **kw)
    ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    return b


SRC = "出典：作成者が置いた架空の小川に流した葉（乱数の種 3765）"


def leaves(seed=FIELD_SEED, **kw):
    """でたらめな所から放した葉（共通の場と同じ乱数）"""
    return drift(starts("random", LEAVES, seed), [seed, 3], MARKS, **kw)


def late(t):
    return t >= q_inv(t, 0.9)


def early(t):
    return t <= q_inv(t, 0.5)


def share(T, R, pick):
    """選んだ葉の、止まっていた時間の合計÷着くまでの時間の合計（%）"""
    def f(s):
        m = pick(T[s]); return 100 * R[s][m].sum() / T[s][m].sum()
    return band(f, len(T))


def every(t):
    return np.ones(len(t), bool)


def flat(name, d):
    r = {"case": name}
    for i, L in enumerate(MARKS):
        if L in (25, 100, 400):
            r[f"all_{L}m_pct"] = share(d["time"][i], d["rest"][i], every)[0]
            r[f"slowest_tenth_{L}m_pct"] = share(d["time"][i], d["rest"][i], late)[0]
    return r


def draw(out):
    """図を描く（results に書いた値から）"""
    cases = out["cases"]
    M = out["main_100m"]; hatch = dict(color="white", edgecolor=GRAY, hatch="///", linewidth=1.2)
    # ---- 図1：時間の中身 ----
    fig, ax = plt.subplots(figsize=(8.8, 4)); names = ["全部の葉", "早い半分", "遅い1割"]
    tm = [M["all_time_s"], M["earlier_time_s"], M["slowest_time_s"]]; rs = [M["all_rest_s"], M["earlier_rest_s"], M["slowest_rest_s"]]
    pc = [M["all_pct"][0], M["earlier_half_pct"][0], M["slowest_tenth_pct"][0]]; yy = [2, 1, 0]
    ax.barh(yy, np.array(tm) - rs, color=GREEN, height=0.55, label="流れていた時間")
    ax.barh(yy, rs, left=np.array(tm) - rs, height=0.55, label="岸で止まっていた時間", **hatch)
    for a, t_, p in zip(yy, tm, pc):
        ax.text(t_ + 8, a, f"平均{show(t_, 1)}秒\n止まりは{show(p)}%", va="center", fontsize=10)
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=11); ax.set_xlim(0, 720); ax.set_xlabel("100m先に着くまでの時間の平均（秒）")
    ax.set_title("遅い1割の葉では、時間の約4割が止まっていた時間"); ax.set_ylim(-0.5, 3.0)
    ax.legend(frameon=False, fontsize=10, loc="upper right", ncol=2)
    save(fig, "a3771_time_parts.png", SRC + "。でたらめな所から放した20,000枚", y=-0.07)
    # ---- 図2：着いた順の10等分 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); x = np.arange(1, 11); v = [r["rest_share_pct"] for r in out["tenths"]]
    ax.bar(x, v, width=0.7, label="止まっていた時間の割合", **hatch)
    for a, b in zip(x, v):
        ax.text(a, b + 0.8, show(b), ha="center", fontsize=9.5)
    ax.axhline(M["all_pct"][0], color=GREEN, lw=1.6, label=f"全部の葉（{show(M['all_pct'][0])}%）")
    ax.set_xticks(x); ax.set_xticklabels(["早い\n1割"] + [str(k) for k in range(2, 10)] + ["遅い\n1割"]); ax.set_ylim(0, 46)
    ax.set_xlabel("100m先に着いた順の10等分"); ax.set_ylabel("着くまでの時間のうち、止まっていた割合（%）")
    ax.set_title("止まっていた時間は、着くのが遅い側にかたまる"); ax.legend(frameon=False, fontsize=10, loc="upper left")
    save(fig, "a3771_tenths.png", SRC + "。1つの組は2,000枚", y=-0.07)
    # ---- 図3：決まりを1つ変える ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True); yy = np.arange(len(cases))[::-1]
    for ax, k, tt in zip(axes, ("all_100m_pct", "slowest_tenth_100m_pct"), ("全部の葉", "遅い1割の葉")):
        v = [c[k] for c in cases]; ax.barh(yy, v, height=0.6, label="止まっていた時間の割合", **hatch)
        for a, b in zip(yy, v):
            ax.text(b + 0.8, a, show(b), va="center", fontsize=9.5, color=INK)
        ax.set_xlim(0, 66); ax.set_title(tt, fontsize=12); ax.set_xlabel("止まっていた時間の割合（%）")
    axes[0].set_yticks(yy); axes[0].set_yticklabels([c["case"] for c in cases], fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.08), fontsize=10)
    fig.suptitle("置いた決まりを1つ変えたときの、100m先までの割合", y=1.0, fontsize=13)
    save(fig, "a3771_rules.png", SRC, y=-0.1)


def main():
    t0 = time.time()
    f = field(); got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    d = f["random"]; T, R, C = d["time"][2], d["rest"][2], d["caught"][2]; y = starts("random")
    m = late(T); e = early(T)
    out["main_100m"] = {
        "all_pct": share(T, R, every), "slowest_tenth_pct": share(T, R, late), "earlier_half_pct": share(T, R, early),
        "rest_carried_by_slowest_tenth_pct": band(lambda s: 100 * R[s][late(T[s])].sum() / R[s].sum(), LEAVES),
        "line_s": float(q_inv(T, 0.9)), "slowest_tenth_leaves": int(m.sum()), "earlier_half_leaves": int(e.sum()),
        "all_time_s": T.mean(), "all_rest_s": R.mean(), "slowest_time_s": T[m].mean(), "slowest_rest_s": R[m].mean(),
        "others_time_s": T[~m].mean(), "others_rest_s": R[~m].mean(), "others_pct": 100 * R[~m].sum() / T[~m].sum(),
        "earlier_time_s": T[e].mean(), "earlier_rest_s": R[e].mean(),
        "caught_all_pct": 100 * C.mean(), "caught_slowest_pct": 100 * C[m].mean(), "caught_earlier_half_pct": 100 * C[e].mean(),
        "calc_all_pct": [100 * r["rest"] / r["time"] for r in by_length("random", MARKS)]}

    # ---- 選び方の分：止まった時間を除いた「流れていた時間」が長い1割を選ぶ ----
    mv = T - R; g = late(mv)
    out["picked_by_moving_time"] = {"leaves": int(g.sum()), "rest_share_pct": band(
        lambda s: 100 * R[s][late(mv[s])].sum() / T[s][late(mv[s])].sum(), LEAVES),
        "moving_s": mv[g].mean(), "rest_s": R[g].mean(), "also_in_slowest_tenth_pct": 100 * (g & m).sum() / g.sum()}
    out["moving_time_s"] = {"slowest_tenth": mv[m].mean(), "others": mv[~m].mean()}

    # ---- 着いた順の10等分 ----
    order = np.argsort(T, kind="stable").reshape(10, -1)
    out["tenths"] = [{"tenth": k + 1, "time_s": T[o].mean(), "rest_s": R[o].mean(), "rest_share_pct": 100 * R[o].sum() / T[o].sum(),
                      "caught_pct": 100 * C[o].mean()} for k, o in enumerate(order)]
    # ---- 放した所 ----
    fb = 2 - np.abs(y); out["by_release"] = []
    for lo in (0.0, 0.5, 1.0, 1.5):
        z = (fb >= lo) & (fb < lo + 0.5)
        out["by_release"].append({"from_bank_m": f"{lo:g}〜{lo + 0.5:g}", "all_leaves_pct": 100 * z.mean(),
                                  "slowest_tenth_leaves_pct": 100 * z[m].mean(), "rest_share_pct": 100 * R[z].sum() / T[z].sum()})
    # ---- 長さ ----
    out["by_length"] = []
    for i, L in enumerate(MARKS):
        a, b = share(d["time"][i], d["rest"][i], every), share(d["time"][i], d["rest"][i], late)
        out["by_length"].append({"m": L, "all_pct": a[0], "all_low": a[1], "all_high": a[2], "slowest_tenth_pct": b[0],
                                 "slowest_tenth_low": b[1], "slowest_tenth_high": b[2], "calc_all_pct": out["main_100m"]["calc_all_pct"][i]})
    # ---- 遅い側の取り方 ----
    out["cut"] = [{"slowest_pct": p, "rest_share_pct": 100 * R[z].sum() / T[z].sum()} for p in (1, 5, 10, 20, 50) for z in [T >= q_inv(T, 1 - p / 100)]]

    cases = [flat("主な場", d)] + [flat(k, leaves(**kw)) for k, kw in RULES]
    remake = [flat(f"作り直し{i}", leaves(376500 + i)) for i in range(1, 6)]
    steps = [flat(f"刻み{s}秒", leaves(dt=s)) for s in STEPS]
    out["cases"], out["remake"], out["steps"] = cases, remake, steps
    out["remake_range"] = {k: [min(r[k] for r in remake), max(r[k] for r in remake)] for k in remake[0] if k != "case"}

    with open(RES / "a3771_main.json", "w", encoding="utf-8") as fp:
        json.dump(clean(out), fp, ensure_ascii=False, indent=1)
    write_csv(RES / "cases.csv", cases + remake + steps)
    write_csv(RES / "tenths.csv", out["tenths"]); write_csv(RES / "by_length.csv", out["by_length"])
    write_csv(DATA / "leaves_100m.csv", [{"leaf": j + 1, "release_from_center_m": float(y[j]), "time_s": float(T[j]),
              "rest_s": float(R[j]), "slowest_tenth": int(m[j])} for j in range(LEAVES)])

    draw(clean(out))
    print("秒", round(time.time() - t0, 1), "確かめの値", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
