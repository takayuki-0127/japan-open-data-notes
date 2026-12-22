"""3052 親子のつながりの記録が9割ずつ残るとき、8代前の先祖のうち記録でたどれる人は、枝ごとに掛けた43%より何ポイント多いか（先祖の数）

子と親1人のつながり1本ごとに、別々に9割で記録が残ると置く。いまの10人から残った記録だけをたどり、
行き着ける先祖の割合を1,000回数えて、残る割合を代の数だけ掛けた値と比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (trace_focus, count_ancestors, mean_band, boot_band, q_inv, rounded, round_half_up, field_check, save, FIELD_EXPECTED, FIELD_SEED,
                    DATA, RES, PURPLE, GRAY, INK)

NO = 3052
SRC = "出典：作成者が置いた架空のデータ（記事3052）。"
KEEP, GEN, LAST = .9, 8, 12                                    # 記録が残る割合、主に見る代、確かめる代
REMAKE = (304501, 304502, 304503, 304504, 304505)              # 場を作り直すときの種（親も記録も引き直す）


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


def pct(x, y):
    return 100 * x / y


def trace(n=1000, q=KEEP, gens=GEN, seed=FIELD_SEED, rec=NO, **kw):
    """代ごとに (代, 先祖の数, 記録でたどれる先祖の数)。どちらも10人の平均［回］"""
    return [(t, count_ancestors(C).mean(1), count_ancestors(R).mean(1)) for t, C, R in trace_focus(n, gens, seed, q=q, rec_seed=rec, **kw)]


def row(t, a, r, q=KEEP):
    b = boot_band(pct, r, a); p = 100 * q ** t
    return {"generation": t, "ancestors": mean_band(a), "traced": mean_band(r), "traced_pct": b, "product_pct": p, "over_points": [v - p for v in b]}


def draw(out):
    """図3枚。数字は全部 out（results の json と同じ中身）から取る"""
    m = out["main"]
    # ---- 図1：代ごと ----
    G = out["by_generation"]; x = [c["generation"] for c in G]; fig, ax = plt.subplots(figsize=(8, 4.7))
    ax.plot(x, [c["traced_pct"][0] for c in G], color=PURPLE, marker="o", label="先祖のうち、記録でたどれる人（数えた値）"); ax.plot(x, [c["product_pct"] for c in G], color=GRAY, ls="--", marker="D", ms=5, label="枝1本が全部残る割合（0.9を代の数だけ掛けた値）")
    for c in G:
        ax.plot([c["generation"]] * 2, c["traced_pct"][1:], color=INK, lw=1.4, zorder=3)
    ax.axvline(8, color=INK, ls=":", lw=1); ax.text(8.12, m["traced_pct"][0] + 4, num(m["traced_pct"][0], 1) + "%", fontsize=10.5); ax.text(7.88, m["product_pct"] - 5.5, num(m["product_pct"], 1) + "%", fontsize=10.5, ha="right")
    ax.text(12, G[-1]["traced_pct"][0] + 3, num(G[-1]["traced_pct"][0], 1) + "%", ha="center", fontsize=10.5); ax.text(12, G[-1]["product_pct"] - 6, num(G[-1]["product_pct"], 1) + "%", ha="center", fontsize=10.5)
    ax.set_xticks(x); ax.set_ylim(0, 100); ax.set_xlabel("何代前か"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
    ax.set_title("5代前までは掛けた値とほぼ同じ、その先で離れていく")
    save(fig, "a3052_by_generation.png", SRC + "1,000人の場、記録が残る割合は9割（どの代も同じ）。細い縦線は95%の幅")

    # ---- 図2：出てくる回数ごと ----
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    for i, c in enumerate(out["by_times"]):
        b = c["traced_pct"]; ax.bar(i, b[0], color=PURPLE, width=.58, label="記録でたどれる人" if i == 0 else None); ax.plot([i, i], b[1:], color=INK, lw=1.6); ax.text(i, b[2] + 2, num(b[0], 1) + "%", ha="center", fontsize=10.5)
    ax.axhline(m["product_pct"], color=GRAY, ls="--", lw=1.8, label=f"枝1本が全部残る割合（{num(m['product_pct'], 1)}%）"); ax.set_xticks(range(3)); ax.set_xticklabels([f"{c['times']}\n（先祖の{num(c['share_of_ancestors_pct'], 1)}%）" for c in out["by_times"]])
    ax.set_ylim(0, 100); ax.set_xlabel("系図の8代前に、その人が出てくる回数"); ax.set_ylabel("記録でたどれる割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("1回だけ出てくる人では掛けた値と合い、2回以上の人では上回る")
    save(fig, "a3052_by_times.png", SRC + "1,000人の場の8代前、記録が残る割合は9割。細い縦線は95%の幅", y=-.05)

    # ---- 図3：人数と、残る割合 ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4)); fig.subplots_adjust(wspace=.25)
    for ax, rows, lab, xl, t in ((axs[0], out["by_size"], [f"{c['size']:,}人" for c in out["by_size"]], "集まりの人数", "人数を変える（残る割合は9割）"), (axs[1], out["by_keep"], [f"{c['keep_pct']:.0f}%" for c in out["by_keep"]], "1本の記録が残る割合", "残る割合を変える（1,000人）")):
        for i, c in enumerate(rows):
            b = c["traced_pct"]; ax.bar(i, b[0], color=PURPLE, width=.6, label="記録でたどれる人" if i == 0 else None); ax.plot([i, i], b[1:], color=INK, lw=1.6); ax.plot(i, c["product_pct"], "D", color=GRAY, mec=INK, ms=6.5, ls="none", label="掛けた値" if i == 0 else None)
            ax.text(i, max(b[2], c["product_pct"]) + 3, num(b[0], 1), ha="center", fontsize=10)
        ax.set_xticks(range(len(rows))); ax.set_xticklabels(lab); ax.set_ylim(0, 85); ax.set_xlabel(xl); ax.set_title(t, fontsize=12)
    axs[0].set_ylabel("8代前の先祖のうちの割合（%）"); axs[0].legend(frameon=False, fontsize=9.5, loc="upper right"); fig.suptitle("人数が少ないほど、掛けた値との差が大きい", fontsize=13, y=1.02)
    save(fig, "a3052_by_size_and_keep.png", SRC + "数字は記録でたどれる人の割合。細い縦線は95%の幅", y=-.05)


def main():
    raw = field_check(); got = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}}
    out["by_generation"] = []; Z = {}
    for t, C, R in trace_focus(1000, LAST, q=KEEP, rec_seed=NO):
        a, r = count_ancestors(C), count_ancestors(R); out["by_generation"].append(row(t, a.mean(1), r.mean(1)))
        if t == GEN:                                           # 出てくる回数ごとと、1人ごとの振れ
            Z["run"] = a.mean(1), r.mean(1); p = 100 * r / a; out["one_person_swing_pct"] = [float(v) for v in (q_inv(p, .1), q_inv(p, .9), p.min(), p.max())]; g = []
            for nm, m in (("1回", C == 1), ("2回", C == 2), ("3回以上", C >= 3)):
                g.append({"times": nm, "traced_pct": boot_band(pct, ((R > 0) & m).sum((1, 2)), m.sum((1, 2))), "share_of_ancestors_pct": float(100 * m.sum() / (C > 0).sum())})
            out["by_times"] = g
    out["main"] = out["by_generation"][GEN - 1]
    out["by_size"] = [{"size": n, **(out["main"] if n == 1000 else row(*trace(n)[-1]))} for n in (200, 500, 1000)]
    out["by_keep"] = [{"keep_pct": 100 * q, **(out["main"] if q == KEEP else row(*trace(q=q)[-1], q))} for q in (.5, .7, .8, .9, .95)]
    out["both_lost_together"] = row(*trace(whole=True)[-1])
    out["remake"] = []
    for s in REMAKE:
        w = row(*trace(seed=s, rec=s)[-1]); out["remake"].append({"seed": s, **flat("traced_pct", w["traced_pct"]), **flat("over_points", w["over_points"])})
    v = [r["over_points"] for r in out["remake"]]; m = out["main"]["over_points"][0]; out["remake_range"] = {"low": min(v), "high": max(v), "main": m, "main_inside": min(v) <= m <= max(v)}

    (RES / "a3052_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    line = lambda c: {"ancestors": c["ancestors"][0], "traced": c["traced"][0], **flat("traced_pct", c["traced_pct"]), "product_pct": c["product_pct"], **flat("over_points", c["over_points"])}
    write_csv(RES / "by_generation.csv", [{"generation": c["generation"], **line(c)} for c in out["by_generation"]])
    write_csv(RES / "by_size_and_keep.csv", [{"size": c["size"], "keep_pct": 90., **line(c)} for c in out["by_size"]] + [{"size": 1000, "keep_pct": c["keep_pct"], **line(c)} for c in out["by_keep"] if c["keep_pct"] != 90])
    write_csv(RES / "by_times.csv", [{"times": c["times"], **flat("traced_pct", c["traced_pct"]), "share_of_ancestors_pct": c["share_of_ancestors_pct"]} for c in out["by_times"]])
    write_csv(RES / "remake.csv", out["remake"])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "ancestors_gen8": float(x), "traced_gen8": float(y)} for i, (x, y) in enumerate(zip(*Z["run"]))])
    draw(out)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
