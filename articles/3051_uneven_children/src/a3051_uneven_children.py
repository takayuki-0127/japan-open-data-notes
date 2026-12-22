"""3051 子の数に大きな偏りがあると、全員に共通の先祖が現れる代と、全員の先祖になる人の割合はどう動くか（先祖の数）

上の代の1人ずつに選ばれやすさ（平均1、右に長い形）を代ごとに置き、それに比例して親を選ぶ。
全員に共通の先祖が初めて現れる代、分かれ切る代、そのときの全員の先祖の割合を1,000回数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (trace_all, parents, mean_band, q_inv, rounded, round_half_up, field_check, save, FIELD_EXPECTED, FIELD_SEED,
                    DATA, RES, GREEN, GRAY, LIGHT, INK)

NO = 3051
SRC = "出典：作成者が置いた架空のデータ（記事3051）。"
SHAPES = (5., 2., 1., .5, .2)                                  # 選ばれやすさの形の値（小さいほど偏る）。主は0.5
REMAKE = (304501, 304502, 304503, 304504, 304505)              # 場を作り直すときの種（親も選ばれやすさも引き直す）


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
    return [float(q_inv(v, .1)), float(q_inv(v, .9)), float(v.min()), float(v.max())]


def uneven(n, k, seed=FIELD_SEED, extra=NO):
    return trace_all(n, seed, how="skew", x=k, extra=extra)


def formula(k=None):
    """全員の先祖の割合%の式（人数が多いときの近似）。k は選ばれやすさの形の値、None は偏りなし"""
    y = .5
    for _ in range(5000):
        y = 1 - np.exp(-2 * y) if k is None else 1 - (1 + 2 * y / k) ** -k
    return float(100 * y)


def children(k=None):
    """1代前の1,000人それぞれの子の数［回×人］"""
    P = parents(1, 1000, 1000) if k is None else parents(1, 1000, 1000, how="skew", x=k, extra=NO)
    return np.stack([np.bincount(p.ravel(), minlength=1000) for p in P])


def summary(r, base=None):
    s = {"first": mean_band(r["first"]), "first_swing": swing(r["first"]), "split": mean_band(r["split"]), "at_split_pct": mean_band(r["at_split"]), "at_split_swing": swing(r["at_split"])}
    if base is not None:
        s |= {"first_diff": mean_band(r["first"] - base["first"]), "split_diff": mean_band(r["split"] - base["split"]), "at_split_diff": mean_band(r["at_split"] - base["at_split"]),
              "runs_earlier_pct": float(100 * (r["first"] < base["first"]).mean()), "runs_same_pct": float(100 * (r["first"] == base["first"]).mean())}
    return s


def spread(c):
    """子の数の偏り：多い順の上の100人が占める割合%、子が0人の人の割合%、いちばん多い人の子の数"""
    s = -np.sort(-c, 1)
    return {"top100_share_pct": mean_band(100 * s[:, :100].sum(1) / 2000), "no_child_pct": mean_band(100 * (c == 0).mean(1)), "most": mean_band(s[:, 0])}


def draw(out):
    """図3枚。数字は全部 out（results の json と同じ中身）から取る"""
    L = next(c for c in out["uneven"] if c["shape"] == .5)
    # ---- 図1：現れる代と、全員の先祖の割合 ----
    S = [out["even"]] + [c for c in out["uneven"] if c["shape"] in (2., 1., .5)]; names = ["なし", "小", "中", "大"]; fig, axs = plt.subplots(1, 2, figsize=(10, 4.5)); fig.subplots_adjust(wspace=.25)
    ax = axs[0]; ax.plot(range(4), [c["first"][0] for c in S], color=GREEN, marker="o", ms=8)
    for i, c in enumerate(S):
        ax.plot([i, i], c["first"][1:], color=INK, lw=1.6, zorder=3); ax.text(i + .08, c["first"][0] + .13, num(c["first"][0], 2), fontsize=10)
    ax.set_ylim(8, 11.4); ax.set_ylabel("何代前か（1,000回の平均）"); ax.set_title("全員に共通の先祖が初めて現れる代", fontsize=12)
    ax = axs[1]
    for i, c in enumerate(S):
        ax.bar(i, c["at_split_pct"][0], width=.6, **(dict(color="white", edgecolor=GREEN, hatch="//") if i == 0 else dict(color=GREEN)), label={0: "偏りなし（比べる場）", 1: "偏りあり"}.get(i)); ax.text(i, c["at_split_pct"][0] + 2.5, num(c["at_split_pct"][0], 1) + "%", ha="center", fontsize=10)
    ax.plot(range(4), [c["formula_pct"] for c in S], ls="none", marker="D", color=GRAY, mec=INK, ms=6, label="式の値"); ax.set_ylim(0, 105); ax.set_ylabel("1代1,000人のうちの割合（%）"); ax.set_title("分かれ切ったときの、全員の先祖の割合", fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    for ax in axs:
        ax.set_xticks(range(4)); ax.set_xticklabels(names); ax.set_xlim(-.5, 3.6); ax.set_xlabel("子の数の偏り")
    fig.suptitle("この場では、偏るほど現れるのは早まり、全員の先祖になる人は減る", fontsize=13, y=1.02)
    save(fig, "a3051_first_and_share.png", SRC + "1,000人。左の縦軸は8代から始めている。左の細い縦線は95%の幅", y=-.05)

    # ---- 図2：2つの代を並べる ----
    S = [out["even"]] + out["uneven"]; fig, ax = plt.subplots(figsize=(8.2, 4.7)); x = range(6)
    for k, mf, nm, dy in (("split", "white", "分かれ切る代", .9), ("first", GREEN, "全員に共通の先祖が初めて現れる代", .9)):
        ax.plot(x, [c[k][0] for c in S], color=GREEN, marker="o", mfc=mf, ms=8, label=nm)
        for i, c in enumerate(S):
            ax.plot([i, i], c[k][1:], color=INK, lw=1.6, zorder=3); ax.text(i, c[k][0] + dy, num(c[k][0], 1), ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(["なし", "形5\n（小より弱い）", "形2\n（小）", "形1\n（中）", "形0.5\n（大）", "形0.2\n（大より強い）"], fontsize=10); ax.set_ylim(0, 29); ax.set_xlabel("子の数の偏り（右ほど偏る）"); ax.set_ylabel("何代前か（1,000回の平均）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left", ncol=2)
    ax.set_title("現れる代は早まり続けるが、分かれ切る代は早まり続けない")
    save(fig, "a3051_two_generations.png", SRC + "1,000人。「形」は選ばれやすさの形の値", y=-.04)

    # ---- 図3：置いた偏りの大きさ（子の数ごとの人の割合） ----
    fig, axs = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True); fig.subplots_adjust(hspace=.32)
    for ax, k, nm, c in ((axs[0], "even", "偏りなし", out["even"]), (axs[1], "large", "偏り大", L)):
        for j, v in enumerate(out["children_count_pct"][k]):
            ax.bar(j, v, width=.7, edgecolor=INK, lw=.8, **(dict(color=LIGHT, hatch="//", label="子が0人") if j == 0 else dict(color="white", label="子が1人以上" if j == 1 else None))); ax.text(j, v + 1.2, num(v, 1), ha="center", fontsize=9.5)
        ax.set_ylim(0, 54); ax.set_ylabel("人の割合（%）"); ax.set_title(f"{nm}（子の多い順に上の100人が、のべ2,000人分の親の{num(c['top100_share_pct'][0], 1)}%）", fontsize=11.5)
    axs[0].legend(frameon=False, fontsize=9.5, loc="upper right"); axs[1].set_xticks(range(9)); axs[1].set_xticklabels([str(j) for j in range(8)] + ["8以上"]); axs[1].set_xlabel("子の数（人）")
    fig.suptitle("置いた偏りの大きさ：1代前の1,000人の、子の数", fontsize=13, y=.99)
    save(fig, "a3051_children_count.png", SRC + "1代1,000人・1,000回。どちらの場も1人あたりの子の数は平均2人")


def main():
    raw = field_check(); got = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}}
    B = trace_all(); c0 = children(); out["even"] = {**summary(B), "formula_pct": formula(), **spread(c0)}; out["uneven"] = []; keep = {}
    for k in SHAPES:
        r = uneven(1000, k); c = children(k); out["uneven"].append({"shape": k, **summary(r, B), "formula_pct": formula(k), **spread(c)})
        if k == .5:
            keep = r; c5 = c
    hist = lambda c: [float(100 * (c == j).mean()) for j in range(8)] + [float(100 * (c >= 8).mean())]
    out["children_count_pct"] = {"even": hist(c0), "large": hist(c5)}
    a, b = trace_all(200), uneven(200, .5); out["n200"] = {"even": summary(a), "large": summary(b, a)}
    out["remake"] = []
    for s in REMAKE:
        a, b = trace_all(1000, s), uneven(1000, .5, s, s); t = summary(b, a)
        out["remake"].append({"seed": s, "first_even": float(a["first"].mean()), "first_large": float(b["first"].mean()), **flat("first_diff", t["first_diff"]), **flat("at_split_diff", t["at_split_diff"]), **flat("split_diff", t["split_diff"])})
    L = next(c for c in out["uneven"] if c["shape"] == .5)
    out["remake_range"] = {k: {"low": min(v), "high": max(v), "main": L[k][0], "main_inside": min(v) <= L[k][0] <= max(v)} for k, v in ((k, [r[k] for r in out["remake"]]) for k in ("first_diff", "at_split_diff", "split_diff"))}

    (RES / "a3051_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_shape.csv", [{"shape": c.get("shape", "even"), **flat("first", c["first"]), **flat("split", c["split"]), **flat("at_split_pct", c["at_split_pct"]), "formula_pct": c["formula_pct"], "top100_share_pct": c["top100_share_pct"][0],
                                      "no_child_pct": c["no_child_pct"][0], "most": c["most"][0]} for c in [out["even"]] + out["uneven"]])
    write_csv(RES / "remake.csv", out["remake"])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "first_even": int(B["first"][i]), "first_large": int(keep["first"][i]), "split_even": int(B["split"][i]), "split_large": int(keep["split"][i]),
                                     "at_split_pct_even": float(B["at_split"][i]), "at_split_pct_large": float(keep["at_split"][i])} for i in range(len(B["first"]))])
    write_csv(DATA / "children_count.csv", [{"children": f"{j}" if j < 8 else "8以上", "even_pct": out["children_count_pct"]["even"][j], "large_pct": out["children_count_pct"]["large"][j]} for j in range(9)])
    draw(out)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
