"""3111 余りの平均がほぼ同じ2つの決め方で、段落ごとのいちばんひどい行の余りは平均何字違うか（行の折り返し）

段落ごとに、最後の行を除いた余りの最大を取り、2つの決め方の差を段落で対にする。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, wrap_front, wrap_whole, lines_of, body, loose, room_sum, ratio_band, gap_band, mean_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, SHORT, WIDTH, DATA, RES, ORANGE, BLUE, INK)

NO = 3111
REMAKE = (310501, 310502, 310503, 310504, 310505)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の段落2万本"


def show(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def pct(t):
    """割合の［値, 下, 上］を%にする"""
    return [100 * float(z) for z in t]


def span(rows):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [min(rows), max(rows)]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3105）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def write_json(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)


def worst(T):
    """段落ごとの、最後の行を除いた余りの最大"""
    return np.where(body(T), T["room"], -1).max(1)


def compare(L, w=WIDTH, tie="front"):
    a, b = lines_of(L, wrap_front(L, w), w), lines_of(L, wrap_whole(L, w, tie=tie), w); x, y = worst(a), worst(b)
    return {"front": list(mean_band(x)), "whole": list(mean_band(y)), "gap": list(mean_band(x - y)),
            "whole_smaller_pct": pct(mean_band(y < x)), "same_pct": pct(mean_band(y == x)), "whole_larger_pct": pct(mean_band(y > x)),
            "mean_room_front": list(ratio_band(*room_sum(a))), "mean_room_whole": list(ratio_band(*room_sum(b))), "mean_room_gap": list(gap_band(*room_sum(b), *room_sum(a))),
            "over10_front_pct": pct(mean_band(x >= 10)), "over10_whole_pct": pct(mean_band(y >= 10)), "over13_whole_pct": pct(mean_band(y >= 13)),
            "loose_front_pct": pct(ratio_band(*loose(a, w))), "loose_whole_pct": pct(ratio_band(*loose(b, w))),
            "max_front": int(x.max()), "max_whole": int(y.max()), "lines": float(a["m"].mean())}, x, y


def main():
    out = {"field_check": check_field()}; L, _ = make_field()
    out["main"], x, y = compare(L)
    share = [{"worst_room": i, "front_pct": float(100 * np.mean(x == i)), "whole_pct": float(100 * np.mean(y == i))} for i in range(4, 15)]
    d = x - y; diff = [{"front_minus_whole": int(i), "paragraphs_pct": float(100 * np.mean(d == i))} for i in range(int(d.min()), int(d.max()) + 1)]
    out["worst_share"] = share; out["diff_share"] = diff
    cases = {"幅30（主な場）": out["main"]}
    for w in (20, 40, 60):
        cases[f"幅{w}"] = compare(L, w)[0]
    for nm, k in (("短い語が多い", dict(share=SHORT)), ("1本40語", dict(words=40)), ("1本160語", dict(words=160))):
        cases[nm] = compare(make_field(**k)[0])[0]
    cases["同点を逆に決める"] = compare(L, tie="back")[0]
    out["cases"] = cases
    re = [compare(make_field(s)[0])[0] for s in REMAKE]
    out["remake"] = {k: span([r[k][0] for r in re]) for k in ("front", "whole", "gap", "whole_larger_pct")}
    write_json(out)
    write_csv(RES / "cases.csv", [{"case": n, **{k2: v2 for k in ("front", "whole", "gap", "mean_room_gap") for k2, v2 in flat(k, c[k]).items()},
                                   "whole_smaller_pct": c["whole_smaller_pct"][0], "same_pct": c["same_pct"][0], "whole_larger_pct": c["whole_larger_pct"][0]} for n, c in cases.items()])
    write_csv(DATA / "worst_share.csv", share); write_csv(DATA / "diff_share.csv", diff)
    M = out["main"]

    # ---- 図1：平均といちばんひどい行 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1, 2.1]}); ax = axes[0]
    for d0, c, lb, a, b in ((-.2, ORANGE, "前から詰める", "mean_room_front", "front"), (.2, BLUE, "段落全体で決める", "mean_room_whole", "whole")):
        v = [M[a], M[b]]; ax.bar(np.arange(2) + d0, [z[0] for z in v], .4, color=c, label=lb)
        ax.errorbar(np.arange(2) + d0, [z[0] for z in v], yerr=[[z[0] - z[1] for z in v], [z[2] - z[0] for z in v]], fmt="none", ecolor=INK, elinewidth=1)
        for i, z in enumerate(v):
            ax.text(i + d0, z[2] + .15, show(z[0]), ha="center", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["余りの平均", "いちばんひどい\n行の余りの平均"]); ax.set_ylabel("字"); ax.set_ylim(0, 12.5); ax.set_title("平均で見る", fontsize=12)
    ax = axes[1]; k = np.array([s["worst_room"] for s in share])
    ax.bar(k - .2, [s["front_pct"] for s in share], .4, color=ORANGE, label="前から詰める"); ax.bar(k + .2, [s["whole_pct"] for s in share], .4, color=BLUE, label="段落全体で決める")
    ax.axvline(12.5, color=INK, ls=":", lw=1); ax.text(12.6, 21, "前からは12字まで\n（作りどおり）\n全体では13字以上も\n" + show(M["over13_whole_pct"][0]) + "%の段落に出る", fontsize=8.5)
    ax.set_xticks(k); ax.set_xlabel("段落でいちばんひどい行の余り（字）"); ax.set_ylabel("段落の割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("段落ごとの分かれ方", fontsize=12); ax.set_xlim(3.4, 15.6)
    fig.suptitle("余りの平均はほぼ同じでも、いちばんひどい行は違う（幅30字）", y=1.02, fontsize=13)
    save(fig, "a3111_mean_and_worst.png", SRC + "。最後の行は除く")

    # ---- 図2：段落ごとの差 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.2)); i = [r["front_minus_whole"] for r in diff]; v = [r["paragraphs_pct"] for r in diff]
    ax.bar(i, v, .7, color="white", edgecolor=INK, label="段落の割合")
    for p, z in zip(i, v):
        if z > 0:
            ax.text(p, z + .7, show(z, 1) if z >= .05 else show(z, 3), ha="center", fontsize=8.5, zorder=5, bbox=dict(fc="white", ec="none", pad=.6))
    ax.axvline(M["gap"][0], color=INK, ls="--", lw=1.2, label=f"平均の差{show(M['gap'][0], 3)}字"); ax.set_xticks(i)
    ax.set_xlabel("いちばんひどい行の余りの差（前から−全体で、字）。負は全体での方がひどい段落"); ax.set_ylabel("段落の割合（%）"); ax.set_ylim(0, 48); ax.legend(frameon=False, fontsize=9.5)
    ax.set_title("平均で約1字の差でも、4割の段落では差が0字")
    save(fig, "a3111_diff_by_paragraph.png", SRC)

    # ---- 図3：置き方を変える ----
    pick = ["幅20", "幅30（主な場）", "幅40", "幅60", "短い語が多い", "1本40語", "1本160語"]
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); q = np.arange(len(pick))
    for d0, k, c, lb in ((-.19, "front", ORANGE, "前から詰める"), (.19, "whole", BLUE, "段落全体で決める")):
        v = [cases[n][k] for n in pick]; ax.barh(q + d0, [z[0] for z in v], .37, color=c, label=lb)
        ax.errorbar([z[0] for z in v], q + d0, xerr=[[z[0] - z[1] for z in v], [z[2] - z[0] for z in v]], fmt="none", ecolor=INK, elinewidth=1)
        for j, z in enumerate(v):
            ax.text(z[2] + .12, j + d0, show(z[0]), va="center", fontsize=9)
    for j, n in enumerate(pick):
        ax.text(13.3, j, "差" + show(cases[n]["gap"][0], 3) + "字", va="center", fontsize=9.5)
    ax.set_yticks(q); ax.set_yticklabels(pick); ax.invert_yaxis(); ax.set_xlim(0, 15.5); ax.set_xticks(range(0, 13, 2)); ax.set_xlabel("いちばんひどい行の余りの平均（字）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.45, -.13), ncol=2); ax.set_title("置き方を変えたときの、いちばんひどい行の余り")
    save(fig, "a3111_other_cases.png", SRC, y=-.06)


if __name__ == "__main__":
    main()
