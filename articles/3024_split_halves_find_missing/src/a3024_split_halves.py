"""記事3024：100年分を前半と後半に切って別々に照らすと、輪の抜けにどれだけ気づき、抜けのない木をどれだけ間違えるか"""
import csv, json
from common import *

SRC = "作成者が置いた架空の場（乱数の種 3021）"
REMAKE = (302101, 302102, 302103)      # 場を作り直す確かめの種


def r4(v):
    return round_half_up(v, 4)


def band(x, k=100):
    """平均・幅の下・幅の上（k=100 なら%）"""
    return [r4(v) for v in mean_band(np.asarray(x, dtype=float) * k)]


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)


def check(f):
    got = rounded(field_check(f))
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


STRONG = .6                    # この場面の共有の強さ
GROUPS = ((2, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, 60), (61, 70), (71, 80), (81, 90), (91, 99))


def drop(x, k):
    """k 番目（1から）の輪が抜けた並び。k は1つの数か、回ごとの数"""
    k = np.broadcast_to(k, len(x)); i = np.arange(x.shape[1] - 1)[None, :]
    return np.take_along_axis(x, i + (i >= (k - 1)[:, None]), 1)


def two(z, a, ref):
    """手元の輪を前の a 本と残りに切り、別々にいちばん高い位置を選ぶ。返り値：前の位置、後ろの位置、2つの間にあいた年数"""
    p, q = corr_all(z[:, :a], ref).argmax(1), corr_all(z[:, a:], ref).argmax(1)
    return p, q, q - p - a


def rates(d):
    return {"not_joined": band(d != 0), "one_year_gap": band(d == 1), "joined": band(d == 0), "other_gap": band((d != 0) & (d != 1))}


def setting(f, share, n, where, only_main=False):
    ref = f["g"][:, :BASE]; x, s = tree(f, n, share); h = n // 2; w = np.minimum(where * n // 100, n - 1)
    p, q, d0 = two(x, h, ref); any_ = two(drop(x, w), h, ref)
    out = {"no_missing": rates(d0), "missing_anywhere": rates(any_[2])}
    if only_main:
        return out
    out["no_missing"] |= {"front_right": band(p == s), "back_right": band(q == s + h), "both_right": band((p == s) & (q == s + h))}
    out["missing_just_after_cut"] = rates(two(drop(x, h + 1), h, ref)[2]); out["missing_middle_of_front"] = rates(two(drop(x, h // 2), h, ref)[2])
    return out, s, w, d0, any_


def main():
    f = make_field(); out = {"field_check": check(f)}; where = np.random.default_rng([3024, 0]).integers(2, 100, RUNS)      # 2〜99番目
    r, s, w, d0, (p, q, d) = setting(f, STRONG, 100, where); out["main"] = r; rows = []
    for lo, hi in GROUPS + ((41, 60),):
        m = (w >= lo) & (w <= hi); a, b, c = band(d[m] == 1), band(d[m] != 0), band(d[m] == 0)
        rows.append({"missing_from": lo, "missing_to": hi, "trees": int(m.sum()), "one_year_gap_pct": a[0], "one_lo": a[1], "one_hi": a[2], "not_joined_pct": b[0], "not_lo": b[1], "not_hi": b[2], "joined_pct": c[0],
                     "front_on_after_side_pct": r4((p[m] == s[m] + 1).mean() * 100), "front_on_before_side_pct": r4((p[m] == s[m]).mean() * 100),
                     "back_on_before_side_pct": r4((q[m] == s[m] + 50).mean() * 100), "back_on_after_side_pct": r4((q[m] == s[m] + 51).mean() * 100)})
    write(RES / "by_missing_place.csv", rows)
    o = (d != 0) & (d != 1); j = d == 0; fr, bk = (p == s) | (p == s + 1), (q == s + 50) | (q == s + 51)
    out["inside_missing_anywhere"] = {"other_gap_runs": int(o.sum()), "other_gap_one_side_in_wrong_place_pct": band((~(fr & bk))[o]), "joined_runs": int(j.sum()),
                                      "joined_both_after_side_pct": band(((p == s + 1) & (q == s + 51))[j]), "joined_both_before_side_pct": band(((p == s) & (q == s + 50))[j])}
    out["gap_abs_median_when_other"] = int(q_inv(np.abs(d[o]), .5))
    out["other_settings"] = {k: setting(f, sh, n, where)[0] for k, sh, n in (("share0.4_100years", .4, 100), ("share0.5_100years", .5, 100), ("share0.4_160years", .4, 160))}
    out["remake"] = {}
    for sd in REMAKE:
        g = make_field(sd); v = setting(g, STRONG, 100, np.random.default_rng([sd + 4, 0]).integers(2, 100, RUNS), True)
        out["remake"][str(sd)] = {"notice": v["missing_anywhere"]["not_joined"][0], "mistake": v["no_missing"]["not_joined"][0], "notice_one_year": v["missing_anywhere"]["one_year_gap"][0], "mistake_one_year": v["no_missing"]["one_year_gap"][0]}
    (RES / "a3024_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    src = SRC + "。共有の強さ0.6、100年分、10,000回"

    # 図1：何年あいたか
    names = ["−4年以下", "−3", "−2", "−1", "0", "+1", "+2", "+3", "+4年以上"]
    def bins(v):
        t = np.clip(v, -4, 4) + 4; return np.bincount(t, minlength=9)
    a, b = bins(d), bins(d0); write(DATA / "gap_years.csv", [{"gap": names[i], "missing_runs": int(a[i]), "no_missing_runs": int(b[i])} for i in range(9)])
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.7), sharey=True)
    for ax, v, col, t in ((axs[0], a, BLUE, "輪が1つ抜けた木（2〜99番目のどこか）"), (axs[1], b, ORANGE, "抜けのない木")):
        for i in range(9):
            ax.bar(i, v[i] / 100, color="white" if i == 4 else col, edgecolor=INK if i == 4 else col, width=.7, label={3: "「抜けあり」と見た分", 4: "すき間なくつながって見えた分"}.get(i)); ax.text(i, v[i] / 100 + 1.2, f"{v[i] / 100:.2f}", ha="center", fontsize=9)
        ax.set(xticks=range(9), xticklabels=names, ylim=(0, 104), title=t, xlabel="前半と後半の間にあいた年数"); ax.tick_params(axis="x", labelsize=8.5); ax.legend(frameon=False, loc="upper left", fontsize=9)
    axs[0].set_ylabel("回の割合（%）"); fig.tight_layout(); save(fig, "a3024_gap_years.png", src)

    # 図2：抜けた所ごと
    g = rows[:len(GROUPS)]; i = np.arange(len(g)); fig, ax = plt.subplots(figsize=(9.2, 5)); one, no = np.array([r_["one_year_gap_pct"] for r_ in g]), np.array([r_["not_joined_pct"] for r_ in g])
    ax.bar(i, one, color=BLUE, width=.7, label="ちょうど1年あく"); ax.bar(i, no - one, bottom=one, color=BLUE, width=.7, hatch="//", edgecolor="white", label="つながらないが、1年ではない")
    for k in i:
        ax.text(k, no[k] + 1.5, f"{no[k]:.1f}", ha="center", fontsize=10)
    m0 = r["no_missing"]["not_joined"][0]; ax.axhline(m0, color=ORANGE, lw=2, label=f"抜けのない木を「抜けあり」と間違える割合（{m0:.2f}%）"); ax.axvline(4.5, color=INK, ls=":", lw=1.2); ax.text(4.55, 114, "切り目", fontsize=10, va="center")
    ax.set(xticks=i, xticklabels=[f"{r_['missing_from']}〜{r_['missing_to']}" for r_ in g], ylim=(0, 119), yticks=range(0, 101, 20), xlabel="抜けた輪（100年分の何番目か）", ylabel="回の割合（%）", title="気づきやすいのは切り目の近くの抜けで、端の抜けはつながって見える")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3, frameon=False, fontsize=9); save(fig, "a3024_by_missing_place.png", src, y=-.08)

    # 図3：決め方と抜けの置き方・共有の強さ
    sets = [("0.6・100年\n（主な場）", r)] + [(t, out["other_settings"][k]) for t, k in (("0.5・100年", "share0.5_100years"), ("0.4・100年", "share0.4_100years"), ("0.4・160年", "share0.4_160years"))]
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True)
    for ax, key, t in ((axs[0], "not_joined", "「つながらない」を抜けありと見る"), (axs[1], "one_year_gap", "「ちょうど1年あく」だけを抜けありと見る")):
        for w_, tree_, col, ha, lb in ((-.27, "missing_anywhere", BLUE, None, "抜けのある木（2〜99番目のどこか）"), (0, "missing_just_after_cut", BLUE, "//", "抜けのある木（切り目のすぐ後ろ）"), (.27, "no_missing", ORANGE, None, "抜けのない木を間違えた分")):
            for k, (_, v) in enumerate(sets):
                y = v[tree_][key]; ax.bar(k + w_, y[0], width=.25, color=col, hatch=ha, edgecolor="white", label=lb if k == 0 else None); ax.plot([k + w_] * 2, y[1:], color=INK, lw=1); ax.text(k + w_, y[0] + 2, f"{y[0]:.2f}", ha="center", fontsize=8)
        ax.set(xticks=range(4), xticklabels=[v[0] for v in sets], ylim=(0, 108), title=t, xlabel="共有の強さ・照らす年数")
    axs[0].set_ylabel("回の割合（%）"); fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, -.05), ncol=3, frameon=False, fontsize=9.5); fig.tight_layout(); save(fig, "a3024_rules_and_strength.png", SRC + "。10,000回", y=-.06)


if __name__ == "__main__":
    main()
