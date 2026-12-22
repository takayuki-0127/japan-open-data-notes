"""記事3021：照らす並びを30年から120年に延ばすと、400年の基準の上で正しい位置を選べる割合はどう上がるか"""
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


YEARS = tuple(range(30, 131, 10))
FINE = (101, 102, 103, 104, 105, 106)


def similar(z, phi):
    """前の年の値に似る並び。1年目はそのまま、あとは phi×前の年＋√(1−phi²)×新しい値（標準偏差は1のまま）"""
    o = np.empty(z.shape); o[:, 0] = z[:, 0]; k = np.sqrt(1 - phi ** 2)
    for i in range(1, z.shape[1]):
        o[:, i] = phi * o[:, i - 1] + k * z[:, i]
    return o


def one(f, n, share):
    """1つの年数・強さで、当たる割合、上位5か所に入る割合、外れた回に選んだ位置の離れ"""
    x, s = tree(f, n, share); c = corr_all(x, f["g"][:, :BASE]); p = c.argmax(1); r = np.arange(len(s)); m = c.shape[1]
    rank = (c > c[r, s][:, None]).sum(1) + 1; miss = p != s; d = np.abs(p - s)[miss]; hit = band(~miss)
    near = np.minimum(s, 10) + np.minimum(m - 1 - s, 10)          # 本当の位置の前後10年以内にある、ほかの位置の数
    row = {"share": share, "years": n, "places": m, "hit_pct": hit[0], "hit_lo": hit[1], "hit_hi": hit[2],
           "top5_pct": r4((rank <= 5).mean() * 100), "miss_runs": int(miss.sum())}
    if miss.sum():
        row |= {"miss_far_median_years": int(q_inv(d, .5)), "miss_within10_pct": r4((d <= 10).mean() * 100),
                "within10_if_any_place_pct": r4((near[miss] / (m - 1)).mean() * 100)}
    else:
        row |= {"miss_far_median_years": "", "miss_within10_pct": "", "within10_if_any_place_pct": ""}
    return row, c[0], int(s[0]), int(p[0]), d


def main():
    f = make_field(); out = {"field_check": check(f)}; rows, ex, far = [], {}, {}
    for share in (.4, .3, .5, .6):
        for n in YEARS:
            row, c0, s0, p0, d = one(f, n, share); rows.append(row)
            if share == .4:
                ex[n] = (c0, s0, p0); far[n] = d
    write(RES / "by_years.csv", rows)
    get = {(r["share"], r["years"]): r for r in rows}
    out["main"] = {str(n): [get[.4, n][k] for k in ("hit_pct", "hit_lo", "hit_hi")] for n in YEARS}
    h30, h120 = hit_rate(f, 30), hit_rate(f, 120)
    out["rise_30_to_120_points"] = band(h120.astype(float) - h30)
    out["one_year_steps"] = {str(n): band(hit_rate(f, n)) for n in FINE}
    out["first_year_over_90"] = {"ten_year_steps": {str(sh): next((n for n in YEARS if get[sh, n]["hit_pct"] >= 90), None) for sh in (.3, .4, .5, .6)},
                                 "one_year_steps_share_0.4": next(n for n in FINE if out["one_year_steps"][str(n)][0] >= 90)}
    out["position"] = {str(n): {k: get[.4, n][k] for k in ("places", "top5_pct", "miss_runs", "miss_far_median_years", "miss_within10_pct", "within10_if_any_place_pct")} for n in YEARS}
    out["example_run1"] = {str(n): {"true_pos": ex[n][1] + 1, "chosen_pos": ex[n][2] + 1, "corr_true": r4(ex[n][0][ex[n][1]]), "corr_chosen": r4(ex[n][0].max())} for n in (50, 120)}
    out["similar_to_last_year"] = {}
    for phi in (.3, .5):
        g, own = similar(f["g"][:, :BASE], phi), similar(f["own"][0], phi)
        for n in (30, 90, 100, 120):
            s = start_of(f, n); x = SHARE * cut_out(g, s, n) + np.sqrt(1 - SHARE ** 2) * own[:, :n]
            out["similar_to_last_year"][f"{phi}_{n}"] = band(corr_all(x, g).argmax(1) == s)
    out["remake"] = {}
    for sd in REMAKE:
        q = make_field(sd); v = {str(n): r4(hit_rate(q, n).mean() * 100) for n in (30, 50, 120) + FINE}
        v["first_year_over_90"] = next((n for n in FINE if v[str(n)] >= 90), None); out["remake"][str(sd)] = v
    (RES / "a3021_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 図1：年数と当たる割合
    fig, ax = plt.subplots(figsize=(8.4, 5))
    for sh, ls, mk in ((.6, "--", "^"), (.5, "-.", "s"), (.4, "-", "o"), (.3, ":", "D")):
        y = [get[sh, n]["hit_pct"] for n in YEARS]
        ax.plot(YEARS, y, color=BLUE, ls=ls, marker=mk, lw=2.6 if sh == .4 else 1.4, ms=6 if sh == .4 else 4.5, label=f"共有の強さ{sh}" + ("（主な場）" if sh == .4 else ""))
    for n in YEARS:
        ax.plot([n, n], [get[.4, n]["hit_lo"], get[.4, n]["hit_hi"]], color=INK, lw=1.2, zorder=5)
    ax.axhline(90, color=INK, ls=":", lw=1.2); ax.text(25.3, 91.5, "9割", fontsize=10)
    for n, px, py in ((30, 25.3, 30.5), (120, 116.5, 83)):
        ax.text(px, py, f"{get[.4, n]['hit_pct']:.2f}%", fontsize=10)
    ax.set(xlabel="照らす並びの年数", ylabel="正しい位置を選べた割合（%）", ylim=(0, 104), xticks=YEARS, title="並びが長いほど正しい位置を選べるが、共有の強さで大きく動く")
    ax.legend(loc="lower right", frameon=False, fontsize=10); save(fig, "a3021_hit_by_years.png", SRC + "。400年の基準、10,000回。縦の細い線は幅")

    # 図2：1回目の全部の位置の相関
    fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True, sharey=True)
    for ax, n in zip(axs, (50, 120)):
        c, s, p = ex[n]; ax.plot(np.arange(len(c)) + 1, c, color=GRAY, lw=1, label="それぞれの位置の相関"); ax.axhline(0, color=INK, lw=.6)
        ax.plot(s + 1, c[s], "o", color=BLUE, ms=9, label=f"本当の位置（{s + 1}年目から）" + ("＝選んだ位置" if s == p else ""))
        if s != p:
            ax.plot(p + 1, c[p], "v", color=ORANGE, ms=10, label=f"選んだ位置（{p + 1}年目から）")
        ax.set(ylabel="相関", ylim=(-.6, .95), title=f"{n}年分（{len(c)}か所から選ぶ）"); ax.legend(loc="upper right", frameon=False, fontsize=9, ncol=3)
    axs[1].set_xlabel("基準の上の位置（木の1番目の輪を置く年）"); fig.tight_layout()
    save(fig, "a3021_one_run_positions.png", SRC + "。1回だけの例（1回目）。共有の強さ0.4")

    # 図3：外れた回に選んだ位置の離れ
    edges = np.arange(0, 361, 20); cnt = np.histogram(far[50], np.r_[1, edges[1:] + 1])[0]; share = cnt / len(far[50]) * 100
    x, s = tree(f, 50); p = corr_all(x, f["g"][:, :BASE]).argmax(1); miss = np.flatnonzero(p != s)
    ev = np.zeros(len(share))
    for a in s[miss]:
        dd = np.abs(np.arange(351) - a); ev += np.histogram(dd[dd > 0], np.r_[1, edges[1:] + 1])[0] / 350
    ev = ev / len(miss) * 100
    write(DATA / "miss_distance_50years.csv", [{"from_year": int(edges[i]) + 1, "to_year": int(edges[i + 1]), "runs": int(cnt[i]), "pct": r4(share[i]), "any_place_pct": r4(ev[i])} for i in range(len(cnt))])
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); mid = edges[:-1] + 10
    ax.bar(mid, share, width=17, color=ORANGE, label=f"外れた{len(miss):,}回に選んだ位置"); ax.plot(mid, ev, color=GRAY, marker="o", ms=4, label="ほかの350か所から同じ割合で選んだとしたとき")
    ax.set(xlabel="本当の位置からの離れ（年、20年きざみ）", ylabel="外れた回に占める割合（%）", xticks=np.arange(0, 361, 40), ylim=(0, None), title="外れたときに選ぶ位置は、本当の位置の近くに寄らない（50年分）")
    ax.legend(frameon=False); save(fig, "a3021_miss_distance.png", SRC + "。共有の強さ0.4")


if __name__ == "__main__":
    main()
