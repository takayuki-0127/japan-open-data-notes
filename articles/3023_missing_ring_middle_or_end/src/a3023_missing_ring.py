"""記事3023：100年分の途中で輪が1つ抜けると、正しい位置を選べる割合は、抜けた所でどれだけ違うか"""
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


def drop(x, k):
    """k 番目（1から）の輪が抜けた並び"""
    return np.delete(x, k - 1, axis=1)


def go(f, n, share, ks):
    """抜けなしと、k 番目が抜けたとき。前の側の正しい位置 s か、後ろの側の正しい位置 s＋1 を選べば当たり"""
    x, s = tree(f, n, share); ref = f["g"][:, :BASE]; full = corr_all(x, ref).argmax(1) == s; r = np.arange(len(s)); rows, hits, ex = [], {}, {}
    for k in ks:
        c = corr_all(drop(x, k), ref); p = c.argmax(1); h = (p == s) | (p == s + 1); hits[k] = h; ex[k] = (c[0], int(s[0]), int(p[0]))
        a, b, d = band(full), band(h), band(full.astype(float) - h)
        rows.append({"years": n, "share": share, "missing_ring": k, "no_missing_pct": a[0], "hit_pct": b[0], "hit_lo": b[1], "hit_hi": b[2], "fall_points": d[0], "fall_lo": d[1], "fall_hi": d[2],
                     "front_pct": r4((p == s).mean() * 100), "back_pct": r4((p == s + 1).mean() * 100), "neither_pct": r4((~h).mean() * 100),
                     "front_corr": r4(c[r, s].mean()), "back_corr": r4(c[r, s + 1].mean()),
                     "front_corr_formula": r4(share * (k - 1) / (n - 1)), "back_corr_formula": r4(share * (n - k) / (n - 1)), "best_other_corr": r4(np.where((np.arange(c.shape[1]) == s[:, None]) | (np.arange(c.shape[1]) == s[:, None] + 1), -9, c).max(1).mean())})
    return rows, x, s, full, hits, ex


def main():
    f = make_field(); out = {"field_check": check(f)}; ref = f["g"][:, :BASE]
    rows, x, s, full, h, ex = go(f, 100, .4, (5, 10, 25, 50, 75, 91, 96))
    out["no_missing_pct"] = band(full); out["main"] = {str(r["missing_ring"]): r for r in rows}
    out["fall_middle_minus_10th_points"] = band(h[10].astype(float) - h[50]); out["places_99_rings"] = BASE - 99 + 1
    more = go(f, 100, .6, (50, 10))[0] + go(f, 50, .4, (25, 10))[0] + go(f, 120, .4, (60, 10))[0]
    write(RES / "by_missing_ring.csv", rows + more); out["other_settings"] = more
    out["double_ring"] = {}
    for k in (50, 10):          # 1つの輪が2つに見え、1本多く数える。101の輪で照らす
        z = np.insert(x, k, x[:, k - 1], axis=1); p = corr_all(z, f["g"][:, :BASE + 1]).argmax(1); out["double_ring"][str(k)] = band((p == s) | (p == s - 1))
    p = corr_all(drop(drop(x, 67), 33), ref).argmax(1); out["two_missing_33_67_pct"] = band((p >= s) & (p <= s + 2))
    out["example_run1"] = {str(k): {"true_pos": ex[k][1] + 1, "chosen_pos": ex[k][2] + 1, "corr_front": r4(ex[k][0][ex[k][1]]), "corr_back": r4(ex[k][0][ex[k][1] + 1]), "corr_chosen": r4(ex[k][0].max())} for k in (50, 10)}
    out["remake"] = {}
    for sd in REMAKE:
        q = go(make_field(sd), 100, .4, (50, 10))[0]; out["remake"][str(sd)] = {"no_missing": q[0]["no_missing_pct"], "fall_50": q[0]["fall_points"], "fall_10": q[1]["fall_points"]}
    (RES / "a3023_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # 図1：抜けた所ごとの当たりの内わけ
    fig, ax = plt.subplots(figsize=(9, 5)); lab = ["抜けなし"] + [f"{r['missing_ring']}番目" for r in rows]; i = np.arange(len(lab)); z = out["no_missing_pct"][0]
    fr, bk = np.r_[0, [r["front_pct"] for r in rows]], np.r_[0, [r["back_pct"] for r in rows]]; ht = np.r_[z, [r["hit_pct"] for r in rows]]
    ax.bar(0, z, color=BLUE, width=.65, label="抜けなしの当たり"); ax.bar(i[1:], bk[1:], color=BLUE, width=.65, hatch="//", edgecolor="white", label="後ろの側の正しい位置")
    ax.bar(i[1:], fr[1:], bottom=bk[1:], color=BLUE, width=.65, hatch="..", edgecolor="white", label="前の側の正しい位置"); ax.bar(i, 100 - ht, bottom=ht, color=ORANGE, width=.65, label="どちらでもない（外れ）")
    for j, v in enumerate(ht):
        ax.text(j, v - 2, f"{v:.2f}%", ha="center", va="top", fontsize=10, bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set(xticks=i, xticklabels=lab, ylim=(0, 100), xlabel="抜けた輪（100年分の何番目か）", ylabel="回の割合（%）", title="当たる割合は真ん中の抜けでいちばん下がり、端に近いほど下がり方が小さい")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=4, frameon=False, fontsize=9); save(fig, "a3023_by_missing_ring.png", SRC + "。共有の強さ0.4、10,000回", y=-.08)

    # 図2：1回目の全部の位置の相関
    fig, axs = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, sharey=True)
    for ax, k in zip(axs, (50, 10)):
        c, a, p = ex[k]; ax.plot(np.arange(len(c)) + 1, c, color=GRAY, lw=1, label="それぞれの位置の相関"); ax.axhline(0, color=INK, lw=.6)
        ax.plot(a + 1, c[a], "o", color=BLUE, ms=8, label=f"前の側の正しい位置（{a + 1}年目）"); ax.plot(a + 2, c[a + 1], "s", color=BLUE, mfc="white", mew=2, ms=8, label=f"後ろの側の正しい位置（{a + 2}年目）")
        if p in (a, a + 1):
            ax.annotate("選んだ位置", (p + 1, c[p]), (p + 22, c[p] + .06), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
        else:
            ax.plot(p + 1, c[p], "v", color=ORANGE, ms=10, label=f"選んだ位置（{p + 1}年目）")
        ax.set(ylabel="相関", ylim=(-.45, .8), title=f"{k}番目の輪が抜けたとき（{len(c)}か所から選ぶ）"); ax.legend(loc="upper right", frameon=False, fontsize=8.5, ncol=4, columnspacing=1)
    axs[1].set_xlabel("基準の上の位置（木の1番目の輪を置く年）"); fig.tight_layout(); save(fig, "a3023_one_run_positions.png", SRC + "。1回だけの例（1回目）。共有の強さ0.4")

    # 図3：強さ・年数を変えた下がり
    pick = [("100年・0.4\n（主な場）", rows[3], rows[1])] + [(t, more[i], more[i + 1]) for t, i in (("100年・0.6", 0), ("50年・0.4", 2), ("120年・0.4", 4))]
    write(DATA / "fall_by_setting.csv", [{"years": m["years"], "share": m["share"], "middle_ring": m["missing_ring"], "fall_middle": m["fall_points"], "fall_10th": e["fall_points"]} for _, m, e in pick])
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for w, j, ha, lb in ((-.2, 1, None, "真ん中が抜ける"), (.2, 2, "//", "10番目が抜ける")):
        for i, q in enumerate(pick):
            v = q[j]; ax.bar(i + w, v["fall_points"], width=.38, color=ORANGE, hatch=ha, edgecolor="white", label=lb if i == 0 else None); ax.plot([i + w] * 2, [v["fall_lo"], v["fall_hi"]], color=INK, lw=1.2); ax.text(i + w, v["fall_hi"] + 1, f"{v['fall_points']:.2f}", ha="center", fontsize=10)
    ax.set(xticks=range(4), xticklabels=[q[0] for q in pick], ylim=(0, 62), xlabel="照らす年数・共有の強さ", ylabel="当たる割合の下がり（ポイント）", title="下がり方は、照らす年数と共有の強さで変わる"); ax.legend(frameon=False)
    save(fig, "a3023_fall_by_setting.png", SRC)


if __name__ == "__main__":
    main()
