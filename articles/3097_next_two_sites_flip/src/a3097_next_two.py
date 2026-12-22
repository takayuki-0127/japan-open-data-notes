"""3097 並べた順と本当の順の相関が0.95ほどでも、本当に続いている2か所の古い新しいが逆に並ぶ割合は何%か（出土品の並べ方）

1か所で50個出た場で、型の割合から30か所を並べ、本当の番が1つ違いの29組のうち逆に並んだ組を数える。
何番離れた組か、年の差がどれだけの組か、出た数・型の長さ・山の置き方を変えた場合も数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, type_share, draw_types, arrange, rank_corr, peaks, mean_band, boot_band, q_inv, round_half_up, field_check, rounded, turn, save,
                    FIELD_EXPECTED, FIELD_SEED, RUNS, SITES, SPAN, DATA, RES, BLUE, GRAY, INK)

NO = 3097
MAIN = 50                                   # 相関の平均が0.95にいちばん近い出た数
FINDS = (10, 30, 50, 100, 300)
NEAR = (30, 40, 45, 55, 60)                 # 0.95にいちばん近いことの確かめ
YEARS = ((0, 1), (1, 2), (2, 4), (4, 6), (6, 10), (10, 100))
SRC = "出典：作成者が置いた架空の場（乱数の種 3093）。"
REMAKE = (309301, 309302, 309303, 309304, 309305)      # 場を作り直すときの種
PEAKSETS = (("山を外まで（−20〜120年）", (-20.0, 120.0)), ("山を内側だけ（10〜90年）", (10.0, 90.0)))


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """回ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def swing(v):
    """1回ごとの10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def random_corr():
    """でたらめに並べて、向きだけをそろえたときの相関（手がかりがないときの値）"""
    z = np.argsort(np.random.default_rng([FIELD_SEED, 5]).random((RUNS, SITES)), 1) + 1
    return band(rank_corr(turn(z)))


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]])


def flipped(q, k=1):
    """本当の番が k 番違いの組ごとに、逆に並んだか［回×組］"""
    return q[:, k:] < q[:, :-k]


def seen_next(q):
    """並べた列で隣どうしの組ごとに、本当は逆だったか［回×組］"""
    return np.diff(np.argsort(q, 1), axis=1) < 0


def line(F, n, **kw):
    q = arrange(F, draw_types(F, type_share(F["t"], **kw), n)); r = flipped(q)
    return q, {**flat("corr", band(rank_corr(q))), **flat("flip_pct", band(100 * r.mean(1)))}


def main():
    out = {"field_check": check_field()}; F = make_field()
    # ---- 主な値 ----
    q, m = line(F, MAIN); r = flipped(q); c = rank_corr(q); pct = 100 * r.mean(1)
    mid = (c >= .945) & (c < .955); ends = list(range(5)) + list(range(-5, 0))
    out["main"] = {"finds": MAIN, "corr": band(c), "corr_swing": swing(c), "flip_pct": band(pct), "flip_pct_swing": swing(pct), "flip_pairs": band(r.sum(1)),
                   "flip_pairs_swing": swing(r.sum(1)), "runs_no_flip_pct": band(100. * (r.sum(1) == 0)), "corr_0945_0955": {"runs": int(mid.sum()), "flip_pct": band(pct[mid])},
                   "ends_10_pairs_pct": band(100 * r[:, ends].mean(1)), "middle_9_pairs_pct": band(100 * r[:, 10:19].mean(1)), "seen_next_wrong_pct": band(100 * seen_next(q).mean(1)),
                   "far_10_or_more_pct": band(100 * np.concatenate([flipped(q, k) for k in range(10, SITES)], 1).mean(1)),
                   "all_pairs_pct": band(100 * np.concatenate([flipped(q, k) for k in range(1, SITES)], 1).mean(1))}
    out["random_corr"] = random_corr()
    # ---- 何番離れた組か ----
    dist = [{"places_apart": k, "pairs": SITES - k, **flat("flip_pct", band(100 * flipped(q, k).mean(1))), "year_gap_mean": float((F["t"][:, k:] - F["t"][:, :-k]).mean())} for k in range(1, 16)]
    # ---- 続く2か所の年の差 ----
    gap = np.diff(F["t"], axis=1); yr = []
    for lo, hi in YEARS:
        s = (gap >= lo) & (gap < hi); v = boot_band(lambda x, y: 100 * x / y, (r & s).sum(1), s.sum(1))
        yr.append({"year_from": lo, "year_to": hi, **flat("flip_pct", v), "pairs_pct": float(100 * s.mean())})
    # ---- 出た数・置き方 ----
    finds = []
    for n in FINDS:
        qn, x = line(F, n); finds.append({"finds": n, **x, **flat("flip10_pct", band(100 * flipped(qn, 10).mean(1)))})
    near = [{"finds": n, "corr": line(F, n)[1]["corr"]} for n in NEAR]
    G = dict(F, t=np.broadcast_to((np.arange(SITES) + .5) * SPAN / SITES, F["t"].shape))
    rob = [{"setting": "主な場", **m}, {"setting": "年が等しい間隔の場所", **line(G, MAIN)[1]}]
    rob += [{"setting": s, **line(F, MAIN, center=peaks(8, *b))[1]} for s, b in PEAKSETS]
    rob += [{"setting": "型の長さ%d年" % L, **line(F, MAIN, length=float(L))[1]} for L in (18, 60)]
    remake = [{"seed": s, **line(make_field(s), MAIN)[1]} for s in REMAKE]
    out.update(by_distance=dist, by_year_gap=yr, by_finds=finds, corr_near_50=near, robust=rob, remake=remake)
    with open(RES / "a3097_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(RES / "by_distance.csv", dist); write_csv(RES / "by_year_gap.csv", yr); write_csv(RES / "by_finds.csv", finds); write_csv(RES / "robust.csv", rob)
    write_csv(DATA / "runs_corr_and_flips.csv", [{"run": i + 1, "corr": float(c[i]), "flipped_pairs_of_29": int(r[i].sum())} for i in range(RUNS)])

    # ---- 図1：何番離れた組か ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); x = [d["places_apart"] for d in dist]; y = [d["flip_pct"] for d in dist]
    ax.bar(x, y, color=BLUE, width=.68, label="逆に並んだ組の割合", yerr=err(dist, "flip_pct"), ecolor=INK, error_kw={"elinewidth": 1})
    for a, v in zip(x, y):
        ax.text(a, v + .9, show(v), ha="center", fontsize=9)
    ax.axhline(50, color=INK, ls=":", lw=1.2, label="50%（手がかりがなく、どちらが先か半々）")
    ax.set_xticks(x); ax.set_ylim(0, 58); ax.set_xlabel("本当の順で何番離れた2か所か"); ax.set_ylabel("逆に並んだ組の割合（%）")
    ax.set_title("1か所50個では、続く2か所は4割ほど逆になり、10番離れると1%台になる", fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, .82))
    save(fig, "a3097_by_distance.png", SRC + "1か所50個、型の長さ40年、5,000回の平均（相関の平均は%s）。細い線は平均の幅" % show(m["corr"], 4))

    # ---- 図2：続く2か所の年の差 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.4)); x = np.arange(len(yr)); y = [d["flip_pct"] for d in yr]
    ax.bar(x, y, color=BLUE, width=.62, label="逆に並んだ組の割合", yerr=err(yr, "flip_pct"), ecolor=INK, error_kw={"elinewidth": 1})
    for a, v in zip(x, y):
        ax.text(a, v + 1.4 if v < 47 else 51.2, show(v) + "%", ha="center", fontsize=9.5)
    ax.axhline(50, color=INK, ls=":", lw=1.2, label="50%（どちらが先か半々）")
    lab = ["1年未満", "1〜2年", "2〜4年", "4〜6年", "6〜10年", "10年以上"]
    ax.set_xticks(x); ax.set_xticklabels([f"{a}\n（組の{show(d['pairs_pct'])}%）" for a, d in zip(lab, yr)], fontsize=9.5)
    ax.set_ylim(0, 62); ax.set_xlabel("続く2か所の本当の年の差"); ax.set_ylabel("逆に並んだ組の割合（%）")
    ax.set_title("続く2か所でも、年の差が開いているほど逆になりにくい", fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper right")
    save(fig, "a3097_by_year_gap.png", SRC + "1か所50個、型の長さ40年、5,000回。細い線は平均の幅", y=-0.05)

    # ---- 図3：相関と逆の割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2)); x = np.arange(len(finds))
    for ax, key, tt, yl, nd in ((axes[0], "corr", "並び全体の相関", "並びの相関（0〜1）", 2), (axes[1], "flip_pct", "続く2か所が逆に並ぶ割合", "逆に並んだ組の割合（%）", 1)):
        ax.bar(x, [d[key] for d in finds], color=BLUE, width=.62, yerr=err(finds, key), ecolor=INK, error_kw={"elinewidth": 1}, label="型の割合で並べた値")
        top = 1.18 if key == "corr" else 58
        for a, d in zip(x, finds):
            ax.text(a, d[key] + top * .02, show(d[key], nd), ha="center", fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels([f"{d['finds']}個" for d in finds]); ax.set_ylim(0, top); ax.set_xlabel("1か所で出た数"); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12)
    axes[0].axhline(out["random_corr"][0], color=GRAY, lw=1.4, ls="--", label="でたらめに並べた値（%s）" % show(out["random_corr"][0], 2))
    axes[1].axhline(50, color=INK, ls=":", lw=1.2, label="50%（どちらが先か半々）")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8.5, loc="upper left" if ax is axes[0] else "upper right")
    axes[0].set_ylim(0, 1.32); axes[0].set_yticks(np.arange(0, 1.01, .2)); axes[1].set_ylim(0, 62); fig.tight_layout()
    save(fig, "a3097_corr_and_flips.png", SRC + "型の長さ40年、5,000回の平均。細い線は平均の幅")


if __name__ == "__main__":
    main()
