"""3099 古いと分かっている1か所を頼りに並びの向きを決めるとき、その場所が端のほうにある場合と真ん中あたりにある場合とで、向きを取り違える割合は何ポイント違うか（出土品の並べ方）

頼りの場所が並びの前半（古い側の15か所）に入るように向きを決め、決めた向きが本当の古い順と逆になった回を数える。
頼りの場所を1番から15番まで動かし、出た数・型の長さ・山の置き方・頼り方を変えた場合も数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, type_share, draw_types, arrange, rank_corr, peaks, mean_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, RUNS, SITES, LENGTH, DATA, RES, BLUE, INK)

NO = 3099
MAIN = 30                                   # 1か所で出た数
HALF = SITES // 2
END, MID = slice(0, 3), slice(11, 14)       # 端のほう（1〜3番）と真ん中あたり（12〜14番）
SRC = "出典：作成者が置いた架空の場（乱数の種 3093）。"
REMAKE = (309301, 309302, 309303, 309304, 309305)      # 場を作り直すときの種
PEAKSETS = (("山を外まで（−20〜120年）", (-20.0, 120.0)), ("山を内側だけ（10〜90年）", (10.0, 90.0)))


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """回ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def pct(v):
    """割合（%）の［平均, 幅の下, 幅の上］。幅は0と100で止める"""
    m, a, b = mean_band(v); return [m, max(a, 0.0), min(b, 100.0)]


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


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]])


def wrong(q):
    """場所 i を前半に入れるように向きを決めたとき、向きが逆になったか［回×場所］。q は本当の順に向きをそろえた番なので、後半にあれば裏返されて逆になる"""
    return q > HALF


def line(F, n, length=LENGTH, center=None):
    q = arrange(F, draw_types(F, type_share(F["t"], center, length), n)); w = 100. * wrong(q)
    e, m = w[:, END].mean(1), w[:, MID].mean(1)
    return q, {**flat("end_pct", pct(e)), **flat("middle_pct", pct(m)), **flat("diff_pt", band(m - e)), "end_wrong_count": int(wrong(q)[:, END].sum())}


def main():
    out = {"field_check": check_field()}; F = make_field()
    # ---- 主な値 ----
    q, m = line(F, MAIN); w = wrong(q); out["main"] = {"finds": MAIN, "length": LENGTH, **m, "corr": band(rank_corr(q)), "runs_corr_zero": int((rank_corr(q) == 0).sum())}
    # ---- 頼りの場所の番号ごと ----
    place = []
    for n in (10, 30, 100):
        z = wrong(q if n == MAIN else line(F, n)[0])
        place += [{"finds": n, "place": i + 1, **flat("wrong_pct", pct(100. * z[:, i])), "wrong_runs": int(z[:, i].sum()), "year_mean": float(F["t"][:, i].mean())} for i in range(HALF)]
    out["years_middle_over_50_pct"] = band(100. * (F["t"][:, MID] > 50).mean(1))
    # ---- 頼り方 ----
    pair = lambda a, b: 100. * (q[:, a - 1] > q[:, b - 1])
    out["ways"] = {"majority_end": band(100. * (w[:, END].sum(1) >= 2)), "majority_middle": band(100. * (w[:, MID].sum(1) >= 2)), "majority_middle_minus_one": band(100. * (w[:, MID].sum(1) >= 2) - 100. * w[:, MID].mean(1)),
                   "pair_1_30": band(pair(1, 30)), "pair_13_18": band(pair(13, 18)), "pair_1_30_wrong_runs": int((pair(1, 30) > 0).sum()), "one_13": band(100. * w[:, 12]), "pair_13_18_minus_one_13": band(pair(13, 18) - 100. * w[:, 12])}
    # ---- 出た数・置き方 ----
    rob = [{"setting": "主な場（40年・30個）", **m}] + [{"setting": "出た数%d個" % n, **line(F, n)[1]} for n in (10, 100)]
    rob += [{"setting": "型の長さ%d年" % L, **line(F, MAIN, float(L))[1]} for L in (18, 60)]
    rob += [{"setting": s, **line(F, MAIN, center=peaks(8, *b))[1]} for s, b in PEAKSETS]
    remake = [{"seed": s, **line(make_field(s), MAIN)[1]} for s in REMAKE]
    out.update(by_place=place, robust=rob, remake=remake)
    with open(RES / "a3099_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(RES / "by_place.csv", place); write_csv(RES / "robust.csv", rob)
    write_csv(DATA / "runs_places_of_known_sites.csv", [{"run": i + 1, **{"place_of_%d" % (k + 1): int(q[i, k]) for k in (0, 1, 2, 11, 12, 13)}} for i in range(RUNS)])

    # ---- 図1：頼りの場所の番号ごと ----
    fig, ax = plt.subplots(figsize=(8.8, 4.5)); t = [r for r in place if r["finds"] == 30]; x = [r["place"] for r in t]; y = [r["wrong_pct"] for r in t]
    ax.bar(x, y, color=BLUE, width=.66, yerr=np.maximum(err(t, "wrong_pct"), 0), ecolor=INK, error_kw={"elinewidth": 1}, label="向きを取り違えた回の割合")
    for a, r in zip(x, t):
        ax.text(a, r["wrong_pct_hi"] + .8, show(r["wrong_pct"], 1 if r["wrong_pct"] >= 1 else 2), ha="center", fontsize=9)
    ax.axhline(50, color=INK, ls=":", lw=1.2, label="50%（でたらめに向きを決めるのと同じ）")
    for a, b, s in ((.6, 3.4, "端のほう"), (11.6, 14.4, "真ん中あたり")):
        ax.plot([a, b], [-5.6, -5.6], color=INK, lw=1.6, clip_on=False); ax.text((a + b) / 2, -6.2, s, ha="center", va="top", fontsize=9.5)
    ax.set_xticks(x); ax.set_ylim(0, 58); ax.set_xlabel("頼りにする場所の本当の番（1がいちばん古い）", labelpad=24); ax.set_ylabel("向きを取り違えた割合（%）")
    ax.set_title("1か所30個では、取り違えは10番まで7%未満で、真ん中の手前で急に増える", fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, .85))
    save(fig, "a3099_by_place.png", SRC + "1か所30個、型の長さ40年、5,000回。細い線は平均の幅", y=-0.09)

    # ---- 図2：出た数ごと ----
    fig, ax = plt.subplots(figsize=(8.8, 4.5))
    for n, ls, mk in ((10, ":", "^"), (30, "-", "o"), (100, "--", "s")):
        t = [r for r in place if r["finds"] == n]; ax.plot(x, [r["wrong_pct"] for r in t], color=BLUE, ls=ls, marker=mk, ms=5.5, lw=1.8, mfc="white" if n == 10 else BLUE, label=f"1か所{n}個")
    ax.axhline(50, color=INK, ls=":", lw=1.2, label="50%（でたらめに向きを決めるのと同じ）")
    ax.set_xticks(x); ax.set_ylim(0, 58); ax.set_xlabel("頼りにする場所の本当の番（1がいちばん古い）"); ax.set_ylabel("向きを取り違えた割合（%）")
    ax.set_title("出た数を増やすと、取り違えが増え始める番号が真ん中へ寄る", fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, .85))
    save(fig, "a3099_by_finds.png", SRC + "型の長さ40年、5,000回の平均")

    # ---- 図3：置き方ごとの端と真ん中 ----
    fig, ax = plt.subplots(figsize=(9, 4.4)); lab = ["主な場\n（40年・30個）", "10個", "100個", "型の長さ\n18年", "型の長さ\n60年", "山を\n外まで", "山を\n内側だけ"]; x = np.arange(len(rob))
    for d, key, hat, s in ((-.2, "end_pct", None, "端のほう（1〜3番）を頼る"), (.2, "middle_pct", "//", "真ん中あたり（12〜14番）を頼る")):
        ax.bar(x + d, [r[key] for r in rob], width=.37, color=BLUE, hatch=hat, edgecolor="white" if hat else BLUE, yerr=np.maximum(err(rob, key), 0), ecolor=INK, error_kw={"elinewidth": 1}, label=s)
        for a, r in zip(x, rob):
            v = r[key]; ax.text(a + d, r[key + "_hi"] + .7, "0" if v == 0 else show(v, 1 if v >= 1 else 2), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, 47); ax.set_ylabel("向きを取り違えた割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("数えた7通りでは、どれも真ん中あたりを頼る方が取り違えが多い", fontsize=12)
    save(fig, "a3099_settings.png", SRC + "書いていない所は40年・30個、5,000回の平均。細い線は平均の幅")


if __name__ == "__main__":
    main()
