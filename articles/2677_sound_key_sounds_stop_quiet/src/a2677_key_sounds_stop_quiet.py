"""2677 大事な音（1割）が来たときだけ小さい音を止める決まりにすると、大事な音は消えなくなり、ほかの音の消える割合は何ポイント増えるのか？（同時に鳴る音）

企画157の共通の場（場の種2673）：1秒に40・上限32・10,000場面。
新しい音を鳴らさない決まりと、大事な音のときだけ小さい音を止める決まりを、同じ場の乱数で比べる。
確かめの大事な音の割合（5%・20%）は np.random.default_rng(2677) の一様乱数で置き直す。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, simulate, loss_pct, loss_formula, field_check, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2677
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空のゲームの効果音、企画157の共通の場（乱数 seed 2673）"


def compare(t, dur, imp, vol, limit):
    """新しい音を鳴らさない決まり（d）と、大事な音のときだけ小さい音を止める決まり（p）"""
    d = simulate(t, dur, limit, "drop", imp=imp, vol=vol)
    p = simulate(t, dur, limit, "prio", imp=imp, vol=vol)
    n, ni = d["n"].sum(), d["n_imp"].sum()
    no = n - ni
    r = {"limit": limit, "n": int(n), "n_imp": int(ni), "imp_share_pct": float(ni / n * 100),
         "drop_imp_lost_pct": float(d["lost_imp"].sum() / ni * 100),
         "drop_oth_lost_pct": float((d["lost"].sum() - d["lost_imp"].sum()) / no * 100),
         "drop_all_lost_pct": float(loss_pct(d)),
         "prio_imp_lost_pct": float(p["lost_imp"].sum() / ni * 100),
         "prio_imp_cut_pct": float(p["cut_imp"].sum() / ni * 100),
         "prio_oth_lost_pct": float((p["lost"].sum() - p["lost_imp"].sum()) / no * 100),
         "prio_oth_cut_pct": float((p["cut"].sum() - p["cut_imp"].sum()) / no * 100)}
    r["prio_oth_total_pct"] = r["prio_oth_lost_pct"] + r["prio_oth_cut_pct"]
    r["oth_increase_pt"] = r["prio_oth_total_pct"] - r["drop_oth_lost_pct"]
    r["oth_increase_lost_only_pt"] = r["prio_oth_lost_pct"] - r["drop_oth_lost_pct"]
    r["prio_all_lost_or_cut_pct"] = float((p["lost"].sum() + p["cut"].sum()) / n * 100)
    r["prio_cut_time_per_cut_s"] = float(p["cut_time"].sum() / p["cut"].sum()) if p["cut"].sum() else 0.0
    return r, d, p


def main():
    t0 = time.time()
    F = make_field()
    got = field_check(F)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    cnt = np.isfinite(F["t"]) & (F["t"] >= 0)
    dm = float(F["dur"][cnt].mean())
    print("field", round(time.time() - t0, 1))

    main_r, d, p = compare(F["t"], F["dur"], F["imp"], F["vol"], 32)
    main_r["formula_drop_pct"] = loss_formula(32, 40 * dm) * 100
    # 場面ごと：大事でない音の、鳴らずに消えた＋止められた割合の差
    no_s = d["n"] - d["n_imp"]
    oth_d = (d["lost"] - d["lost_imp"]) / no_s * 100
    oth_p = (p["lost"] - p["lost_imp"] + p["cut"] - p["cut_imp"]) / no_s * 100
    diff_s = oth_p - oth_d
    main_r["scene_diff_pt_mean"] = float(diff_s.mean())
    main_r["scene_diff_pt_q10"] = float(np.quantile(diff_s, 0.1, method="inverted_cdf"))
    main_r["scene_diff_pt_q90"] = float(np.quantile(diff_s, 0.9, method="inverted_cdf"))
    main_r["scene_imp_lost_any_prio"] = int((p["lost_imp"] > 0).sum())
    main_r["scene_imp_lost_any_drop"] = int((d["lost_imp"] > 0).sum())
    out["main"] = main_r
    print("main", round(time.time() - t0, 1))

    rob = [dict(variant="主な比べ（大事な音10%・上限32・小さい音を止める）", **main_r)]
    # 上限24・40
    for K in (24, 40):
        r, _, _ = compare(F["t"], F["dur"], F["imp"], F["vol"], K)
        rob.append(dict(variant=f"上限{K}", **r))
        print("K", K, round(time.time() - t0, 1))
    # 大事な音の割合 5%・20%（記事の番号の乱数で置き直す。10% も同じ乱数で置き直して並べる）
    u = np.random.default_rng(NO).random(F["t"].shape)
    for share in (0.05, 0.10, 0.20):
        r, _, _ = compare(F["t"], F["dur"], u < share, F["vol"], 32)
        rob.append(dict(variant=f"大事な音{share * 100:.0f}%（seed {NO} で置き直し）", **r))
        print("share", share, round(time.time() - t0, 1))
    del u
    # 小さい音でなく古い音を止める（大きさの値の代わりに来た時刻を渡すと、大事でない音のうち来たのがいちばん早い音を止める）
    r, _, _ = compare(F["t"], F["dur"], F["imp"], F["t"], 32)
    rob.append(dict(variant="小さい音でなく、大事でない音のうち古い音を止める", **r))
    print("oldest", round(time.time() - t0, 1))
    out["robust"] = rob

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    ks = ["variant", "limit", "imp_share_pct", "drop_imp_lost_pct", "drop_oth_lost_pct", "prio_imp_lost_pct", "prio_imp_cut_pct",
          "prio_oth_lost_pct", "prio_oth_cut_pct", "prio_oth_total_pct", "oth_increase_pt", "oth_increase_lost_only_pt"]
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rob:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    with open(DATA / "scene_others.csv", "w", encoding="utf-8") as f:
        f.write("scene,n,n_imp,drop_lost,drop_lost_imp,prio_lost,prio_lost_imp,prio_cut,prio_cut_imp\n")
        for s in range(len(d["n"])):
            f.write(f"{s + 1},{int(d['n'][s])},{int(d['n_imp'][s])},{int(d['lost'][s])},{int(d['lost_imp'][s])},"
                    f"{int(p['lost'][s])},{int(p['lost_imp'][s])},{int(p['cut'][s])},{int(p['cut_imp'][s])}\n")

    # ---- 図1：大事な音とほかの音、2つの決まり ----
    m = main_r
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.array([0, 1, 2.6, 3.6])
    lost = [m["drop_imp_lost_pct"], m["prio_imp_lost_pct"], m["drop_oth_lost_pct"], m["prio_oth_lost_pct"]]
    cut = [0.0, m["prio_imp_cut_pct"], 0.0, m["prio_oth_cut_pct"]]
    cols = [BLUE, ORANGE, BLUE, ORANGE]
    ax.bar(x, lost, color=cols, width=0.7)
    ax.bar(x, cut, bottom=lost, color=LIGHT, width=0.7, hatch="//", edgecolor=cols, linewidth=0)
    for xi, a, b in zip(x, lost, cut):
        ax.text(xi, a + b + 0.3, f"{a + b:.3f}%", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(["新しい音を\n鳴らさない", "大事な音のとき\nだけ止める", "新しい音を\n鳴らさない", "大事な音のとき\nだけ止める"], fontsize=9)
    top = max(a + b for a, b in zip(lost, cut))
    ax.set_ylim(0, top * 1.5)
    ax.text(0.5, top * 1.38, "大事な音（来た音の1割）", ha="center", fontsize=10.5)
    ax.text(3.1, top * 1.38, "ほかの音（9割）", ha="center", fontsize=10.5)
    ax.axvline(1.8, color=GRAY, lw=0.8, ls=":")
    ax.set_ylabel("来た音のうちの割合（%）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GRAY, label="塗り：鳴らずに消えた"), Patch(facecolor=LIGHT, edgecolor=GRAY, hatch="//", label="斜線：途中で止められた")],
              frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.86))
    ax.set_title("大事な音は消えなくなり、ほかの音の消える・止まる割合が増える", fontsize=12)
    save(fig, f"a{NO}_key_vs_others.png", SRC + "。1秒に40・上限32・10,000場面")

    # ---- 図2：上限ごと ----
    lim = [rob[1], main_r, rob[2]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    xs = [24, 32, 40]
    ax.plot(xs, [r["drop_oth_lost_pct"] for r in lim], "o-", color=BLUE, label="ほかの音：新しい音を鳴らさない（鳴らずに消えた）")
    ax.plot(xs, [r["prio_oth_total_pct"] for r in lim], "o-", color=ORANGE, label="ほかの音：大事な音のときだけ止める（消えた＋止められた）")
    ax.plot(xs, [r["drop_imp_lost_pct"] for r in lim], "s--", color=GRAY, label="大事な音：新しい音を鳴らさない")
    ax.plot(xs, [r["prio_imp_lost_pct"] + r["prio_imp_cut_pct"] for r in lim], "s--", color=GREEN, label="大事な音：大事な音のときだけ止める")
    for r, xx in zip(lim, xs):
        ax.text(xx + 0.4, r["prio_oth_total_pct"] + 0.6, f"+{r['oth_increase_pt']:.3f}pt", color=ORANGE, fontsize=9)
    ax.set_xticks(xs); ax.set_xlabel("同時に鳴らせる数の上限"); ax.set_ylabel("割合（%）")
    ax.set_ylim(0, None); ax.legend(frameon=False, fontsize=8.5)
    ax.set_title("上限ごとの、大事な音とほかの音の割合")
    save(fig, f"a{NO}_by_limit.png", SRC + "。1秒に40・10,000場面。「pt」はほかの音の増え（ポイント）")

    # ---- 図3：大事な音の割合と止める音の選び方 ----
    vs = rob[3:]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    labs = ["大事な音5%", "大事な音10%", "大事な音20%", "大事な音10%（共通の場）\n古い音を止める"]
    xx = np.arange(len(vs))
    a1 = [r["oth_increase_lost_only_pt"] for r in vs]
    a2 = [r["oth_increase_pt"] - r["oth_increase_lost_only_pt"] for r in vs]
    ax.bar(xx, a1, color=BLUE, width=0.6, label="鳴らずに消えた分の増え")
    ax.bar(xx, a2, bottom=a1, color=ORANGE, width=0.6, label="途中で止められた分")
    for i, r in enumerate(vs):
        ax.text(i, r["oth_increase_pt"] + 0.08, f"+{r['oth_increase_pt']:.3f}pt", ha="center", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels(labs, fontsize=9)
    ax.set_ylabel("ほかの音の割合の増え（ポイント）"); ax.set_ylim(0, max(r["oth_increase_pt"] for r in vs) * 1.2)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("大事な音が多いほど、ほかの音の増えは大きい")
    save(fig, f"a{NO}_by_share.png", SRC + f"。上限32。左の3本は大事な音を seed {NO} の乱数で置き直した。右端は共通の場の大事な音")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
