"""2427 通る人の速さを2倍にすると、見える所にいる時間は半分になるのに、一瞬で見つかる決まりでは見つかる割合も半分になるのか？（見張りの視界）

企画136の共通の場（場の種2421）の通る人10,000人（同じ道・同じ出る時刻）に、既定の3人（G1〜G3、90度・距離5、5秒ごとに90度）を当てる。
速さを1倍（共通の場）と2倍（walker_points(wk, speed_mult=2.0)）にして、
見える所にいる時間（time_in_view の平均。見つからなかった人の0も入れる）と、一瞬の決まりで見つかる割合を比べる。
確かめ：速さ1.5倍・3倍、見張りを止めた場合、刻み0.05秒（速さ2倍・3倍で見逃しがないか）、続けて1秒の決まり、
通る人を作り直す（make_walkers(seed=242701〜242705)）。1倍と2倍で見つかるかが入れかわる人も数える。
この場面は場面の乱数を使わない（通る人の作り直しだけ seed=2427×100+k）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_walkers, walker_points, guard, seen_points, any_by_walker, longest_run_by_walker,
                    field_check, FIELD_EXPECTED, DEFAULT_GUARDS, CONT_N, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2427
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。見張りの視界の共通の場（通る人10,000人、乱数 seed 2421）"
MULTS = (1.0, 1.5, 2.0, 3.0)


def measure(pts, gs, dt):
    """人ごとに：一瞬で見つかるか、同じ見張りに続けて1秒（1÷dt 点）入るか、見える所にいた時間（点の数×dt）"""
    u = np.zeros(len(pts["x"]), dtype=bool)
    best = np.zeros(pts["N"], dtype=np.int64)
    for g in gs:
        f = seen_points(pts, g)
        u |= f
        best = np.maximum(best, longest_run_by_walker(f, pts))
    tv = np.add.reduceat(u.astype(np.int64), pts["start"]) * dt
    return {"found": best >= 1, "cont": best >= int(round(1.0 / dt)), "tv": tv}


def chunked(wk, gs, mult, dt, n_chunk=1):
    n = len(wk["speed"]); res = []
    for idx in np.array_split(np.arange(n), n_chunk):
        sub = {k: v[idx] for k, v in wk.items()}
        p = walker_points(sub, speed_mult=mult, dt=dt)
        res.append(measure(p, gs, dt))
        del p
    return {k: np.concatenate([r[k] for r in res]) for k in res[0]}


def summary(m):
    return {"found": float(m["found"].mean()), "cont1s": float(m["cont"].mean()), "time_in_view": float(m["tv"].mean()),
            "time_in_view_found_only": float(m["tv"][m["found"]].mean())}


def main():
    t0 = time.time()
    got, raw = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    wk = make_walkers()
    gs = [guard(n) for n in DEFAULT_GUARDS]
    gs_st = [guard(n, turn=None) for n in DEFAULT_GUARDS]

    # ---- 主な比べと速さ1.5・3倍（回る3人・止まった3人、刻み0.1秒） ----
    rot, sta, keep = [], [], {}
    for mlt in MULTS:
        m = chunked(wk, gs, mlt, 0.1)
        s = chunked(wk, gs_st, mlt, 0.1)
        rot.append(dict(mult=mlt, **summary(m)))
        sta.append(dict(mult=mlt, **summary(s)))
        if mlt in (1.0, 2.0):
            keep[mlt] = (m, s)
    print("mult", round(time.time() - t0, 1))
    r1, r2 = rot[0], rot[2]
    m1, m2 = keep[1.0][0], keep[2.0][0]
    s1, s2 = keep[1.0][1], keep[2.0][1]
    out["main"] = {
        "speed1": r1, "speed2": r2,
        "time_ratio": r2["time_in_view"] / r1["time_in_view"],
        "found_ratio": r2["found"] / r1["found"], "found_diff_pt": r2["found"] - r1["found"],
        "cont_ratio": r2["cont1s"] / r1["cont1s"], "cont_diff_pt": r2["cont1s"] - r1["cont1s"],
        # 1倍と2倍で見つかるかが入れかわる人
        "found_both": int((m1["found"] & m2["found"]).sum()),
        "found_only_1x": int((m1["found"] & ~m2["found"]).sum()),
        "found_only_2x": int((~m1["found"] & m2["found"]).sum()),
        "found_neither": int((~m1["found"] & ~m2["found"]).sum()),
        "static_found_same_n": int((s1["found"] == s2["found"]).sum()),
        "static_found_only_1x": int((s1["found"] & ~s2["found"]).sum()),
        "static_found_only_2x": int((~s1["found"] & s2["found"]).sum()),
        "static_time_ratio": sta[2]["time_in_view"] / sta[0]["time_in_view"],
    }
    out["by_mult_rotating"] = rot
    out["by_mult_static"] = sta
    # 1倍で見える所にいた時間の分け目ごとに、2倍で見つかる割合（1倍で見つかった人のうち）
    tv1 = m1["tv"]
    bins = [(0.05, 0.55), (0.55, 1.05), (1.05, 2.05), (2.05, 3.05), (3.05, 99.0)]
    lab = ["0.1〜0.5秒", "0.6〜1.0秒", "1.1〜2.0秒", "2.1〜3.0秒", "3.1秒以上"]
    by_tv = []
    for (lo, hi), lb in zip(bins, lab):
        k = m1["found"] & (tv1 > lo) & (tv1 < hi)
        by_tv.append({"tv1_bin": lb, "walkers": int(k.sum()), "found2_share": float(m2["found"][k].mean()),
                      "mean_tv1": float(tv1[k].mean()), "mean_tv2": float(m2["tv"][k].mean())})
    out["by_time_in_view_1x"] = by_tv
    del keep, m1, m2, s1, s2

    # ---- 確かめ：刻み0.05秒（2つに分けて数える） ----
    dts = []
    for mlt in (1.0, 2.0, 3.0):
        m = chunked(wk, gs, mlt, 0.05, n_chunk=2)
        dts.append(dict(mult=mlt, **summary(m)))
    out["dt005_rotating"] = dts
    sa = chunked(wk, gs_st, 1.0, 0.05, n_chunk=2); sb = chunked(wk, gs_st, 2.0, 0.05, n_chunk=2)
    out["dt005_static"] = {"speed1": summary(sa), "speed2": summary(sb),
                           "found_same_n": int((sa["found"] == sb["found"]).sum()),
                           "found_only_1x": int((sa["found"] & ~sb["found"]).sum()),
                           "found_only_2x": int((~sa["found"] & sb["found"]).sum())}
    del sa, sb
    print("dt", round(time.time() - t0, 1))

    # ---- 確かめ：通る人を作り直す ----
    seeds = []
    for k in range(1, 6):
        sd = NO * 100 + k
        w2 = make_walkers(seed=sd)
        a, b = summary(chunked(w2, gs, 1.0, 0.1)), summary(chunked(w2, gs, 2.0, 0.1))
        seeds.append({"seed": sd, "found1": a["found"], "found2": b["found"], "found_ratio": b["found"] / a["found"],
                      "tv1": a["time_in_view"], "tv2": b["time_in_view"], "time_ratio": b["time_in_view"] / a["time_in_view"]})
        del w2
    out["by_seed"] = seeds
    print("seed", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_speed.csv", [dict(guards="回る3人", dt=0.1, **x) for x in rot] + [dict(guards="止まった3人", dt=0.1, **x) for x in sta]
         + [dict(guards="回る3人", dt=0.05, **x) for x in dts])
    wcsv(RES / "robust_seed.csv", seeds)
    wcsv(DATA / "found2_by_time_in_view_1x.csv", by_tv)

    # ---- 図1：見える所にいる時間と見つかる割合（1倍を1とした比） ----
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"wspace": 0.32})
    ms = np.array(MULTS)
    ax = axs[0]
    tvr = [x["time_in_view"] for x in rot]
    ax.plot(ms, tvr, "o-", color=BLUE, label="見える所にいる時間（回る3人）")
    ax.plot(ms, tvr[0] / ms, ":", color=GRAY, label="速さに反比例（1倍の値÷倍）")
    for a, b in zip(ms, tvr):
        if a < 3:
            ax.text(a + 0.06, b + 0.06, f"{b:.3f}", fontsize=8.5, ha="left")
        else:   # 右端は線と重ならないよう点の左下に書く
            ax.text(a - 0.06, b - 0.08, f"{b:.3f}", fontsize=8.5, ha="right", va="top")
    ax.set_xticks(ms); ax.set_xticklabels([f"{a:g}倍" for a in ms]); ax.set_xlabel("通る人の速さ")
    ax.set_ylabel("1人あたりの平均（秒）"); ax.set_ylim(0, 2.3)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right"); ax.set_title("見える所にいる時間", fontsize=11)
    ax = axs[1]
    for d, c, lb in ((rot, BLUE, "回る3人（既定）"), (sta, GRAY, "止まった3人")):
        v = [x["found"] * 100 for x in d]
        ax.plot(ms, v, "o-", color=c, label=lb)
        for a, b in zip(ms, v):
            if c == BLUE and a == 1:   # 1倍の青の数字は、点線と重ならないよう点の左下に書く
                ax.text(a - 0.04, b - 1.0, f"{b:.2f}", fontsize=8.5, color=c, ha="right", va="top")
                continue
            ax.text(a + (0.06 if a < 3 else -0.06), b + (1.5 if c == GRAY else -3.5), f"{b:.2f}", fontsize=8.5, color=c,
                    ha="left" if a < 3 else "right", va="bottom" if c == GRAY else "top")
    ax.plot(ms, rot[0]["found"] * 100 / ms, ":", color=ORANGE, label="もし速さに反比例するなら")
    ax.set_xticks(ms); ax.set_xticklabels([f"{a:g}倍" for a in ms]); ax.set_xlabel("通る人の速さ")
    ax.set_ylabel("見つかる割合（%、一瞬の決まり）"); ax.set_ylim(0, 100); ax.set_xlim(0.68, 3.15)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left"); ax.set_title("見つかる割合", fontsize=11)
    fig.suptitle(f"速さ2倍で見える所にいる時間はほぼ半分（{out['main']['time_ratio']:.3f}倍）、見つかる割合は{out['main']['found_ratio']:.3f}倍", y=1.02)
    save(fig, f"a{NO}_time_vs_found.png", SRC + "。90度・距離5、刻み0.1秒。道と出る時刻は同じで速さだけを変えた", y=-0.03)

    # ---- 図2：1倍と2倍で見つかるかが入れかわる人（左）と、1倍で見える所にいた時間ごとの2倍で見つかる割合（右） ----
    mm = out["main"]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.5), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    nm = ["両方で\n見つかる", "1倍だけで\n見つかる", "2倍だけで\n見つかる", "どちらでも\n見つからない"]
    v = [mm["found_both"], mm["found_only_1x"], mm["found_only_2x"], mm["found_neither"]]
    ax.bar(np.arange(4), v, 0.6, color=[GRAY, ORANGE, GREEN, LIGHT])
    for xi, vi in enumerate(v):
        ax.text(xi, vi + 80, f"{vi:,}人", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(np.arange(4)); ax.set_xticklabels(nm, fontsize=9)
    ax.set_ylabel("人数（10,000人のうち）"); ax.set_ylim(0, 6800)
    ax.set_title("回る3人：見つかる人が入れかわる", fontsize=11)
    ax = axs[1]
    x = np.arange(len(by_tv))
    v = [b["found2_share"] * 100 for b in by_tv]
    ax.bar(x, v, 0.6, color=BLUE)
    for xi, vi, b in zip(x, v, by_tv):
        ax.text(xi, vi + 1, f"{vi:.2f}%\n（{b['walkers']:,}人）", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([b["tv1_bin"] for b in by_tv], fontsize=8.5)
    ax.set_xlabel("速さ1倍のとき見える所にいた時間（1倍で見つかった人）")
    ax.set_ylabel("速さ2倍でも見つかる割合（%）"); ax.set_ylim(0, 115); ax.set_yticks(range(0, 101, 20))
    ax.set_title("1倍で長くいた人も、2倍では2〜3割が見つからない", fontsize=11)
    fig.suptitle("速さを変えると見張りが向きを変える時刻とのずれが変わり、見つかる人が入れかわる（推測）", y=1.02, fontsize=12)
    save(fig, f"a{NO}_swap.png", SRC + "。回る3人、刻み0.1秒", y=-0.03)

    # ---- 図3：確かめ（刻み0.05秒・通る人の作り直し） ----
    var = [("共通の場（刻み0.1秒）", r1["found"], r2["found"], r1["time_in_view"], r2["time_in_view"]),
           ("刻み0.05秒", dts[0]["found"], dts[1]["found"], dts[0]["time_in_view"], dts[1]["time_in_view"])] + \
          [(f"通る人の種{s['seed']}", s["found1"], s["found2"], s["tv1"], s["tv2"]) for s in seeds]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    yy = np.arange(len(var))[::-1]
    for y, (nm, f1, f2, t1, t2) in zip(yy, var):
        ax.plot(f2 / f1, y + 0.12, "o", color=BLUE, ms=7, label="見つかる割合（2倍÷1倍）" if y == yy[0] else None)
        ax.plot(t2 / t1, y - 0.12, "s", color=ORANGE, ms=7, label="見える所にいる時間（2倍÷1倍）" if y == yy[0] else None)
        ax.text(f2 / f1 - 0.02, y + 0.12, f"{f2 / f1:.3f}", ha="right", va="center", fontsize=8.5)
        ax.text(t2 / t1 + 0.02, y - 0.12, f"{t2 / t1:.3f}", ha="left", va="center", fontsize=8.5)
    ax.axvline(0.5, color=GRAY, lw=0.8, ls=":"); ax.axvline(1.0, color=GRAY, lw=0.8, ls=":")
    ax.set_yticks(yy); ax.set_yticklabels([v[0] for v in var], fontsize=9)
    ax.set_xlim(0.3, 1.1); ax.set_xlabel("速さ2倍の値 ÷ 速さ1倍の値")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.set_title("刻みや通る人を変えても、時間は約0.5倍、見つかる割合は0.96倍前後", pad=28)
    save(fig, f"a{NO}_checks.png", SRC + "。通る人の作り直しは make_walkers(seed=242701〜242705)")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
