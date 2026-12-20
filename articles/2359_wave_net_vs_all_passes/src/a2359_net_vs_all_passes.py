"""2359 追い越しの数をゴールの順と出た順の入れかわりで数えると、途中で抜いて抜き返された分をどれだけ見落とすのか？
企画130の共通の場（場の種2349）。基本（3組・5分・速い組から）と一斉（1組・0分）。
途中の追い越し＝区間ごとの入れかわりを10区間で足したもの（共通の場の追い越しの数）。
出た順とゴールの順の入れかわり＝inversions(T[:,0], T[:,-1])。見落とす割合＝1−入れかわり÷途中の追い越し。"""
import json, time
import numpy as np
from common import *

NO = 2359
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の走る催し、共通の場（3,000人・200回、乱数 seed 2349）"
ONE = dict(groups=1, interval_min=0.0, fast_first=True)
BASE3 = dict(groups=3, interval_min=5.0, fast_first=True)
PAIR_EVENTS = 20          # 2人の組ごとの入れかわりの回数は、最初の20回で数える（1回に約450万組）


def summ(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "q10": float(q_inv(x, .1)), "q50": float(q_inv(x, .5)), "q90": float(q_inv(x, .9))}


def sim(z, e, u, w, groups, interval_min, fast_first=True, km_lsd=KM_LSD):
    """simulate と同じ作りで、1kmごとの振れの大きさ km_lsd だけを変えられるもの（km_lsd=0.05 なら simulate と同じ）"""
    p, d, pk = paces(z, e, w, km_lsd=km_lsd)
    g = make_groups(d, groups, "count")
    t0 = line_cross(g, u, groups, interval_min, fast_first, LINE_RATE)
    T, a, b, delay = run_course(t0, pk, NARROW_KM, NARROW_GAP, True)
    return T, overtakes(T, NARROW_KM)


def run(field, km_lsd=KM_LSD, **kw):
    tot, net, sec = [], [], []
    for z, e, u, w in field:
        T, ot = sim(z, e, u, w, km_lsd=km_lsd, **kw)
        tot.append(int(ot.sum())); net.append(inversions(T[:, 0], T[:, -1])); sec.append(ot)
    tot, net = np.array(tot), np.array(net)
    return {"total": tot, "net": net, "sec": np.array(sec)}


def row(name, r):
    return {"variant": name, "total": float(r["total"].mean()), "net": float(r["net"].mean()),
            "missed": float(r["total"].mean() - r["net"].mean()),
            "missed_share_mean_of_event": float(np.mean(1 - r["net"] / r["total"])),
            "missed_share_of_means": float(1 - r["net"].mean() / r["total"].mean())}


def pair_swaps(T):
    """2人の組（約450万組）ごとに、11地点のとなりどうしで前後が入れかわった回数を数え、回数ごとの組の数を返す"""
    n = T.shape[0]
    iu, ju = np.triu_indices(n, 1)
    iu = iu.astype(np.int32); ju = ju.astype(np.int32)
    sw = np.zeros(len(iu), dtype=np.int8)
    prev = T[iu, 0] < T[ju, 0]
    for k in range(1, KM + 1):
        cur = T[iu, k] < T[ju, k]
        sw += (cur != prev); prev = cur
    return np.bincount(sw, minlength=KM + 1)


def main():
    t0 = time.time()
    got = field_check_rounded()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", round(time.time() - t0, 1))
    field = list(iter_field())

    # ---- 主な比べ ----
    rb = run(field, **BASE3); r1 = run(field, **ONE)
    main_ = {}
    for key, r, nm in (("base", rb, "基本（3組・5分おき・速い組から）"), ("one", r1, "一斉")):
        sh = 1 - r["net"] / r["total"]
        main_[key] = {"name": nm, "total": summ(r["total"]), "net": summ(r["net"]), "missed": summ(r["total"] - r["net"]),
                      "missed_share_pct": {k: 100 * v for k, v in summ(sh).items()},
                      "missed_share_of_means_pct": 100 * float(1 - r["net"].mean() / r["total"].mean()),
                      "total_by_section_mean": r["sec"].mean(axis=0).tolist()}
    main_["events"] = EVENTS
    print("main", round(time.time() - t0, 1))

    # ---- 2人の組ごとの入れかわりの回数（最初の20回） ----
    sw = {}
    for key, kw in (("base", BASE3), ("one", ONE)):
        cnt = np.zeros(KM + 1, dtype=np.int64)
        chk_tot = chk_net = 0
        for z, e, u, w in field[:PAIR_EVENTS]:
            T, ot = sim(z, e, u, w, **kw)
            c = pair_swaps(T); cnt += c
            chk_tot += int(ot.sum()) - int((c * np.arange(KM + 1)).sum())          # 0になるはず
            chk_net += inversions(T[:, 0], T[:, -1]) - int(c[1::2].sum())           # 0になるはず
        m = cnt / PAIR_EVENTS
        ever = float(m[1:].sum())
        sw[key] = {"pairs_by_swaps_mean": m.tolist(), "pairs_ever_swapped_mean": ever,
                   "pairs_swapped_even_times_mean": float(m[2::2].sum()), "pairs_swapped_odd_times_mean": float(m[1::2].sum()),
                   "pairs_swapped_2plus_mean": float(m[2:].sum()),
                   "share_of_ever_swapped_pct": {f"{k}": float(100 * m[k] / ever) for k in range(1, KM + 1)},
                   "check_sum_swaps_minus_total": chk_tot, "check_odd_minus_net": chk_net}
        print("pairs", key, round(time.time() - t0, 1))
    sw["events"] = PAIR_EVENTS
    main_["pair_swaps_first20"] = sw
    out["main"] = main_

    # ---- 確かめ：1kmごとの振れ、組の数6、場を作り直す ----
    rob = [row("基本（主な比べ、振れ0.05）", rb), row("一斉（主な比べ、振れ0.05）", r1)]
    kl_rows = []
    for kl in (0.0, 0.025, 0.05, 0.10):
        for key, kw, nm in (("base", BASE3, "基本"), ("one", ONE, "一斉")):
            r = (rb if key == "base" else r1) if kl == 0.05 else run(field, km_lsd=kl, **kw)
            x = row(f"{nm}・1kmごとの振れ{kl:g}", r); x["km_lsd"] = kl; kl_rows.append(x)
            if kl != 0.05:
                rob.append(x)
        print("km_lsd", kl, round(time.time() - t0, 1))
    rob.append(row("6組・5分おき", run(field, groups=6, interval_min=5.0))); print("g6", round(time.time() - t0, 1))
    for k in range(1, 6):
        sd = NO * 100 + k
        f2 = list(iter_field(seed=sd))
        rob.append(row(f"場の種{sd}（基本）", run(f2, **BASE3))); print(sd, round(time.time() - t0, 1))
        del f2
    out["robust"] = rob
    out["by_km_lsd"] = kl_rows

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    ks = ["variant", "total", "net", "missed", "missed_share_mean_of_event", "missed_share_of_means"]
    with open(RES / "robust.csv", "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for r in rob:
            f.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")
    with open(RES / "by_section.csv", "w", encoding="utf-8") as f:
        f.write("section,km_from,km_to,overtakes_base,overtakes_one\n")
        for k in range(KM):
            f.write(f"{k},{k},{k + 1},{main_['base']['total_by_section_mean'][k]:.3f},{main_['one']['total_by_section_mean'][k]:.3f}\n")
    with open(DATA / "pairs_by_swaps.csv", "w", encoding="utf-8") as f:
        f.write("swaps,pairs_base_mean,pairs_one_mean\n")
        for k in range(KM + 1):
            f.write(f"{k},{sw['base']['pairs_by_swaps_mean'][k]:.3f},{sw['one']['pairs_by_swaps_mean'][k]:.3f}\n")
    with open(DATA / "missed_by_km_lsd.csv", "w", encoding="utf-8") as f:
        f.write("km_lsd,setting,total,net,missed_share_mean_of_event\n")
        for r in kl_rows:
            f.write(f"{r['km_lsd']:g},{r['variant'].split('・')[0]},{r['total']:.3f},{r['net']:.3f},{r['missed_share_mean_of_event']:.6f}\n")
    with open(DATA / "runs_total_net.csv", "w", encoding="utf-8") as f:
        f.write("event,total_base,net_base,total_one,net_one\n")
        for i in range(EVENTS):
            f.write(f"{i + 1},{rb['total'][i]},{rb['net'][i]},{r1['total'][i]},{r1['net'][i]}\n")

    # ---- 図1：途中の追い越しと、出た順とゴールの順の入れかわり ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(2); wdt = 0.36
    tv = [main_["base"]["total"]["mean"], main_["one"]["total"]["mean"]]
    nv = [main_["base"]["net"]["mean"], main_["one"]["net"]["mean"]]
    shv = [main_["base"]["missed_share_pct"]["mean"], main_["one"]["missed_share_pct"]["mean"]]
    ax.bar(x - wdt / 2, tv, wdt, color=BLUE, label="途中の追い越し（区間ごとに足す）")
    ax.bar(x + wdt / 2, nv, wdt, color=ORANGE, label="出た順とゴールの順の入れかわり")
    for xi, a1, a2, s in zip(x, tv, nv, shv):
        ax.text(xi - wdt / 2, a1 * 1.015, f"{a1:,.0f}", ha="center", fontsize=8.5)
        ax.text(xi + wdt / 2, a2 * 1.015, f"{a2:,.0f}", ha="center", fontsize=8.5)
        ax.text(xi, max(a1, a2) * 1.2, f"見落とし {round_half_up(s, 2):.2f}%", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["基本（3組・5分おき・速い組から）", "一斉"])
    ax.set_ylabel("2人の組の数（200回の平均）"); ax.set_ylim(0, max(tv) * 1.35)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e4:,.0f}万"))
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("ゴールの順と出た順で数えると、途中の追い越しの一部が消える")
    save(fig, f"a{NO}_total_vs_net.png", SRC + "。見落とし＝1−入れかわり÷途中の追い越し（1回ごとの平均）")

    # ---- 図2：2人の組が入れかわった回数 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    kk = np.arange(1, 6); wdt = 0.38
    vb = [sw["base"]["share_of_ever_swapped_pct"][str(k)] for k in kk]
    vo = [sw["one"]["share_of_ever_swapped_pct"][str(k)] for k in kk]
    ax.bar(kk - wdt / 2, vb, wdt, color=BLUE, label="基本")
    ax.bar(kk + wdt / 2, vo, wdt, color=GRAY, label="一斉")
    for xi, a1, a2 in zip(kk, vb, vo):
        ax.text(xi - wdt / 2, a1 + 1.2, f"{round_half_up(a1, 2):.2f}%", ha="center", fontsize=7.5)
        ax.text(xi + wdt / 2, a2 + 1.2, f"{round_half_up(a2, 2):.2f}%", ha="center", fontsize=7.5)
    ax.set_xticks(kk); ax.set_xticklabels([f"{k}回" for k in kk])
    ax.set_xlabel("その2人が途中で前後を入れかえた回数（11地点のとなりどうしで数えた）")
    ax.set_ylabel("一度でも入れかわった組に占める割合（%）"); ax.set_ylim(0, max(vb + vo) * 1.15)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("2回（抜いて抜き返す）は、ゴールの順では入れかわりに出ない")
    save(fig, f"a{NO}_pairs_by_swaps.png", SRC + f"。最初の{PAIR_EVENTS}回で数えた。6回以上は図から外した")

    # ---- 図3：1kmごとの振れと見落とす割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for key, c, nm in (("基本", BLUE, "基本"), ("一斉", GRAY, "一斉")):
        rr = [r for r in kl_rows if r["variant"].startswith(key)]
        xs = [r["km_lsd"] for r in rr]; ys = [100 * r["missed_share_mean_of_event"] for r in rr]
        ax.plot(xs, ys, "o-", color=c, label=nm)
        for xv, yv in zip(xs, ys):
            ax.text(xv, yv + 1.2, f"{round_half_up(yv, 2):.2f}%", ha="center", fontsize=8)
    ax.set_xticks([0, 0.025, 0.05, 0.10]); ax.set_xticklabels(["0", "0.025", "0.05\n（共通の場）", "0.10"])
    ax.set_xlabel("1kmごとの振れの大きさ（区間の速さ＝本当の速さ×exp(振れ×w)）")
    ax.set_ylabel("見落とす割合（%）"); ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("1kmごとの振れがなければ、見落としは0になる")
    save(fig, f"a{NO}_missed_by_km_lsd.png", SRC + "。200回の平均", y=-0.08)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
