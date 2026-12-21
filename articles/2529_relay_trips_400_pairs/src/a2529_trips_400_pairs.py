"""2529 出す所20か所と届け先20か所を全部の組で直接結ぶと400の組になるのに、中継の拠点1か所を通すと、1日の便の数は何分の1になるのか？（中継の拠点）

企画145の共通の場（場の種2529）。決まった時刻の便・要るだけの台数・積みかえ4時間。
直接（400組）と中継の拠点1か所（出す所→拠点20区間＋拠点→届け先20区間）の1日の便の数を比べる。
確かめ：出す所・届け先を5・10・30か所に変える、場を作り直す（seed 252901〜252905）、拠点2か所。
この場面は場面の乱数を使わない（場を作り直す確かめだけ make_field(seed=2529×100+k)）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, round_half_up, simulate, field_check, hubs_two, centers, FIELD_EXPECTED, CAP, N_DAYS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

SRC = "出典：作成者が置いた架空のデータ（記事2529）。企画145の共通の場、乱数 seed 2529"


def per_day_trips(F, mode, hubs=None):
    """日ごとの便の数（決まった時刻の便・要るだけの台数。区間ごと・日ごとに ceil(荷の数÷40)）"""
    days = F["days"]
    if mode == "direct":
        n = F["n"]
        return np.ceil(n / CAP).sum(1), (n > 0).sum(1)
    H = centers(F)[2][None, :] if hubs is None else np.asarray(hubs, float)
    nh = H.shape[0]; no, nd = F["n_orig"], F["n_dest"]
    hub_of_d = np.argmin(np.hypot(F["dest"][:, None, 0] - H[None, :, 0], F["dest"][:, None, 1] - H[None, :, 1]), axis=1)
    h = hub_of_d[F["d"]]
    # 区間1：出す所の18時の便（できた日）。区間2：拠点の翌日3時の便（積みかえ4時間ならどの荷もできた日の翌日3時）
    l1 = F["day"] * (no * nh) + F["o"] * nh + h
    l2 = F["day"] * (nh * nd) + h * nd + F["d"]
    c1 = np.bincount(l1, minlength=days * no * nh).reshape(days, no * nh)
    c2 = np.bincount(l2, minlength=days * nh * nd).reshape(days, nh * nd)
    return np.ceil(c1 / CAP).sum(1) + np.ceil(c2 / CAP).sum(1), (c1 > 0).sum(1) + (c2 > 0).sum(1)


def compare(F, hubs=None):
    a = simulate(F, "direct"); b = simulate(F, "relay", hubs=hubs)
    d = F["days"]; items = F["t"].size
    nl = F["n_orig"] * F["n_dest"]
    nh = 1 if hubs is None else len(hubs)
    return {"n_orig": F["n_orig"], "n_dest": F["n_dest"], "pairs": nl, "relay_legs": nh * F["n_orig"] + F["n_dest"],
            "items_per_day": items / d,
            "direct_trips_per_day": a["trips"] / d, "relay_trips_per_day": b["trips"] / d,
            "ratio_direct_over_relay": a["trips"] / b["trips"],
            "direct_load": a["load"], "relay_load": b["load"],
            "lower_direct_per_day": items / d / CAP, "lower_relay_per_day": 2 * items / d / CAP}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    m = compare(F)
    # 日ごとの内わけ（作りどおりの数え方で数え直し、simulate の便の数と一致するか）
    td, ad = per_day_trips(F, "direct"); tr, ar = per_day_trips(F, "relay")
    m["direct_trips_check_equal"] = bool(td.sum() == simulate(F, "direct")["trips"])
    m["relay_trips_check_equal"] = bool(tr.sum() == simulate(F, "relay")["trips"])
    m["direct_active_pairs_per_day"] = float(ad.mean())          # 荷のある組（＝少なくとも1便）
    m["direct_extra_trucks_per_day"] = float((td - ad).mean())   # 40個を超えて2台目以降に出る便
    m["direct_pairs_zero_share"] = float(1 - ad.mean() / 400)    # 荷が0の組と日の割合
    m["relay_active_legs_per_day"] = float(ar.mean())
    m["relay_extra_trucks_per_day"] = float((tr - ar).mean())
    m["direct_trips_day_min_max"] = [int(td.min()), int(td.max())]
    m["relay_trips_day_min_max"] = [int(tr.min()), int(tr.max())]
    m["ratio_day_min_max"] = [float((td / tr).min()), float((td / tr).max())]
    m["pairs_over_legs"] = 400 / 40
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ：出す所・届け先の数 ----
    sizes = []
    for k in (5, 10, 20, 30):
        G = F if k == 20 else make_field(n_orig=k, n_dest=k)
        r = compare(G); r["variant"] = f"出す所・届け先 {k}か所"; r["pairs_over_legs"] = r["pairs"] / r["relay_legs"]
        sizes.append(r)
    out["by_size"] = sizes
    # ---- 確かめ：場を作り直す ----
    remake = []
    for k in range(1, 6):
        G = make_field(seed=2529 * 100 + k)
        r = compare(G); r["seed"] = 2529 * 100 + k; remake.append(r)
    out["remake"] = remake
    out["remake_ratio_min_max"] = [min(r["ratio_direct_over_relay"] for r in remake), max(r["ratio_direct_over_relay"] for r in remake)]
    # ---- 確かめ：拠点2か所 ----
    two = compare(F, hubs=hubs_two(F)); two["relay_legs"] = 2 * 20 + 20
    out["two_hubs"] = two
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2529_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows, keys):
        with open(path, "w", encoding="utf-8") as f:
            f.write(",".join(keys) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in keys) + "\n")
    keys = ["n_orig", "n_dest", "pairs", "relay_legs", "items_per_day", "direct_trips_per_day", "relay_trips_per_day",
            "ratio_direct_over_relay", "direct_load", "relay_load", "lower_direct_per_day", "lower_relay_per_day"]
    wcsv(RES / "by_size.csv", sizes, ["variant"] + keys + ["pairs_over_legs"])
    wcsv(RES / "remake.csv", remake, ["seed"] + keys)
    with open(DATA / "trips_by_day.csv", "w", encoding="utf-8") as f:
        f.write("day,items,direct_trips,direct_active_pairs,relay_trips,relay_active_legs\n")
        items = F["n"].sum(1)
        for i in range(F["days"]):
            f.write(f"{i + 1},{items[i]},{int(td[i])},{int(ad[i])},{int(tr[i])},{int(ar[i])}\n")

    # ---- 図1：直接と中継の1日の便の数（内わけと下限） ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.array([0, 1])
    base = [m["direct_active_pairs_per_day"], m["relay_active_legs_per_day"]]
    extra = [m["direct_extra_trucks_per_day"], m["relay_extra_trucks_per_day"]]
    ax.bar(x, base, color=[ORANGE, BLUE], width=0.5, label="荷のある組・区間ごとの1台目")
    ax.bar(x, extra, bottom=base, color=[LIGHT, LIGHT], width=0.5, label="40個を超えて出る2台目以降")
    low = [m["lower_direct_per_day"], m["lower_relay_per_day"]]
    for xi, lv in zip(x, low):
        ax.plot([xi - 0.32, xi + 0.32], [lv, lv], color=INK, ls="--", lw=1.2)
        ax.text(xi + 0.34, lv, f"下限 {round_half_up(lv, 2):.2f}", va="center", fontsize=8.5, color=INK)
    tot = [m["direct_trips_per_day"], m["relay_trips_per_day"]]
    for xi, v in zip(x, tot):
        ax.text(xi, v + 6, f"{round_half_up(v, 3):.3f}便", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(["直接（400組）", "中継の拠点1か所\n（20＋20＝40区間）"])
    ax.set_xlim(-0.6, 1.9); ax.set_ylim(0, max(tot) * 1.15)
    ax.set_ylabel("1日の便の数（90日の平均）")
    ax.set_title(f"中継で便の数は {round_half_up(m['ratio_direct_over_relay'], 3):.3f}分の1（400÷40＝10分の1 ではない）", fontsize=12)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    save(fig, "a2529_trips_direct_vs_relay.png", SRC + "。下限＝1日の荷÷40（中継は2区間分）")

    # ---- 図2：出す所・届け先の数と比 ----
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ks = [r["n_orig"] for r in sizes]
    ax.plot(ks, [r["ratio_direct_over_relay"] for r in sizes], "o-", color=BLUE, label="直接の便の数÷中継の便の数（シミュレーション）")
    ax.plot(ks, [r["pairs_over_legs"] for r in sizes], "s--", color=GRAY, label="組の数÷中継の区間の数（k×k÷2k）")
    for k, r in zip(ks, sizes):
        ax.text(k, r["ratio_direct_over_relay"] - 0.9, f"{round_half_up(r['ratio_direct_over_relay'], 3):.3f}", ha="center", fontsize=9, color=BLUE)
    ax.set_xticks(ks); ax.set_xticklabels([f"{k}か所\n（{k * k}組）" for k in ks])
    ax.set_xlabel("出す所・届け先の数（同じ数ずつ）"); ax.set_ylabel("何分の1か")
    ax.set_ylim(0, 16)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.set_title("組の数は掛け算で増えても、便の数の比はゆっくりしか開かない", fontsize=12)
    save(fig, "a2529_ratio_by_size.png", SRC + "。出す所・届け先の数だけ変えて場を作り直した", y=-0.07)

    # ---- 図3：日ごとの便の数 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    dd = np.arange(1, F["days"] + 1)
    ax.plot(dd, td, color=ORANGE, lw=1.3, label="直接")
    ax.plot(dd, tr, color=BLUE, lw=1.3, label="中継の拠点1か所")
    ax.set_xlim(1, F["days"]); ax.set_ylim(0, td.max() * 1.15)
    ax.set_xlabel("日（荷ができた日）"); ax.set_ylabel("その日の荷を運ぶ便の数")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title(f"荷ができた日ごとの比は {round_half_up(m['ratio_day_min_max'][0], 2):.2f}〜{round_half_up(m['ratio_day_min_max'][1], 2):.2f}分の1", fontsize=12)
    save(fig, "a2529_trips_by_day.png", SRC + "。中継の便はその日の荷を運ぶ2区間分（拠点を出るのは翌日3時）")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
