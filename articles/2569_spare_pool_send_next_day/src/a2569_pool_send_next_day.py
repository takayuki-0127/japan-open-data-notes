"""2569 まとめた所から1日かけて取り寄せる決まりにすると、拠点に置く予備を何個まで減らせ、待つ日の割合は何%になるのか？（予備の置き分け）

企画148の共通の場（場の種2565）。まとめた所（持ち高の目標208＝場面1 のまとめた S、週1回・届くまで5日）と、
16拠点がそれぞれ手元 s 個を持つ置き方を、1日ずつ進めるシミュレーション（common.simulate の central）で数える。
拠点はその日に使った数をその日の終わりにまとめた所へ頼み、次の日の朝に届く。
減らせる数＝拠点の待つ日が2% 以下になるいちばん小さい s。
場を作り直す確かめだけ make_demand(seed=256901〜256905) を使う。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_demand, need_S, simulate, field_check, round_half_up, _pmf, FIELD_EXPECTED,
                    N_SITES, MU, TARGET, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2569
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画148の共通の場（乱数 seed 2565）"
S_RANGE = range(0, 6)


def formula_wait(s, m=MU):
    """まとめた所が切れなければ、拠点の手元は毎朝 s に戻るので、待つ日＝P(1日の要る数 > s)"""
    return float(1.0 - _pmf(m, int(s)).sum())


def run(dem, Sc, s):
    r = simulate(dem, Sc, central=(Sc, s))
    sh, cs = r["short"], r["central_short"]
    # 前の日にまとめた所が送りきれなかった日（日1〜359 で数える）
    prev_cs = np.broadcast_to(cs[:, :-1, None], sh[:, 1:].shape)
    w = sh[:, 1:]
    return {
        "Sc": int(Sc), "s": int(s), "total": int(Sc + N_SITES * s),
        "wait_sim_pct": 100 * float(sh.mean()), "wait_formula_pct": 100 * formula_wait(s),
        "central_short_pct": 100 * float(cs.mean()),
        "wait_d1_pct": 100 * float(w.mean()),
        "wait_after_cs_share_pct": 100 * float((w & prev_cs).sum() / max(w.sum(), 1)),
        "wait_rate_after_cs_pct": 100 * float(w[prev_cs].mean()) if prev_cs.any() else None,
        "wait_rate_after_ok_pct": 100 * float(w[~prev_cs].mean()),
        "any_site_wait_pct": 100 * float(sh.any(axis=2).mean()),
        "runs_over_2pct": int((sh.mean(axis=(1, 2)) > TARGET).sum()),
        "wait_by_weekday_pct": [100 * float(sh[:, np.arange(sh.shape[1]) % 7 == d].mean()) for d in range(7)],
        "central_short_by_weekday_pct": [100 * float(cs[:, np.arange(cs.shape[1]) % 7 == d].mean()) for d in range(7)],
    }, sh


def smallest_s(rows, target_pct):
    ok = [r["s"] for r in rows if r["wait_sim_pct"] <= target_pct]
    return min(ok) if ok else None


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    dem = make_demand()
    S1, Sp = need_S(MU), need_S(MU * N_SITES)
    rows = []
    for s in S_RANGE:
        r, _ = run(dem, Sp, s)
        rows.append(r)
    s_star = smallest_s(rows, 100 * TARGET)
    star = rows[s_star]
    out["main"] = {
        "S_site_sep": S1, "S_sep_total": S1 * N_SITES, "S_pool": Sp, "Sc": Sp, "s_star": s_star,
        "wait_sim_pct": star["wait_sim_pct"], "wait_formula_pct": star["wait_formula_pct"],
        "central_short_pct": star["central_short_pct"], "total": star["total"],
        "less_than_sep": S1 * N_SITES - star["total"], "more_than_pool": star["total"] - Sp,
        "detail_s_star": star,
    }
    out["by_s"] = rows

    # 確かめ1：まとめた所の持ち高を1割増減（s=2〜4）
    robust = []
    for f in (0.9, 1.0, 1.1):
        Sc = int(round_half_up(Sp * f, 0))
        for s in (2, 3, 4):
            r = rows[s] if f == 1.0 else run(dem, Sc, s)[0]
            robust.append({"Sc_factor": f, **{k: r[k] for k in ("Sc", "s", "total", "wait_sim_pct", "wait_formula_pct",
                                                                   "central_short_pct", "runs_over_2pct")}})
    out["robust_Sc"] = robust
    # 確かめ2：上限1%・5%
    out["target"] = {f"{t}%": smallest_s(rows, t) for t in (1, 2, 5)}
    # 確かめ3：場を作り直す（s=s_star）
    reseed = []
    for k in range(1, 6):
        d2 = make_demand(seed=NO * 100 + k)
        r, _ = run(d2, Sp, s_star)
        r4, _ = run(d2, Sp, s_star + 1)          # レビューで足した：1個多い手元でも確かめる
        reseed.append({"seed": NO * 100 + k, **{kk: r[kk] for kk in ("wait_sim_pct", "central_short_pct", "runs_over_2pct")},
                       "over_2pct": r["wait_sim_pct"] > 100 * TARGET,
                       "wait_sim_pct_s_plus1": r4["wait_sim_pct"]})
        del d2
    out["reseed"] = reseed
    out["reseed_over_2pct_count"] = int(sum(r["over_2pct"] for r in reseed))
    # レビューで足した：共通の場と作り直した5通り、合わせて6つの場（各1,000回）の平均
    six = [star["wait_sim_pct"]] + [r["wait_sim_pct"] for r in reseed]
    six4 = [rows[s_star + 1]["wait_sim_pct"]] + [r["wait_sim_pct_s_plus1"] for r in reseed]
    out["six_fields"] = {"s": s_star, "wait_mean_pct": float(np.mean(six)), "wait_min_pct": float(min(six)),
                         "wait_max_pct": float(max(six)), "over_2pct_count": int(sum(v > 100 * TARGET for v in six)),
                         "s_plus1": s_star + 1, "wait_mean_pct_s_plus1": float(np.mean(six4)),
                         "wait_max_pct_s_plus1": float(max(six4))}

    # 書き出し
    with open(RES / "by_s.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["s", "total", "wait_sim_pct", "wait_formula_pct", "central_short_pct", "wait_after_cs_share_pct",
                    "wait_rate_after_cs_pct", "wait_rate_after_ok_pct", "any_site_wait_pct", "runs_over_2pct"])
        for r in rows:
            w.writerow([r["s"], r["total"], f"{r['wait_sim_pct']:.6f}", f"{r['wait_formula_pct']:.6f}", f"{r['central_short_pct']:.6f}",
                        f"{r['wait_after_cs_share_pct']:.6f}", f"{r['wait_rate_after_cs_pct']:.6f}", f"{r['wait_rate_after_ok_pct']:.6f}",
                        f"{r['any_site_wait_pct']:.6f}", r["runs_over_2pct"]])
    with open(RES / "robust.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Sc_factor", "Sc", "s", "total", "wait_sim_pct", "wait_formula_pct", "central_short_pct", "runs_over_2pct"])
        for r in robust:
            w.writerow([r["Sc_factor"], r["Sc"], r["s"], r["total"], f"{r['wait_sim_pct']:.6f}", f"{r['wait_formula_pct']:.6f}",
                        f"{r['central_short_pct']:.6f}", r["runs_over_2pct"]])
    with open(RES / "reseed.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "wait_sim_pct", "central_short_pct", "runs_over_2pct", "over_2pct", "wait_sim_pct_s_plus1"])
        for r in reseed:
            w.writerow([r["seed"], f"{r['wait_sim_pct']:.6f}", f"{r['central_short_pct']:.6f}", r["runs_over_2pct"], r["over_2pct"],
                        f"{r['wait_sim_pct_s_plus1']:.6f}"])
    with open(DATA / "wait_by_weekday.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["weekday", "wait_sim_pct_s3", "central_short_pct"])
        for d in range(7):
            w.writerow([d, f"{star['wait_by_weekday_pct'][d]:.6f}", f"{star['central_short_by_weekday_pct'][d]:.6f}"])
    with open(DATA / "totals.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["way", "central", "sites", "total"])
        w.writerow(["分けて置く", 0, S1 * N_SITES, S1 * N_SITES])
        w.writerow([f"まとめた所から取り寄せる（拠点{s_star}個）", Sp, N_SITES * s_star, star["total"]])
        w.writerow(["1か所にまとめる", Sp, 0, Sp])

    # 図1：拠点の手元 s と待つ日の割合
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    xs = [r["s"] for r in rows]
    ax.plot(xs, [r["wait_sim_pct"] for r in rows], "o-", color=BLUE, label="シミュレーション（360日を1,000回）")
    ax.plot(xs, [r["wait_formula_pct"] for r in rows], "s--", color=ORANGE, label="式：まとめた所が切れない場合")
    ax.axhline(2, color=GRAY, lw=1)
    ax.text(5.0, 2.1, "2%", color=GRAY, va="bottom", ha="center", fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("拠点の手元 s（個）")
    ax.set_ylabel("待つ日の割合（%、目盛りは対数）")
    for r in rows:
        ax.annotate(f"{round_half_up(r['wait_sim_pct'], 2):.2f}%", (r["s"], r["wait_sim_pct"]), textcoords="offset points",
                    xytext=(6, 6), fontsize=8, color=BLUE)
    ax.set_title("拠点の手元を減らしたときの待つ日（まとめた所の持ち高208）")
    ax.legend(fontsize=9, loc="lower left", frameon=False)
    save(fig, f"a{NO}_wait_by_s.png", SRC)

    # 図2：予備の合計
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    labels = ["分けて置く\n（拠点17個×16）", f"まとめた所から取り寄せる\n（208＋拠点{s_star}個×16）", "1か所にまとめる\n（208）"]
    cen = [0, Sp, Sp]
    site = [S1 * N_SITES, N_SITES * s_star, 0]
    y = np.arange(3)[::-1]
    ax.barh(y, cen, color=BLUE, label="まとめた所")
    ax.barh(y, site, left=cen, color=ORANGE, label="拠点の手元")
    for yi, c_, s_ in zip(y, cen, site):
        ax.text(c_ + s_ + 4, yi, f"{c_ + s_}個", va="center", fontsize=10)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 320)
    ax.set_xlabel("予備の合計（個）")
    ax.set_title("3つの置き方の予備の合計")
    ax.legend(fontsize=9, frameon=False, loc="lower right")
    save(fig, f"a{NO}_totals.png", SRC)

    # 図3：曜日ごとの待つ日と、まとめた所が送りきれなかった日
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    d = np.arange(7)
    ax.bar(d - 0.2, star["wait_by_weekday_pct"], width=0.4, color=BLUE, label=f"拠点の待つ日（s＝{s_star}）")
    ax.bar(d + 0.2, star["central_short_by_weekday_pct"], width=0.4, color=ORANGE, label="まとめた所が送りきれなかった日")
    ax.axhline(star["wait_formula_pct"], color=GRAY, lw=1, ls="--")
    ax.text(6.5, star["wait_formula_pct"], f"式 {round_half_up(star['wait_formula_pct'], 2):.2f}%", color=GRAY, fontsize=8, va="bottom", ha="right")
    ax.set_xticks(d, [f"曜日{i}" for i in d])
    ax.set_ylabel("割合（%）")
    ax.set_title("曜日（日 mod 7）ごとの割合。頼む日は曜日0、届く日は曜日5")
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    save(fig, f"a{NO}_by_weekday.png", SRC)

    out["run_sec"] = round(time.time() - t0, 1)
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in out.items() if k != "run_sec"}, f, ensure_ascii=False, indent=1)
    print(json.dumps({"field_ok": out["field_check"]["all_equal"], "main": {k: v for k, v in out["main"].items() if k != "detail_s_star"},
                      "target": out["target"], "reseed_over": out["reseed_over_2pct_count"]}, ensure_ascii=False))
    print("sec", out["run_sec"])


if __name__ == "__main__":
    main()
