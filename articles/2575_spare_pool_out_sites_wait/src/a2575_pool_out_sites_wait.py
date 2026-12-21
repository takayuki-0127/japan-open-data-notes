"""2575 まとめた所から送る決まりで、まとめた所の予備が切れると、16拠点のうち何か所が同時に待つ日が360日で何日出るのか？（予備の置き分け）

企画148の共通の場（場の種2565）。場面5（2569）と同じ決まり：まとめた所は持ち高208（1か所にまとめたときの S）を週1回・5日で補充。
各拠点は手元3個（場面5 の答え）を持ち、その日に使った数をその日の終わりにまとめた所へ頼む。まとめた所は手元から送り、次の日の朝に届く。
送れなかった分は次の日から送る（送る順は日ごとに回る）。common.simulate(central=(208, 3)) を使う。
「まとめた所の予備が切れた日」＝その日の終わりに送れなかった分が残った日。その次の日に待つ拠点の数ごとの日数と、
全部の日での待つ拠点の数ごとの日数（どちらも360日あたり、1,000回の平均）を数える。
確かめ：拠点の手元2・4、まとめた所の持ち高を1割増減（187・229）、届くまで3・10日（まとめた所の持ち高はその日数の式の S）、
場を作り直す（make_demand(seed=257501〜257505)）。場面の種（2575）はこれだけに使う。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_demand, need_S, short_rate, short_days, simulate, field_check, _pmf, FIELD_EXPECTED,
                    N_SITES, MU, LEAD, WARM, DAYS, YEARS, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2575
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画148の共通の場（乱数 seed 2565）"


def measure(dem, Sc, s, lead=LEAD):
    r = simulate(dem, Sc, lead=lead, central=(Sc, s))
    sh, cs = r["short"], r["central_short"]
    Y = dem.shape[0]
    w = sh.sum(axis=2)                                   # その日に待つ拠点の数
    nxt = np.zeros_like(cs); nxt[:, 1:] = cs[:, :-1]      # まとめた所が切れた日の次の日
    h_all = np.bincount(w.ravel(), minlength=N_SITES + 1) / Y
    h_nxt = np.bincount(w[nxt].ravel(), minlength=N_SITES + 1) / Y
    other = ~nxt
    return {
        "Sc": int(Sc), "s": int(s), "lead": int(lead), "total": int(Sc + N_SITES * s),
        "site_wait_pct": 100 * float(sh.mean()),
        "central_short_days_per360": float(cs.sum(axis=1).mean()), "central_short_pct": 100 * float(cs.mean()),
        "next_days_per360": float(nxt.sum(axis=1).mean()),
        "runs_with_central_short_pct": 100 * float((cs.sum(axis=1) > 0).mean()),
        "days_ge1_per360": float((w >= 1).sum(axis=1).mean()), "days_ge2_per360": float((w >= 2).sum(axis=1).mean()),
        "days_ge4_per360": float((w >= 4).sum(axis=1).mean()), "days_ge8_per360": float((w >= 8).sum(axis=1).mean()),
        "max_wait_sites": int(w.max()),
        "mean_wait_sites_next_day": float(w[nxt].mean()) if nxt.any() else 0.0,
        "mean_wait_sites_other_days": float(w[other].mean()),
        "ge4_share_on_next_days_pct": 100 * float((w[nxt] >= 4).sum() / max((w >= 4).sum(), 1)),
        "hist_all_per360": [float(v) for v in h_all], "hist_next_per360": [float(v) for v in h_nxt],
    }, w, cs


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    dem = make_demand()
    Sp = need_S(MU * N_SITES)
    m, w, cs = measure(dem, Sp, 3)
    pool_short = short_days(dem.sum(axis=2), Sp)
    m["central_short_equals_pool_short"] = bool(np.array_equal(cs, pool_short))
    m["pool_short_pct"] = 100 * float(pool_short.mean())
    m["site_wait_formula_pct"] = 100 * float(1 - _pmf(MU, 3).sum())
    hn = m["hist_next_per360"]
    m["next_by_group"] = {"0": hn[0], "1": hn[1], "2": hn[2], "3": hn[3], "4": hn[4], "5+": float(sum(hn[5:]))}
    out["main"] = m
    print("main", round(time.time() - t0, 1))

    # ---- 確かめ ----
    var_defs = [("主な比べ（手元3・持ち高208・届くまで5日）", dict(Sc=Sp, s=3)),
                ("拠点の手元2", dict(Sc=Sp, s=2)), ("拠点の手元4", dict(Sc=Sp, s=4)),
                ("まとめた所の持ち高1割減（187）", dict(Sc=int(round(Sp * 0.9)), s=3)),
                ("まとめた所の持ち高1割増（229）", dict(Sc=int(round(Sp * 1.1)), s=3)),
                (f"届くまで3日（持ち高{need_S(MU * N_SITES, lead=3)}）", dict(Sc=need_S(MU * N_SITES, lead=3), s=3, lead=3)),
                (f"届くまで10日（持ち高{need_S(MU * N_SITES, lead=10)}）", dict(Sc=need_S(MU * N_SITES, lead=10), s=3, lead=10))]
    var = []
    for name, kw in var_defs:
        mm = m if name.startswith("主な") else measure(dem, **kw)[0]
        row = {"variant": name}
        for kk in ["Sc", "s", "lead", "total", "site_wait_pct", "central_short_days_per360", "next_days_per360",
                   "days_ge4_per360", "days_ge8_per360", "max_wait_sites", "mean_wait_sites_next_day",
                   "mean_wait_sites_other_days", "runs_with_central_short_pct"]:
            row[kk] = mm[kk]
        var.append(row)
    out["variants"] = var
    print("variants", round(time.time() - t0, 1))

    rs = []
    for kk in range(1, 6):
        d2 = make_demand(seed=NO * 100 + kk)
        mm = measure(d2, Sp, 3)[0]
        rs.append({"seed": NO * 100 + kk, "central_short_days_per360": mm["central_short_days_per360"],
                   "days_ge4_per360": mm["days_ge4_per360"], "days_ge8_per360": mm["days_ge8_per360"],
                   "max_wait_sites": mm["max_wait_sites"], "site_wait_pct": mm["site_wait_pct"]})
        del d2
    out["reseed"] = rs
    print("robust", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[c]:.6f}" if isinstance(x[c], float) else str(x[c]) for c in ks) + "\n")
    wcsv(RES / "variants.csv", var)
    wcsv(RES / "reseed.csv", rs)
    hist = [{"wait_sites": i, "all_days_per360": m["hist_all_per360"][i], "next_days_per360": m["hist_next_per360"][i]}
            for i in range(N_SITES + 1)]
    wcsv(DATA / "wait_sites_hist.csv", hist)
    run1 = [{"day": d, "wait_sites": int(w[0, d]), "central_short": int(cs[0, d])} for d in range(DAYS)]
    wcsv(DATA / "run1_days.csv", run1)

    # ---- 図1：待つ拠点の数ごとの日数 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    g = ["0", "1", "2", "3", "4", "5以上"]
    vn = [m["next_by_group"][k] for k in ["0", "1", "2", "3", "4", "5+"]]
    axes[0].bar(range(6), vn, color=ORANGE, width=0.6)
    for i, v in enumerate(vn):
        axes[0].text(i, v + 0.04, f"{v:.3f}", ha="center", fontsize=9)
    axes[0].set_xticks(range(6)); axes[0].set_xticklabels(g)
    axes[0].set_xlabel("同時に待つ拠点の数（か所）"); axes[0].set_ylabel("360日あたりの日数（1,000回の平均）")
    axes[0].set_ylim(0, max(vn) * 1.18)
    axes[0].set_title(f"まとめた所が切れた日の次の日（計{m['next_days_per360']:.3f}日）", fontsize=10.5)
    ha = m["hist_all_per360"]
    xs = np.arange(1, m["max_wait_sites"] + 1)
    axes[1].bar(xs, [ha[i] for i in xs], color=BLUE, width=0.6)
    axes[1].set_yscale("log")
    axes[1].set_xticks(xs); axes[1].set_xlabel("同時に待つ拠点の数（か所）")
    axes[1].set_ylabel("360日あたりの日数（対数）")
    axes[1].set_title(f"全部の日（4か所以上は計{m['days_ge4_per360']:.3f}日）", fontsize=10.5)
    save(fig, f"a{NO}_wait_sites_hist.png", SRC + "。拠点の手元3個・まとめた所の持ち高208個、360日を1,000回", y=-0.04)

    # ---- 図2：1回目の360日 ----
    fig, ax = plt.subplots(figsize=(10, 3.9))
    d = np.arange(DAYS)
    ax.bar(d, w[0], color=BLUE, width=1.0, label="その日に待つ拠点の数")
    cd = d[cs[0]]
    ax.scatter(cd, np.full(len(cd), -0.5), marker="|", s=80, color=ORANGE, label="まとめた所が送りきれなかった日")
    ax.set_xlim(-2, DAYS + 1); ax.set_ylim(-1.2, max(4, int(w[0].max())) + 1)
    ax.set_xlabel("日"); ax.set_ylabel("待つ拠点の数（か所）")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    ax.set_title(f"1回目の360日：送りきれなかった日{int(cs[0].sum())}日、待つ拠点の数の最多{int(w[0].max())}か所", fontsize=11)
    save(fig, f"a{NO}_run1.png", SRC + "。1,000回のうち1回目", y=-0.05)

    # ---- 図3：確かめ ----
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(var))[::-1]
    h = 0.36
    ax.barh(y + h / 2, [v["central_short_days_per360"] for v in var], height=h, color=LIGHT, label="まとめた所が送りきれなかった日")
    ax.barh(y - h / 2, [v["days_ge4_per360"] for v in var], height=h, color=ORANGE, label="4か所以上が同時に待つ日")
    for yi, v in zip(y, var):
        ax.text(v["central_short_days_per360"] + 0.1, yi + h / 2, f"{v['central_short_days_per360']:.3f}", va="center", fontsize=8)
        ax.text(v["days_ge4_per360"] + 0.1, yi - h / 2, f"{v['days_ge4_per360']:.3f}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([v["variant"] for v in var], fontsize=8.5)
    ax.set_xlabel("360日あたりの日数（1,000回の平均）")
    ax.set_xlim(0, max(v["central_short_days_per360"] for v in var) * 1.2)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("決まりの数を変えた確かめ")
    save(fig, f"a{NO}_variants.png", SRC + "。360日を1,000回", y=-0.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
