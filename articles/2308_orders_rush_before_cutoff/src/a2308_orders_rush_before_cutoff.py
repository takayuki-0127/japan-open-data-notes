"""2308 締め時刻を見せると注文の1割が締めの前の1時間に寄るとき、当日に出せる割合は上がるのか下がるのか？（出荷の締め時刻）

企画126の共通の場（場の種2301）。場面の乱数は default_rng(2308) から us（97×8000、一様）→ up（97×8000、一様）の順に引く。
us＜0.1 の注文の来る時刻を、締めの前の1時間（締め−60分＋60×up 分）に置きかえる（もとの時刻によらず1割）。
2つの割合、9時の山、7割未満の日を、寄らない場（同じ締め）と比べる。
場の種を変える確かめは default_rng(2308).integers(10_000, 100_000, size=10)（上の場面の乱数とは別の生成器。us・up は同じものを使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (hhmm, draw_field, make_orders, simulate, daily, summary, morning_pile, field_check, FIELD_EXPECTED, round_half_up,
                    WARM_DAYS, FIELD_DAYS, MAXN, CUTOFF, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2308
SRC = f"作成者が置いた架空のデータ（記事{NO}）"
RUSH = 0.1


def scene_draws():
    rng = np.random.default_rng(NO)
    us = rng.random((FIELD_DAYS, MAXN))
    up = rng.random((FIELD_DAYS, MAXN))
    return us, up


def override(us, up, share=RUSH, cutoff=CUTOFF):
    return np.where(us < share, (cutoff - 60) + 60 * up, np.nan)


def measure(od, res):
    s = summary(od, res)
    dl = daily(od, res)
    p9, c9 = morning_pile(od, res)
    return {"rate_all_pct": 100 * s["rate_all"], "rate_pre_pct": 100 * s["rate_pre"],
            "pre_share_pct": 100 * dl["n_pre"].sum() / dl["n_all"].sum(), "n_pre_mean": float(dl["n_pre"].mean()),
            "days_pre_lt70": s["days_pre_lt70"], "days_left": s["days_left"], "left_total": s["left_total"],
            "pile9_mean": float(p9.mean()), "clear_mean_min": float(np.nanmean(c9)), "clear_mean_hhmm": hhmm(np.nanmean(c9)),
            "days_not_cleared": int(np.isnan(c9).sum()), "min_daily_rate_pre_pct": float(100 * dl["rate_pre"].min()),
            "daily_rate_pre": dl["rate_pre"], "pile9": p9}


def strip(m):
    return {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}


def moved_share(fld, us, share=RUSH, cutoff=CUTOFF):
    """数える90日で、来る時刻を置きかえた注文のうち、もとは締めのあと（翌日の扱い）だった注文の割合（全体に対する%）"""
    od0 = make_orders(fld)
    n = 0; moved = 0; repl = 0
    for d in range(WARM_DAYS, FIELD_DAYS):
        sel = od0["day"] == d
        pool = od0["pool"][sel]; tod = od0["tod_s"][sel]
        r = us[d, pool] < share
        n += int(sel.sum()); repl += int(r.sum()); moved += int((r & (tod >= cutoff * 60)).sum())
    return 100 * moved / n, 100 * repl / n


def main():
    t0 = time.time()
    got = field_check()
    fc = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

    us, up = scene_draws()
    fld = draw_field()
    od0 = make_orders(fld); B = measure(od0, simulate(od0))
    od1 = make_orders(fld, tod_override=override(us, up)); R = measure(od1, simulate(od1))
    moved_pct, repl_pct = moved_share(fld, us)

    # 来た時刻の分布（数える90日、1時間ごと）
    def hour_hist(od):
        c = (od["day"] >= WARM_DAYS) & (od["day"] < FIELD_DAYS)
        h = od["tod_s"][c] // 3600
        return np.bincount(h, minlength=24) / c.sum() * 100
    h0, h1 = hour_hist(od0), hour_hist(od1)
    with open(DATA / "arrivals_by_hour.csv", "w", encoding="utf-8") as f:
        f.write("hour,share_pct_base,share_pct_rush\n")
        for h in range(24):
            f.write(f"{h},{h0[h]:.6f},{h1[h]:.6f}\n")
    with open(DATA / "daily.csv", "w", encoding="utf-8") as f:
        f.write("day,weekday,rate_pre_base,rate_pre_rush,pile9_base,pile9_rush\n")
        for i in range(90):
            f.write(f"{i + 1},{'月火水木金土日'[i % 7]},{B['daily_rate_pre'][i]:.6f},{R['daily_rate_pre'][i]:.6f},"
                    f"{B['pile9'][i]},{R['pile9'][i]}\n")

    # 確かめ：締め13:00・15:00（寄る1時間もずらす）、寄る割合5%・20%
    checks = [{"setting": "締め14:00・1割（主な比べ）", "cutoff": "14:00", "share": RUSH,
               "base": strip(B), "rush": strip(R), "moved_pct": moved_pct}]
    for cm in (780, 900):
        b = measure(od0, simulate(od0, cutoff=cm))
        o = make_orders(fld, tod_override=override(us, up, cutoff=cm)); r = measure(o, simulate(o, cutoff=cm))
        checks.append({"setting": f"締め{cm // 60}:00・1割", "cutoff": f"{cm // 60}:00", "share": RUSH,
                       "base": strip(b), "rush": strip(r), "moved_pct": moved_share(fld, us, cutoff=cm)[0]})
    for sh in (0.05, 0.20):
        o = make_orders(fld, tod_override=override(us, up, share=sh)); r = measure(o, simulate(o))
        checks.append({"setting": f"締め14:00・{int(sh * 100)}%", "cutoff": "14:00", "share": sh,
                       "base": strip(B), "rush": strip(r), "moved_pct": moved_share(fld, us, share=sh)[0]})
    for c in checks:
        c["d_all_pt"] = c["rush"]["rate_all_pct"] - c["base"]["rate_all_pct"]
        c["d_pre_pt"] = c["rush"]["rate_pre_pct"] - c["base"]["rate_pre_pct"]
        c["d_pile9"] = c["rush"]["pile9_mean"] - c["base"]["pile9_mean"]

    seeds = [int(s) for s in np.random.default_rng(NO).integers(10_000, 100_000, size=10)]
    seed_rows = []
    for s in seeds:
        f_s = draw_field(s)
        o0 = make_orders(f_s); a = summary(o0, simulate(o0))
        o1 = make_orders(f_s, tod_override=override(us, up)); b = summary(o1, simulate(o1))
        seed_rows.append({"seed": s, "rate_all_base": 100 * a["rate_all"], "rate_all_rush": 100 * b["rate_all"],
                          "rate_pre_base": 100 * a["rate_pre"], "rate_pre_rush": 100 * b["rate_pre"],
                          "d_all_pt": 100 * (b["rate_all"] - a["rate_all"]), "d_pre_pt": 100 * (b["rate_pre"] - a["rate_pre"]),
                          "d_pile9": b["pile9_mean"] - a["pile9_mean"],
                          "lt70_base": a["days_pre_lt70"], "lt70_rush": b["days_pre_lt70"]})
        del f_s, o0, o1
    rng_of = lambda k: [min(r[k] for r in seed_rows), max(r[k] for r in seed_rows)]

    main_out = {"base": strip(B), "rush": strip(R), "d_all_pt": R["rate_all_pct"] - B["rate_all_pct"],
                "d_pre_pt": R["rate_pre_pct"] - B["rate_pre_pct"], "d_pile9": R["pile9_mean"] - B["pile9_mean"],
                "moved_from_after_cutoff_pct": moved_pct, "replaced_pct": repl_pct,
                "formula_moved_pct": RUSH * (100 - B["pre_share_pct"]),
                "share_13_14_base_pct": float(h0[13]), "share_13_14_rush_pct": float(h1[13]),
                "days_rate_pre_up": int((R["daily_rate_pre"] > B["daily_rate_pre"] + 1e-12).sum()),
                "days_rate_pre_down": int((R["daily_rate_pre"] < B["daily_rate_pre"] - 1e-12).sum())}
    n_seed_pre_down = sum(1 for r in seed_rows if r["d_pre_pt"] < 0)
    out = {"field_check": fc, "main": main_out, "checks": checks,
           "seeds": {"seeds": seeds, "rows": seed_rows, "range": {k: rng_of(k) for k in seed_rows[0] if k != "seed"},
                     "n_pre_down": n_seed_pre_down}}
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(RES / "checks.csv", "w", encoding="utf-8") as f:
        f.write("setting,cutoff,share,moved_pct,rate_all_base,rate_all_rush,d_all_pt,rate_pre_base,rate_pre_rush,d_pre_pt,"
                "pile9_base,pile9_rush,lt70_base,lt70_rush\n")
        for c in checks:
            f.write(f"{c['setting']},{c['cutoff']},{c['share']:.2f},{c['moved_pct']:.6f},{c['base']['rate_all_pct']:.6f},"
                    f"{c['rush']['rate_all_pct']:.6f},{c['d_all_pt']:.6f},{c['base']['rate_pre_pct']:.6f},"
                    f"{c['rush']['rate_pre_pct']:.6f},{c['d_pre_pt']:.6f},{c['base']['pile9_mean']:.6f},"
                    f"{c['rush']['pile9_mean']:.6f},{c['base']['days_pre_lt70']},{c['rush']['days_pre_lt70']}\n")
    with open(RES / "seeds.csv", "w", encoding="utf-8") as f:
        ks = list(seed_rows[0]); f.write(",".join(ks) + "\n")
        for r in seed_rows:
            f.write(",".join(str(r[k]) if isinstance(r[k], int) else f"{r[k]:.6f}" for k in ks) + "\n")

    # 図1：来た時刻の分布
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    x = np.arange(24)
    ax.bar(x - 0.2, h0, 0.4, color=GRAY, label="寄らない場", align="center")
    ax.bar(x + 0.2, h1, 0.4, color=ORANGE, label="1割が13:00〜14:00に寄る場", align="center")
    ax.axvline(13.5, color=BLUE, lw=0.8, ls=":")
    ax.text(13.6, max(h1) * 0.95, "締め14:00", color=BLUE, fontsize=8.5)
    ax.set_xticks(range(0, 24, 3)); ax.set_xticklabels([f"{h}時台" for h in range(0, 24, 3)], fontsize=9)
    ax.set_ylabel("90日の注文に占める割合（%）"); ax.set_xlim(-0.7, 23.7)
    ax.set_title("注文の1割を締めの前の1時間に置きかえた")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_arrivals_by_hour.png", SRC)

    # 図2：2つの割合と9時の山
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.0))
    items = [("rate_all_pct", "当日の割合（全部）", "%", 0, 60), ("rate_pre_pct", "当日の割合（締めまで）", "%", 90, 100.5),
             ("pile9_mean", "9時の山の平均", "件", 0, 1900)]
    for ax, (k, t, u, lo, hi) in zip(axes, items):
        v = [B[k], R[k]]
        bars = ax.bar([0, 1], v, color=[GRAY, ORANGE], width=0.6)
        for bb, vv in zip(bars, v):
            lab = f"{round_half_up(vv, 3):.3f}%" if u == "%" else f"{round_half_up(vv, 1):,.1f}件"
            ax.text(bb.get_x() + bb.get_width() / 2, vv + (hi - lo) * 0.015, lab, ha="center", va="bottom", fontsize=9)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["寄らない", "1割が寄る"])
        ax.set_ylim(lo, hi); ax.set_title(t, fontsize=11.5)
    fig.suptitle("締めの前に寄ると、当日の割合（全部）は上がり、9時の山は小さくなった", fontsize=12.5)
    fig.tight_layout()
    save(fig, f"a{NO}_rates_pile.png", SRC + "。締め14:00・17:00便・20人。中の縦軸は90%から")

    # 図3：確かめ（2つの割合の変わり）
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    labs = [c["setting"].replace("（主な比べ）", "\n（主な比べ）").replace("・", "\n", 1) for c in checks]
    xs = np.arange(len(checks))
    ax.bar(xs - 0.2, [c["d_all_pt"] for c in checks], 0.38, color=ORANGE, label="当日の割合（全部）の変わり")
    ax.bar(xs + 0.2, [c["d_pre_pt"] for c in checks], 0.38, color=BLUE, label="当日の割合（締めまで）の変わり")
    for i, c in enumerate(checks):
        for dx, v in ((-0.2, c["d_all_pt"]), (0.2, c["d_pre_pt"])):
            ax.text(i + dx, v + (0.15 if v >= 0 else -0.15), f"{round_half_up(v, 3):+.3f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylabel("寄らない場との差（ポイント）")
    ax.set_ylim(min(0, min(c["d_pre_pt"] for c in checks)) - 1, max(c["d_all_pt"] for c in checks) * 1.2)
    ax.set_title("締め時刻と寄る割合を変えた確かめ")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, f"a{NO}_checks.png", SRC + "。寄る1時間は締めの前の1時間（締め13:00なら12:00〜13:00）")

    print(json.dumps({"field_all_equal": fc["all_equal"], "sec": round(time.time() - t0, 1)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
