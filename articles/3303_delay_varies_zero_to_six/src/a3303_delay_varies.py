"""3303 遅れの平均が同じ3刻みでも、0〜6刻みにばらつくと、落ち着くまでが遅い1割の回は、
ばらつかないときの何倍かかるのか？（遅れて効くつまみ）

遅れは、回した分ごとに0〜6のどれも同じ割合で引く（後に回した分が先に効くこともある）。測りのぶれは入れない。
遅い1割＝落ち着くまでの刻みを小さい順に並べて9割に届く値（90%点）。場面の種は使わない。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (steer, settle, overshoot, make_delays, make_noise, mean_band, boot_band, q_inv, round_half_up, field_check, rounded,
                    FIELD_EXPECTED, TICKS, RES, DATA, save, BLUE, ORANGE, PURPLE, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3303。乱数の種 3297）"
REMAKE = range(329701, 329706)


def num(v):
    return float(v) if np.isfinite(v) else None


def steady(share=.15, near=1.0, delay=3):
    """遅れがばらつかないときの、落ち着くまでの刻み（式どおり）"""
    return num(settle(steer(delay=delay, share=share, ticks=3000)["value"], near)[0])


def count(case, delays, share=.15, near=1.0, seed=3297):
    """ばらつく遅れで10,000回。落ち着くまでの分かれ方と、90%点がばらつかないときの何倍か"""
    v = steer(delay=delays, share=share)["value"]; s = settle(v, near); b = steady(share, near); o = {"case": case, "seed": seed, "steady": b}
    o.update({f"q{q}": num(q_inv(s, q / 100)) for q in (10, 50, 90, 99)})
    o["q90_times"] = [x / b for x in boot_band(lambda x: q_inv(x, .9), s)] if np.mean(np.isinf(s)) < .05 else None
    o["mean"] = list(mean_band(s)) if np.isfinite(s).all() else None
    o["later_pct"] = list(mean_band(100. * (s > b))); o["same_pct"] = list(mean_band(100. * (s == b))); o["earlier_pct"] = list(mean_band(100. * (s < b)))
    o["never_pct"] = float(100 * np.isinf(s).mean()); o["over"] = list(mean_band(overshoot(v)))
    return o, s


def held(d, n):
    """遅れが n 刻みごとに変わる置き方（n＝300 なら回ごとに1つ）"""
    return np.repeat(d[::n], n, 0)[:TICKS]


def lab(v):
    return f"{round_half_up(v, 4):.4f}倍"


def wcsv(p, rows):
    flat = [{a: b for k, v in r.items() for a, b in (((k, v[0]), (k + "_low", v[1]), (k + "_high", v[2])) if isinstance(v, list) else ((k, v),))} for r in rows]
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, flat[0].keys(), lineterminator="\n"); w.writeheader(); w.writerows(flat)


def main():
    g = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": g, "all_equal": g == FIELD_EXPECTED}}
    d = make_delays(); main_, s0 = count("回した分ごと（主な場）", d); out["main"] = main_
    out["steady_over"] = float(overshoot(steer()["value"])[0]); out["steady_settle_by_delay"] = {f"delay{k}": steady(delay=k) for k in range(7)}
    # ---- 遅れが何ごとに変わるか ----
    rows, keep = [main_], {}
    for n in (3, 10, 30, 300):
        o, keep[n] = count("回ごとに1つ" if n == 300 else f"{n}刻みごと", held(d, n)); rows.append(o)
    out["by_hold"] = rows; wcsv(RES / "by_hold.csv", rows)
    # ---- 回す割合 ----
    R = {p: count(f"差の{p}%ずつ", d, p / 100) for p in (5, 10, 15, 20, 25, 30)}; out["by_share"] = [R[p][0] for p in R]; wcsv(RES / "by_share.csv", out["by_share"])
    # ---- 遅れの幅・中とする幅 ----
    rows = [count(f"遅れ{3 - m // 2}〜{3 + m // 2}", make_delays(most=m) + 3 - m // 2)[0] for m in (2, 4)]
    rows.append(count("遅れ0か6の半々", np.where(make_noise() > 0, 6, 0))[0]); rows += [count(f"中とする幅±{n:g}", d, near=n)[0] for n in (.5, 2)]
    out["cases"] = rows; wcsv(RES / "cases.csv", rows)
    # ---- 場の作り直し ----
    out["remake"] = []
    for s in REMAKE:
        e = make_delays(s); out["remake"].append({"seed": s, "each_turn": count("回した分ごと", e, seed=s)[0], "share30": count("差の30%ずつ", e, .3, seed=s)[0],
                                                  **{f"hold{n}": count(f"{n}刻みごと", held(e, n), seed=s)[0]["q90_times"] for n in (10, 30, 300)}})
    with open(RES / "a3303_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    s30 = R[30][1]; u = np.arange(0, 301); wcsv(DATA / "settle_counts.csv", [{"ticks": int(t), "share15_runs": int((s0 == t).sum()), "share30_runs": int((s30 == t).sum())} for t in u if (s0 == t).any() or (s30 == t).any()])

    # ---- 図1：落ち着くまでの分かれ方（15%と30%） ----
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 6.6))
    for ax, s, o, p, c, hi in ((axes[0], s0, main_, 15, BLUE, 52), (axes[1], s30, R[30][0], 30, ORANGE, 110)):
        t = np.arange(0, hi + 1); n = np.array([(s == k).mean() * 100 for k in t]); ax.bar(t, n, .85, color=PURPLE, label="遅れが0〜6刻みでばらつく（10,000回）")
        ax.axvline(o["steady"], color=c, lw=2.2, label=f"ばらつかない（{o['steady']:.0f}刻み）"); ax.axvline(o["q90"], color=INK, ls="--", lw=1.2, label=f"ばらつくときの遅い1割（{o['q90']:.0f}刻み）")
        ax.set_xlim(0, hi); ax.set_ylim(0, n.max() * 1.15); ax.set_ylabel("回の割合（%）"); ax.set_title(f"差の{p}%ずつ回す", fontsize=11.5); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    axes[1].set_xlabel("落ち着くまでの刻み"); fig.suptitle("遅れがばらつくときの、落ち着くまでの刻みの分かれ方（平均3刻み）", fontsize=12.5, y=.99); fig.tight_layout()
    save(fig, "a3303_settle_spread.png", SRC + "。測りのぶれなし。右へ外れた回は、上で%s%%、下で%s%%" % tuple(f"{round_half_up(100 * np.mean(s > h), 2):g}" for s, h in ((s0, 52), (s30, 110))))

    # ---- 図2：遅れが何ごとに変わるか ----
    fig, ax = plt.subplots(figsize=(9, 4.7)); H = out["by_hold"]
    for i, o in enumerate(H):
        m, lo, hi = o["q90_times"]; ax.bar(i, m, .62, color=PURPLE, label="遅れが0〜6刻みでばらつく" if i == 0 else None); ax.errorbar(i, m, [[max(0, m - lo)], [max(0, hi - m)]], color=INK, lw=1, capsize=3); ax.text(i, hi + .09, lab(m), ha="center", fontsize=10)
    ax.axhline(1, color=BLUE, lw=1.8, label="ばらつかないとき（23刻み）"); ax.set_xticks(range(len(H))); ax.set_xticklabels(["回した分\nごと", "3刻み\nごと", "10刻み\nごと", "30刻み\nごと", "回ごとに\n1つ"])
    ax.set_ylim(0, 4.8); ax.set_xlabel("遅れが何ごとに変わるか"); ax.set_ylabel("遅い1割の刻み（ばらつかないときの何倍か）", fontsize=10); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("同じ0〜6刻みのばらつきでも、変わる間隔で倍が違う（差の15%ずつ）", fontsize=12.5); save(fig, "a3303_by_hold.png", SRC + "。10,000回の90%点と、引き直しの幅", y=-.07)

    # ---- 図3：回す割合ごと ----
    fig, ax = plt.subplots(figsize=(9, 4.6)); S = out["by_share"]
    for i, o in enumerate(S):
        m, lo, hi = o["q90_times"]; ax.bar(i, m, .62, color=PURPLE, label="遅れが0〜6刻みでばらつく" if i == 0 else None); ax.errorbar(i, m, [[max(0, m - lo)], [max(0, hi - m)]], color=INK, lw=1, capsize=3)
        ax.text(i, hi + .035, f"{lab(m)}\n（{o['steady']:.0f}→{o['q90']:.0f}刻み）", ha="center", fontsize=9.5)
    ax.axhline(1, color=INK, ls=":", lw=1.2); ax.set_xticks(range(len(S))); ax.set_xticklabels(["5%", "10%", "15%", "20%", "25%", "30%"]); ax.set_ylim(0, 1.95); ax.set_xlabel("1回に回す割合（差の何%）"); ax.set_ylabel("遅い1割の刻み（ばらつかないときの何倍か）", fontsize=9.5)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("回す割合ごとの、遅い1割の倍（遅れは回した分ごとにばらつく）", fontsize=12.5); save(fig, "a3303_by_share.png", SRC + "。10,000回の90%点と、引き直しの幅")


if __name__ == "__main__":
    main()
