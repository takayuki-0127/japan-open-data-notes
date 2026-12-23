"""3301 遅れ2刻みの装置で、差の50%ずつ大きく回す人が、値を見る間隔を1刻みから4刻みに延ばすと、
落ち着くまでの刻み数は延びるのか、何分の1に縮むのか？（遅れて効くつまみ）

主な場は測りのぶれを入れないので、答えは1刻みずつの計算で1通りに決まる（乱数を使わない）。
ぶれを入れた場は確かめに使う。見るのは0・4・8…刻み目で、見たときだけ回す。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (steer, settle, overshoot, sway, sway_band, sway_ratio, edge_share, make_noise, q_inv, round_half_up, field_check, rounded,
                    FIELD_EXPECTED, AIM, RES, DATA, save, BLUE, ORANGE, PURPLE, LIGHT, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3301）"
D, BIG, EVERY = 2, .5, tuple(range(1, 11))      # 主な遅れ・大きく回す割合・見る間隔
REMAKE = range(329701, 329706)


def path(ticks=3000, **k):
    """ぶれのない1通りの道［刻み＋1］"""
    return steer(ticks=ticks, **{"delay": D, "share": BIG, **k})["value"]


def settled(near=1.0, **k):
    """落ち着くまでの刻み。落ち着かなければ None"""
    s = settle(path(**k), near)[0]
    return int(s) if np.isfinite(s) else None


def held(value, ticks=10):
    """±1に入って ticks 刻み続けて中にいた、その始めの刻み［回］"""
    a = np.abs(value - AIM) <= 1; c = np.cumsum(np.vstack([np.zeros((1, a.shape[1]), int), a]), 0); ok = c[ticks:] - c[:-ticks] == ticks
    return np.where(ok.any(0), ok.argmax(0), np.inf)


def noisy(size, seed=3297):
    """ぶれを入れた場。間隔1と4の、±1に入って10刻み続くまでの真ん中と、201刻み目からの揺れ"""
    z = size * make_noise(seed); o = {"noise": size, "seed": seed}; a = {}
    for k in (1, 4):
        v = steer(z, delay=D, share=BIG, every=k)["value"]; h = held(v); a[k] = sway(v, 201)
        o[f"hold_mid_every{k}"] = float(q_inv(h, .5)) if np.isfinite(q_inv(h, .5)) else None
        o[f"never_held_pct_every{k}"] = float(100 * np.isinf(h).mean()); o[f"sway_every{k}"] = list(sway_band(a[k]))
    o["sway_ratio_4_over_1"] = list(sway_ratio(a[4], a[1]))
    return o


def wcsv(p, rows):
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n"); w.writeheader()
        w.writerows([{k: "落ち着かない" if v is None else v for k, v in r.items()} for r in rows])


def main():
    g = rounded(field_check()); out = {"field_check": {"expected": FIELD_EXPECTED, "got": g, "all_equal": g == FIELD_EXPECTED}}
    # ---- 主な比べ：遅れ2・50%（式どおり） ----
    rows = []
    for k in EVERY:
        s = settled(every=k); rows.append({"every": k, "settle": s, "over": float(overshoot(path(every=k))[0]), "looks_until_settled": -(-s // k),
                                          "settle_share15": settled(every=k, share=.15), "over_share15": float(overshoot(path(every=k, share=.15))[0]), "settle_share05": settled(every=k, share=.05)})
    out["main"] = rows; out["times_shorter"] = rows[0]["settle"] / rows[3]["settle"]; wcsv(RES / "by_every.csv", rows)
    out["edge_share"] = {f"delay{d}": edge_share(d) for d in (0, 1, 2, 3, 6)}
    p = path(every=4)[:17, 0]; out["every4_first17"] = p.tolist()
    # ---- 遅れ・回す割合を変える ----
    rows = [{"delay": d, "share": s, **{f"every{k}": settled(delay=d, share=s, every=k) for k in EVERY}} for d in (0, 1, 2, 3, 4, 6) for s in (.05, .15, .3, .5)]
    out["by_delay_share"] = rows; wcsv(RES / "by_delay_share.csv", rows)
    # ---- 確かめ：見始め・中とする幅・値の速さ ----
    out["first_look_moved"] = [{"first": f, "settle": settled(every=4, first=f)} for f in range(4)]
    out["near"] = [{"near": n, **{f"every{k}": settled(n, every=k) for k in EVERY}} for n in (.5, 1, 2)]
    out["speed"] = [{"speed": s, **{f"every{k}": settled(speed=s, every=k) for k in EVERY}} for s in (.2, .5, .8, 1)]
    # ---- ぶれを入れた場 ----
    out["noisy"] = [noisy(s) for s in (.2, .5, 1)]; out["remake"] = [noisy(.5, s) for s in REMAKE]
    with open(RES / "a3301_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    a, b = path(every=1)[:181, 0], path(every=4)[:181, 0]
    wcsv(DATA / "two_paths.csv", [{"tick": t, "every1": a[t], "every4": b[t]} for t in range(181)])

    # ---- 図1：値の道 ----
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 6.2), sharex=True, sharey=True); t = np.arange(181); M = out["main"]
    for ax, v, c, k in ((axes[0], a, ORANGE, 1), (axes[1], b, PURPLE, 4)):
        s = M[k - 1]["settle"]; ax.axhspan(39, 41, color=LIGHT, alpha=.55, lw=0, label="狙いの±1"); ax.axhline(AIM, color=INK, ls=":", lw=1)
        ax.plot(t, v, color=c, lw=1.6, label=f"{k}刻みごとに見て50%ずつ" if k > 1 else "毎刻み見て50%ずつ"); ax.axvline(s, color=INK, ls="--", lw=1)
        ax.text(s + 2, 21, f"{s}刻み目から±1の中", fontsize=10); ax.set_ylabel("値"); ax.set_ylim(15, 67); ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=2)
    axes[1].set_xlabel("刻み"); axes[1].set_xlim(0, 180); fig.suptitle("遅れ2刻み・差の50%ずつ回すとき、見る間隔で変わる値の動き", fontsize=12.5, y=.97); fig.tight_layout()
    save(fig, "a3301_two_paths.png", SRC + "。測りのぶれなし、始めの値20・狙い40")

    # ---- 図2：間隔ごとの刻み数 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6))
    for ax, key, title in ((axes[0], "settle", "差の50%ずつ回す"), (axes[1], "settle_share15", "差の15%ずつ回す")):
        for i, r in enumerate(M):
            k = r["every"]; big = key == "settle"
            if big:
                c = ORANGE if k == 1 else PURPLE if k == 4 else "white"; e = c if k in (1, 4) else INK; lb = {1: "毎刻み見る", 4: "4刻みごとに見る", 2: "ほかの間隔"}.get(k)
            else:
                c, e = (BLUE, BLUE) if k == 1 else ("white", BLUE if k == 4 else INK); lb = {1: "毎刻み見る", 4: "4刻みごとに見る", 2: "ほかの間隔"}.get(k)
            ax.bar(k, r[key], .66, color=c, edgecolor=e, lw=2.2 if (not big and k == 4) else .9, label=lb); ax.text(k, r[key] + 3, r[key], ha="center", fontsize=9.5)
        ax.set_xticks(EVERY); ax.set_ylim(0, 205); ax.set_xlabel("見る間隔（刻み）"); ax.set_ylabel("落ち着くまでの刻み"); ax.set_title(title, fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper left" if key != "settle" else "upper right")
    fig.suptitle("見る間隔と、落ち着くまでの刻み（遅れ2刻み）", fontsize=12.5, y=1.0); fig.tight_layout()
    save(fig, "a3301_settle_by_every.png", SRC + "。測りのぶれなし、落ち着く＝狙いの±1に入って出ない")

    # ---- 図3：遅れごと ----
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.3), sharey=True)
    for ax, d in zip(axes, (0, 1, 2, 3)):
        r = next(o for o in out["by_delay_share"] if o["delay"] == d and o["share"] == .5)
        for x, k, c in ((0, 1, ORANGE), (1, 4, PURPLE)):
            v = r[f"every{k}"]
            if v is None:
                ax.text(x, 5, "落ち\n着か\nない", ha="center", fontsize=10.5)
            else:
                ax.bar(x, v, .6, color=c, label="毎刻み見る" if k == 1 else "4刻みごとに見る"); ax.text(x, v + 2.5, v, ha="center", fontsize=10.5)
        ax.set_title(f"遅れ{d}刻み", fontsize=11.5); ax.set_xticks([0, 1]); ax.set_xticklabels(["毎刻み", "4刻み\nごと"]); ax.set_xlim(-.55, 1.55); ax.set_ylim(0, 165)
    axes[0].set_ylabel("落ち着くまでの刻み"); axes[0].legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.suptitle("差の50%ずつ回すとき、間隔を延ばした答えは遅れで変わる", fontsize=12.5, y=1.0); fig.tight_layout()
    save(fig, "a3301_by_delay.png", SRC + "。測りのぶれなし")


if __name__ == "__main__":
    main()
