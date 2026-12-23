"""3297 差の15%ずつ回すとき、効くまでの遅れが0・3・6刻みで、行き過ぎはそれぞれいくつになるのか？（遅れて効くつまみ）

共通の場（場の種3297）。主な答えは、ぶれのない場を1刻みずつ計算して出す（乱数を使わない）。
遅れ・回す割合・値の近づく速さを変えた表を作り、測りのぶれ1を足した場では数えて幅を付ける。場面の種は使わない。
"""
import json
import numpy as np
from common import (make_noise, steer, overshoot, settle, mean_band, field_check, rounded, round_half_up, FIELD_EXPECTED, AIM,
                    RES, DATA, save, plt, BLUE, ORANGE, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事3297。乱数は使わない）"
SEEDS = range(329701, 329706)
LINES = {0: "--", 3: "-", 6: ":"}


def one(**k):
    return steer(**{"ticks": 1000, **k})["value"]


def over(**k):
    return float(overshoot(one(**k))[0])


def calm(**k):
    s = settle(one(**k))[0]
    return int(s) if np.isfinite(s) else None


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join("" if x[k] is None else f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v):
    return f"{round_half_up(v, 4):g}"


def on_the_way(delay):
    """値が初めて狙いに届いた刻みに、つまみはどこにあり、まだ効いていない分はいくつか"""
    R = steer(delay=delay); v, k = R["value"][:, 0], R["knob"][:, 0]; hit = np.nonzero(v >= AIM)[0]
    if not len(hit):
        return {"delay": delay, "reach_tick": None}
    t = int(hit[0]); acting = float(k[t - 1 - delay])
    return {"delay": delay, "reach_tick": t, "value": float(v[t]), "knob": float(k[t - 1]), "acting": acting, "waiting": float(k[t - 1]) - acting, "knob_max": float(k.max())}


def plain(delay, turn_first=True):
    """1刻みずつ素朴に計算した行き過ぎ。turn_first=False は、刻みの中の順を「見る→値が動く→回す」に入れかえ、
    遅れを「回した後に値が何回動いてから効くか」で数えたもの"""
    y = u = 20.0; knobs = [20.0] * (delay if turn_first else delay + 1); top = 0.0
    for _ in range(1000):
        seen = y
        if turn_first:
            u += .15 * (AIM - seen); knobs.append(u); y += .5 * (knobs.pop(0) - y)
        else:
            y += .5 * (knobs.pop(0) - y); u += .15 * (AIM - seen); knobs.append(u)
        top = max(top, y - AIM)
    return top


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    # ---- 遅れごと（式） ----
    rows = []
    for d in range(7):
        o = over(delay=d); rows.append({"delay": d, "over": o, "over_pct_of_start_gap": 100 * o / 20, "settle": calm(delay=d)})
    out["by_delay"] = rows; wcsv(RES / "by_delay.csv", rows)
    out["delay6_over_delay3"] = rows[6]["over"] / rows[3]["over"]
    out["plain_check"] = [{"delay": d, "same_order": plain(d), "move_before_turn": plain(d, False)} for d in (0, 3, 6)]
    out["on_the_way"] = [on_the_way(d) for d in (0, 1, 2, 3, 6)]
    # ---- 値の近づく速さ・回す割合（式） ----
    rows = [{"speed": s, "delay": d, "over": over(delay=d, speed=s), "settle": calm(delay=d, speed=s)} for s in (.1, .2, .5, .8, 1) for d in range(7)]
    out["by_speed"] = rows; wcsv(DATA / "by_speed.csv", rows)
    rows = []
    for g in (.05, .1, .15, .3):
        for d in range(7):
            s = calm(delay=d, share=g); rows.append({"share": g, "delay": d, "settle": s, "over": over(delay=d, share=g) if s is not None else None})
    out["by_share"] = rows; wcsv(DATA / "by_share.csv", rows)
    G = np.arange(1, 301) / 1000
    out["share_where_over_001_begins"] = {str(d): float(G[np.argmax(overshoot(steer(np.zeros((1000, len(G))), share=G, delay=d)["value"]) > .01)]) for d in (0, 3, 6)}
    out["by_start"] = [{"start": a, "delay": d, "past_aim": over(delay=d, start=a) if a < AIM else max(0.0, float(AIM - one(delay=d, start=a).min()))} for a in (0, 10, 20, 30, 60) for d in (0, 3, 6)]
    # ---- 測りのぶれ1（数えた値） ----
    f = lambda z, d: overshoot(steer(z, delay=d)["value"][:101])
    z = make_noise(); out["noise1_first100"] = {str(d): list(mean_band(f(z, d))) for d in (0, 3, 6)}
    out["remake"] = []
    for s in SEEDS:
        z = make_noise(s); out["remake"].append({"seed": s, **{f"delay{d}": float(f(z, d).mean()) for d in (0, 3, 6)}})
    with open(RES / "a3297_main.json", "w", encoding="utf-8") as fp:
        json.dump(out, fp, ensure_ascii=False, indent=1)
    path = {d: steer(delay=d)["value"][:, 0] for d in (0, 3, 6)}
    wcsv(DATA / "first_120_ticks.csv", [{"tick": t, **{f"delay{d}": float(path[d][t]) for d in path}} for t in range(121)])

    # ---- 図1：値の道 ----
    fig, ax = plt.subplots(figsize=(9, 4.7)); ax.axhspan(39, 41, color=LIGHT, alpha=.45, lw=0, label="狙いの±1の範囲")
    ax.axhline(AIM, color=INK, lw=1)
    for d, y in path.items():
        ax.plot(range(121), y[:121], color=BLUE, ls=LINES[d], lw=2.2, label=f"遅れ{d}刻み")
        t = int(y.argmax()); o = float(overshoot(y[:, None])[0])
        if o:
            ax.plot([t], [y[t]], "o", color=BLUE, ms=6); ax.annotate(f"遅れ{d}の行き過ぎ {lab(o)}", (t, y[t]), (34, 46.8) if d == 3 else (t + 3, y[t] + .4), fontsize=10, arrowprops=dict(arrowstyle="-", color=INK, lw=.7, shrinkB=4))
    ax.text(119, 41.2, "狙い40", fontsize=9, va="bottom", ha="right"); ax.set_xlim(0, 120); ax.set_ylim(18, 55)
    ax.set_xlabel("刻み"); ax.set_ylabel("装置の値"); ax.legend(frameon=False, fontsize=10, loc="lower right")
    ax.set_title("差の15%ずつ回したときの値の道（値は1刻みに残りの半分だけ近づく）", fontsize=12.5)
    save(fig, "a3297_paths.png", SRC + "。始めの値20、測りのぶれなし")

    # ---- 図2：遅れと速さ ----
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.5), sharey=True)
    for ax, s, t in ((axes[0], .5, "値が1刻みに残りの半分近づく装置"), (axes[1], .1, "値が1刻みに残りの1割近づく装置")):
        y = [r["over"] for r in out["by_speed"] if r["speed"] == s]; ax.bar(range(7), y, color=BLUE, width=.65, label="差の15%ずつ回す")
        for i, v in enumerate(y): ax.text(i, v + .25, lab(v), ha="center", fontsize=9)
        ax.set_title(t, fontsize=11.5); ax.set_xlabel("効くまでの遅れ（刻み）")
    axes[0].set_ylabel("行き過ぎ（狙いを超えた最大）"); axes[0].set_ylim(0, 18.5); axes[0].legend(frameon=False, fontsize=10, loc="upper left")
    fig.suptitle("遅れ0なら行き過ぎない、は装置の速さで変わる", fontsize=12.5); fig.tight_layout()
    save(fig, "a3297_by_speed.png", SRC + "。始めの値20、狙い40")

    # ---- 図3：回す割合 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    for g, c, mk in ((.05, GREEN, "s"), (.15, BLUE, "o"), (.3, ORANGE, "^")):
        r = [x for x in out["by_share"] if x["share"] == g and x["over"] is not None]
        ax.plot([x["delay"] for x in r], [x["over"] for x in r], "-", marker=mk, color=c, lw=2, ms=7, label=f"差の{round(g * 100)}%ずつ回す", clip_on=False)
    ax.text(4.12, 19.9, "30%は遅れ5・6で\n揺れが育ち、落ち着かない", fontsize=9.5, va="center")
    ax.set_ylim(0, 22); ax.set_xlim(-.1, 6.3); ax.set_xlabel("効くまでの遅れ（刻み）"); ax.set_ylabel("行き過ぎ（狙いを超えた最大）")
    ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.set_title("同じ遅れでも、回す割合が小さければほとんど行き過ぎない", fontsize=12.5)
    save(fig, "a3297_by_share.png", SRC + "。始めの値20、値は1刻みに残りの半分だけ近づく")


if __name__ == "__main__":
    main()
