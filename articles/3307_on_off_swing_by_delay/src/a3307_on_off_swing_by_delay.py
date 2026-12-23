"""3307 入れる・切るの2つだけの装置で、遅れが0から3刻み、6刻みと延びると、値の上下の幅はそれぞれいくつになるのか？（遅れて効くつまみ）

入れると60へ、切ると20へ、1刻みに残りの1割ずつ近づく装置。40より小さければ入れ、大きければ切る（幅を持たせない）。
主な値は乱数を使わない1刻みずつの計算。確かめに、共通の場（場の種3297）の測りのぶれ1を足す。場面の種は使っていない。
"""
import json
import numpy as np
from common import (make_noise, switch, span, mean_band, field_check, rounded, round_half_up, FIELD_EXPECTED, AIM, SLOW, LOW, HIGH,
                    RES, DATA, save, plt, BROWN, GRAY, INK)

SRC = "出典：作成者が置いた架空の装置（記事3307。ぶれのない場なので、乱数は使っていない）"
SEEDS = range(329701, 329706)
STARTS = np.arange(0, 100.5, .5)         # 始めの値を変えた確かめ


def band(v, k=1.0):
    """回ごとの値なら平均と幅、3つ組ならそのまま。k を掛けて［値・下・上］で返す"""
    a, lo, hi = v if isinstance(v, tuple) else mean_band(v)
    return [k * a, min(k * lo, k * hi), max(k * lo, k * hi)]


def wcsv(path, rows):
    """値・幅の下・幅の上の並びは、csv の3列に開く。値のない所は空にする"""
    flat = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, list):
                d[k], d[k + "_low"], d[k + "_high"] = v
            else:
                d[k] = v
        flat.append(d)
    with open(path, "w", encoding="utf-8") as f:
        ks = list(flat[0]); f.write(",".join(ks) + "\n")
        for d in flat:
            f.write(",".join("" if d[k] is None else f"{d[k]:.6f}" if isinstance(d[k], float) else str(d[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}".replace("-", "−")


def bars(ax, x, trio):
    """幅［値・下・上］を細い線で描く"""
    v, lo, hi = trio
    ax.errorbar(x, v, [[v - lo], [hi - v]], color=INK, lw=1, capsize=3, zorder=5)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def limit(delay, speed=SLOW, low=LOW, high=HIGH):
    """目安の上限：線をまたぐ直前の40から、遅れ＋1刻みだけ進んだとしたときの、上と下の合計"""
    return (high - low) * (1 - (1 - speed) ** (delay + 1))


def cycle(half, speed=SLOW, low=LOW, high=HIGH):
    """half 刻み入れて half 刻み切るのを同じ形でくり返すときの、上下の幅"""
    q = (1 - speed) ** half
    return (high - low) * (1 - q) / (1 + q)


def halves(moved, first=100):
    """入れかえから次の入れかえまでの刻み数（1通りに決まるときはその数、そうでなければ None）"""
    t = np.flatnonzero(moved[first:]); d = np.unique(np.diff(t))
    return int(d[0]) if len(d) == 1 else None


def one(delay, **k):
    """始めの値20の1回：101〜300刻み目の幅、山と谷、入れかえの回数、半分の周りの刻み数"""
    R = switch(delay=delay, **k); v = R["value"][101:, 0]; h = halves(R["moved"][:, 0])
    return {"span": float(v.max() - v.min()), "above": float(v.max() - AIM), "below": float(AIM - v.min()), "moves_101_300": int(R["moved"][100:].sum()), "half": h}


def main():
    out = {"field_check": checked()}
    # 遅れごと
    rows = []
    for d in (0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 20):
        r = one(d); w = span(switch(delay=d, start=STARTS, ticks=2000)["value"], 1001)
        rows.append({"delay": d, **r, "limit": limit(d), "cycle_rule": cycle(r["half"]) if r["half"] else None,
                     "over_starts_min": float(w.min()), "over_starts_max": float(w.max())})
    out["by_delay"] = rows; wcsv(RES / "by_delay.csv", rows); g = {r["delay"]: r["span"] for r in rows}
    out["main"] = {"delay0": g[0], "delay3": g[3], "delay6": g[6], "grow_0_to_3": g[3] - g[0], "grow_3_to_6": g[6] - g[3], "times_3_to_6": g[6] / g[3]}
    # 装置の速さ
    rows = []
    for sp in (.02, .05, .1, .2, .5):
        s = {d: float(span(switch(delay=d, speed=sp, ticks=4000)["value"], 2001)[0]) for d in (0, 3, 6, 12)}
        rows.append({"speed_pct": int(round(100 * sp)), **{f"delay{d}": v for d, v in s.items()}, "times_3_to_6": s[6] / s[3], "limit3": limit(3, sp), "limit6": limit(6, sp)})
    out["by_speed"] = rows; wcsv(RES / "by_speed.csv", rows)
    # 入れる・切るの行き先
    rows = []
    for lo, hi in ((20, 60), (30, 50), (0, 60), (20, 100)):
        r = {"low": lo, "high": hi}
        for d in (0, 3, 6):
            w = span(switch(delay=d, start=STARTS, low=lo, high=hi, ticks=2000)["value"], 1001); r[f"delay{d}"] = float(np.median(w)); r[f"delay{d}_min"], r[f"delay{d}_max"] = float(w.min()), float(w.max())
        rows.append(r)
    out["by_ends"] = rows; wcsv(RES / "by_ends.csv", rows)
    # 測りのぶれを足す（数えた値）
    z = make_noise(); rows = []
    for s in (.25, .5, 1, 2):
        rows.append({"noise": float(s), **{f"delay{d}": band(span(switch(s * z, delay=d)["value"])) for d in (0, 3, 6)}})
    out["by_noise"] = rows; wcsv(RES / "by_noise.csv", rows); m = next(r for r in rows if r["noise"] == 1)
    out["remake"] = [{"seed": s, **{f"delay{d}": band(span(switch(make_noise(s), delay=d)["value"])) for d in (0, 3, 6)}} for s in SEEDS]
    out["remake_range"] = {k: {"main": m[k][0], "low": min(r[k][0] for r in out["remake"]), "high": max(r[k][0] for r in out["remake"])} for k in ("delay0", "delay3", "delay6")}
    for v in out["remake_range"].values():
        v["main_inside"] = v["low"] <= v["main"] <= v["high"]
    dump("a3307_main.json", out)
    V = {d: switch(delay=d)["value"][:, 0] for d in (0, 3, 6)}
    wcsv(DATA / "paths.csv", [{"tick": t, **{f"delay{d}": float(v[t]) for d, v in V.items()}} for t in range(301)])

    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(9.2, 4.6)); x = [r["delay"] for r in out["by_delay"]]; y = [r["span"] for r in out["by_delay"]]
    xs = np.arange(0, 21); ax.plot(xs, [limit(d) for d in xs], color=GRAY, lw=1.6, label="目安の上限（遅れ＋1刻み進んだとき）")
    ax.plot(x, y, "o-", color=BROWN, lw=1.6, ms=7, label="値の上下の幅"); ax.axhline(HIGH - LOW, color=INK, ls=":", lw=1); ax.text(.1, 40.7, "行き先の差40（これより広がらない）", fontsize=9.5)
    for d, dx, dy in ((0, .5, -.6), (3, .45, -1.8), (6, .45, -1.8)):
        ax.text(d + dx, g[d] + dy, lab(g[d], 4), fontsize=10.5)
    ax.set_xlim(-.4, 20.6); ax.set_ylim(0, 45); ax.set_xticks(range(0, 21, 2)); ax.set_xlabel("遅れ（刻み）"); ax.set_ylabel("値の上下の幅（最大−最小）")
    ax.legend(frameon=False, fontsize=10, loc="lower right"); ax.set_title("遅れを延ばすと幅は広がるが、40に近づくにつれて増え方は鈍る（1刻みに残りの1割）", fontsize=12)
    save(fig, "a3307_span_by_delay.png", SRC)
    # ---- 図2 ----
    fig, ax = plt.subplots(3, 1, figsize=(9.4, 6), sharex=True, sharey=True); t = np.arange(101, 162)
    for a, d in zip(ax, (0, 3, 6)):
        v = V[d]; a.plot(t, v[101:162], color=BROWN, lw=1.7, label="値"); a.axhline(AIM, color=INK, ls=":", lw=1, label="入れかえる線（40）"); a.set_title(f"遅れ{d}刻み：幅{lab(g[d], 4)}", fontsize=11, loc="left"); a.set_ylabel("値")
        a.set_ylim(28, 52); a.set_xlim(101, 161)
    ax[2].set_xlabel("刻み"); ax[0].legend(frameon=False, fontsize=9.5, ncol=2, loc="upper right", bbox_to_anchor=(1, 1.32))
    fig.suptitle("遅れが長いほど、線を越えてから大きく進み、ゆっくり上下する", y=.99, fontsize=12.5); fig.tight_layout()
    save(fig, "a3307_paths.png", SRC, y=0.0)
    # ---- 図3 ----
    fig, ax = plt.subplots(1, 5, figsize=(11, 3.9), sharey=True)
    for a, r in zip(ax, out["by_speed"]):
        for i, d in enumerate((0, 3, 6)):
            v = r[f"delay{d}"]; a.bar(i, v, .62, color=BROWN, label="値の上下の幅" if i == 0 else None); a.text(i, v + .8 if v < 37 else v - 2.6, lab(v, 1), ha="center", fontsize=9.5, color=INK if v < 37 else "white")
        a.axhline(40, color=INK, ls=":", lw=1, label="行き先の差40"); a.set_xticks(range(3)); a.set_xticklabels(("0", "3", "6")); a.set_ylim(0, 45); a.set_xlabel("遅れ（刻み）"); a.set_title(f"1刻みに{r['speed_pct']}%", fontsize=11)
    ax[0].set_ylabel("値の上下の幅"); ax[0].legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0, .86))
    fig.suptitle("速く動く装置では、遅れ3刻みで幅がもう限りに近く、6刻みにしてもあまり広がらない", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3307_span_by_speed.png", SRC)


if __name__ == "__main__":
    main()
