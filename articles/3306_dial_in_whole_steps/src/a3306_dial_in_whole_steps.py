"""3306 測りのぶれ0.5の場で、つまみが1刻みずつしか回らず、差の15%を四捨五入して回すと、狙いの±1の中にいる時間は何%から何%になるのか？（遅れて効くつまみ）

共通の場（場の種3297）の遅れ3刻みの装置を、差の15%ずつ毎刻み回す。つまみを細かく回せるときと、回す量を1目盛りに
四捨五入して端数を捨てるときを、同じ回で比べる。場面の種は使っていない。
"""
import json
import numpy as np
from common import (make_noise, make_jumps, steer, overshoot, settle, inside, mean_band,
                    field_check, rounded, round_half_up, FIELD_EXPECTED, AIM, LONG, LONG_RUNS, RES, DATA, save, plt, BLUE, PURPLE, INK, LIGHT)

SRC = "出典：作成者が置いた架空の装置（記事3306。乱数の種 3297）"
SEEDS = range(329701, 329706)
NOISE = .5                               # 測りのぶれの標準偏差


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


def pair(x=None, **k):
    """細かく回せるとき・1目盛りずつのときの、中にいる時間（%）と差（ポイント）"""
    step = k.pop("step", 1.0); how = k.pop("how", "half")
    a, b = inside(steer(x, **k)["value"]), inside(steer(x, step=step, how=how, **k)["value"])
    return {"fine": band(a, 100), "whole": band(b, 100), "change": band(b - a, 100)}


def ends(R):
    """終わりのつまみの位置ごとの回の数"""
    v, n = np.unique(R["knob"][-1], return_counts=True)
    return {int(a): int(b) for a, b in zip(v, n)}


def main():
    out = {"field_check": checked()}
    z = make_noise(); x = NOISE * z; F, W = steer(x), steer(x, step=1.0)
    e = np.abs(AIM - (W["value"][:-1] + x)); m = W["moved"]; size = np.abs(np.diff(W["knob"], axis=0, prepend=20.0))
    out["main"] = {**pair(x), "fine_never_outside_run_pct": float(100 * (inside(F["value"]) == 1).mean()), "turns_whole": band(m.sum(0)),
                   "early_101_200": band(inside(W["value"][:201]), 100), "late_201_300": band(inside(W["value"], 201), 100),
                   "runs_always_in_pct": band((inside(W["value"]) == 1).astype(float), 100), "runs_never_in_pct": band((inside(W["value"]) == 0).astype(float), 100)}
    out["how_it_turns"] = {"smallest_gap_when_turned": float(e[m].min()), "largest_gap_when_not_turned": float(e[~m].max()),
                           "turned_after_100_per_run": band(m[100:].sum(0)), "largest_turn": float(size.max()), "ends_in_39_41_pct": float(100 * (np.abs(W["knob"][-1] - 40) <= 1).mean())}
    del e, m, size
    # 「中」とする幅を変える：39・41は、ちょうど±1の端にあたる
    rows = [{"near": n, "fine": band(inside(F["value"], near=n), 100), "whole": band(inside(W["value"], near=n), 100)} for n in (.5, .9, 1.0, 1.1, 1.5, 2.0, 3.0)]
    out["by_near"] = rows; wcsv(RES / "by_near.csv", rows)
    kn = W["knob"][-1]; pick = [int(np.argmax(kn == 40)), int(np.argmax(kn == 42))]; path = {"end40": W["value"][:, pick[0]], "end42": W["value"][:, pick[1]]}
    out["picked_runs"] = [p + 1 for p in pick]; del F, W
    # 測りのぶれの大きさ
    rows, spread = [], []
    for s in (0, .25, .5, .75, 1, 2):
        y = s * z if s else None; W = steer(y, step=1.0); r = {"noise": float(s), **pair(y)}
        if s == 0:
            r = {k: ([v[0]] * 3 if isinstance(v, list) else v) for k, v in r.items()}
        r["turns_whole"] = band(W["moved"].sum(0)) if s else [float(W["moved"].sum())] * 3; rows.append(r)
        d = ends(W); n = sum(d.values()); spread.append({"noise": float(s), **{f"dial{k}": 100 * d.get(k, 0) / n for k in range(36, 47)}})
    out["by_noise"] = rows; wcsv(RES / "by_noise.csv", rows); out["end_dial_pct"] = spread; wcsv(DATA / "end_dial_pct.csv", spread)
    # ぶれのない場：始めの値と、止まる所・回した回数（1刻みずつの計算）
    rows = []
    for a in (0, 10, 20, 25, 30, 35, 45, 50, 60):
        R = steer(start=a, step=1.0); rows.append({"start": a, "stops_at": float(R["value"][-1, 0]), "over": float(R["value"].max() - AIM), "turns": int(R["moved"].sum())})
    out["plain_stops"] = rows; wcsv(RES / "plain_stops.csv", rows)
    P = steer(step=1.0)["value"][:, 0]; P0 = steer()["value"][:, 0]
    # 置き方を変える（どれもぶれ0.5）
    j = make_jumps(); y = NOISE * make_noise(ticks=LONG, runs=LONG_RUNS); rows = []
    for nm, r in (("主な場", pair(x)), ("目盛りの幅0.25", pair(x, step=.25)), ("目盛りの幅0.5", pair(x, step=.5)), ("目盛りの幅2", pair(x, step=2.0)), ("切り上げ", pair(x, how="up")),
                  ("5%ずつ", pair(x, share=.05)), ("30%ずつ", pair(x, share=.3)), ("遅れ0", pair(x, delay=0)), ("遅れ6", pair(x, delay=6)),
                  ("始めの値30", pair(x, start=30)), ("始めの値60", pair(x, start=60)), ("急な動きもある場", pair(y, jumps=j, start=AIM))):
        rows.append({"case": nm, **r})
    out["cases"] = rows; wcsv(RES / "cases.csv", rows); out["round_up_over_plain"] = float(overshoot(steer(step=1.0, how="up")["value"])[0])
    # もっと長く続ける（急な動きなし、1,100刻み・4,000回）
    V = steer(y, step=1.0)["value"]
    out["longer"] = [{"from": a, "to": a + 99, "whole": band(inside(V[:a + 100], a), 100)} for a in (101, 201, 501, 1001)]; del V, j, y
    out["remake"] = [{"seed": s, **{k: v for k, v in pair(NOISE * make_noise(s)).items() if k != "change"}} for s in SEEDS]
    dump("a3306_main.json", out)
    wcsv(DATA / "paths.csv", [{"tick": t, "plain_fine": float(P0[t]), "plain_whole": float(P[t]), "noise05_end40": float(path["end40"][t]), "noise05_end42": float(path["end42"][t])} for t in range(301)])

    # ---- 図1 ----
    fig, ax = plt.subplots(figsize=(9.6, 4.5)); w = .38
    for i, r in enumerate(out["by_noise"]):
        for k, c, dx, nm in (("fine", BLUE, -w / 2, "細かく回せる"), ("whole", PURPLE, w / 2, "1目盛りずつ（四捨五入）")):
            ax.bar(i + dx, r[k][0], w * .94, color=c, label=nm if i == 0 else None); bars(ax, i + dx, r[k])
            ax.text(i + dx, r[k][0] + 2, lab(r[k][0], 2), ha="center", fontsize=8.2)
    ax.set_xticks(range(6)); ax.set_xticklabels([f"{r['noise']:g}" for r in out["by_noise"]]); ax.set_ylim(0, 124); ax.set_yticks(range(0, 101, 20))
    ax.set_xlabel("測りのぶれ（標準偏差）"); ax.set_ylabel("狙いの±1の中にいる時間（%）"); ax.legend(frameon=False, fontsize=10, ncol=2, loc="upper right")
    ax.set_title("測りのぶれが小さいと1目盛りずつの方が短く、1と2ではわずかに長い（遅れ3刻み・15%ずつ）", fontsize=12)
    save(fig, "a3306_inside_by_noise.png", SRC)
    # ---- 図2 ----
    fig, ax = plt.subplots(figsize=(9.4, 4.5)); t = np.arange(121)
    ax.axhspan(39, 41, color=LIGHT, alpha=.45, lw=0, label="狙いの±1"); ax.axhline(AIM, color=INK, lw=.8, ls=":")
    ax.plot(t, P0[:121], color=BLUE, lw=1.8, label="細かく回せる・ぶれなし"); ax.plot(t, P[:121], color=PURPLE, lw=2, label="1目盛りずつ・ぶれなし")
    ax.plot(t, path["end42"][:121], color=PURPLE, lw=1.5, ls="--", label="1目盛りずつ・ぶれ0.5（外で止まった回）"); ax.plot(t, path["end40"][:121], color=PURPLE, lw=1.5, ls=":", label="1目盛りずつ・ぶれ0.5（中で止まった回）")
    ax.text(121, P[120] + .35, f"{P[120]:.0f}", va="center", fontsize=10); ax.text(121, path["end42"][120] - .35, f"{path['end42'][120]:.0f}", va="center", fontsize=10); ax.text(121, 40, "40", va="center", fontsize=10)
    ax.set_xlim(0, 120); ax.set_ylim(18, 48); ax.set_xlabel("刻み"); ax.set_ylabel("値"); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("1目盛りずつだと、狙いから離れた所で止まることがある（遅れ3刻み・15%ずつ）", fontsize=12)
    save(fig, "a3306_where_it_stops.png", SRC)
    # ---- 図3 ----
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.9), sharey=True)
    for a, r in zip(ax, [r for r in spread if r["noise"] in (0, .25, .5, 1)]):
        a.axvspan(38.5, 41.5, color=LIGHT, alpha=.45, lw=0, label="止まれば±1の中"); a.bar(range(37, 45), [r[f"dial{k}"] for k in range(37, 45)], .7, color=PURPLE, label="1目盛りずつ")
        for k in range(37, 45):
            v = r[f"dial{k}"]
            if v > 0:
                a.text(k, v + 1.5, lab(v, 1), ha="center", fontsize=8.5)
        a.set_title(f"ぶれ{r['noise']:g}", fontsize=11.5); a.set_xticks(range(37, 45)); a.set_xlim(36.4, 44.6); a.set_xlabel("つまみの位置"); a.set_ylim(0, 112); a.set_yticks(range(0, 101, 20))
    ax[0].set_ylabel("回の割合（%）"); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, ncol=2, loc="lower right", bbox_to_anchor=(1, -.06))
    fig.suptitle("300刻み目のつまみの位置：ぶれがないと43の1か所、ぶれがあると40のまわりへ散る", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3306_end_dial.png", SRC)


if __name__ == "__main__":
    main()
