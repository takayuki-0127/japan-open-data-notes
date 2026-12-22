"""2982 空いた列へ自分で移る人が半分いると、頭の音で分けた決まりの待ちは、1列にまとめたときにどれだけ近づくのか？（受付の窓口）

共通の場（場の種2973、催し1,000回）。頭の音で10の窓口に分け、来る人の一部を「自分で移る人」とする。
窓口が空き、そこに誰も並んでいなければ、移る人のうちいちばん先に来て待っている人が移って受ける。移る時間は0。
移る人の割合を0〜全員で動かし、頭の音の待ちから1列の待ちまでの差が何%縮むかを数える。
"""
import heapq
import json
import time
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 2982
SRC = "出典：作成者が置いた架空の場（記事2982、乱数の種 2973・2982）"
SHARES_MOVE = (0., .1, .25, .5, .75, 1.)
REMAKE = (297301, 297302, 297303)          # 場を作り直す確かめの種
MIN = 60.0


def m3(v):
    """催しごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、催しを束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回の催しの振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def wmean(w):
    """催しごとの待ちの平均（分）"""
    return w.mean(1) / MIN


def wmax(w):
    """催しごとの待ちの最大（分）"""
    return w.max(1) / MIN


def part(w, who):
    """催しごとの、who に入る人だけの待ちの平均（分）"""
    return (w * who).sum(1) / np.maximum(who.sum(1), 1) / MIN


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif isinstance(v, list):
                o[k + "_p10"], o[k + "_p90"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(rows, key):
    """棒や折れ線に付ける幅（平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t2(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def run_move(arr, own, mover, svc, k):
    """1回の催しを、来た順・終わった順に追う。返り値：待ち（秒）と、自分の窓口でない所で受けた人"""
    n = len(arr); q = [deque() for _ in range(k)]; mv = deque(); done = [False] * n; idle = [True] * k
    wait = [0.] * n; fin = []; moved = [False] * n; i = 0

    def begin(p, w, t):
        done[p] = True; wait[p] = t - arr[p]; idle[w] = False; heapq.heappush(fin, (t + svc[p], w))
        moved[p] = w != own[p]

    while i < n or fin:
        if fin and (i >= n or fin[0][0] <= arr[i]):          # 窓口が1つ空く
            t, w = heapq.heappop(fin); idle[w] = True
            while q[w] and done[q[w][0]]: q[w].popleft()
            if q[w]: begin(q[w].popleft(), w, t); continue
            while mv and done[mv[0]]: mv.popleft()
            if mv: begin(mv.popleft(), w, t)
        else:                                                # 1人来る
            w = own[i]; t = arr[i]
            if idle[w]: begin(i, w, t)
            else:
                e = [j for j in range(k) if idle[j]] if mover[i] else []
                if e: begin(i, e[0], t)
                else:
                    q[w].append(i)
                    if mover[i]: mv.append(i)
            i += 1
    return wait, moved


def closer(x, y, z):
    """x（頭の音）から z（1列）までの差のうち、y（移る人がいるとき）で縮んだ割合（%）"""
    return 100 * (x - y) / (x - z)


def measure(F, V, k, qs):
    own = best_cut(k)[F["row"]]; w0 = serve_lines(F["arr"], own, F["svc"], k)[0]; w1 = serve_one(F["arr"], F["svc"], k)[0]
    ends = {"windows": k, "name_mean": m3(wmean(w0)), "one_mean": m3(wmean(w1)), "name_max": m3(wmax(w0)), "one_max": m3(wmax(w1)), "gap_mean": m3(wmean(w0) - wmean(w1))}
    A, O, S = F["arr"].tolist(), own.tolist(), F["svc"].tolist(); rows = []
    for q in qs:
        mv = V < q; R = [run_move(a, o, m, s, k) for a, o, m, s in zip(A, O, mv.tolist(), S)]
        W = np.array([x[0] for x in R]); go = np.array([x[1] for x in R])
        r = {"movers_pct": 100 * q, "windows": k, "mean": m3(wmean(W)), "swing": swing(wmean(W)), "max": m3(wmax(W)),
             "closer_mean_pct": b3(closer, wmean(w0), wmean(W), wmean(w1)), "closer_max_pct": b3(closer, wmax(w0), wmax(W), wmax(w1)),
             "moved_people": m3(go.sum(1)), "max_abs_diff_from_name_sec": float(abs(W - w0).max())}
        if q > 0:
            r["mover_wait"] = m3(part(W, mv)); r["mover_wait_before"] = m3(part(w0, mv)); r["moved_of_movers_pct"] = b3(lambda x, y: 100 * x / y, go.sum(1), mv.sum(1))
        if q < 1:
            r["stayer_wait"] = m3(part(W, ~mv)); r["stayer_wait_before"] = m3(part(w0, ~mv)); r["stayer_change"] = m3(part(W, ~mv) - part(w0, ~mv))
        rows.append(r)
    return ends, rows


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); V = np.random.default_rng([NO, 4]).random(F["u"].shape)
    ends, rows = measure(F, V, 10, SHARES_MOVE); res["ends"] = ends; res["by_movers"] = rows; res["main"] = rows[3]
    G = make_field(peak_share=.25); res["settings"] = []
    for name, f, k in (("窓口6", F, 6), ("2時間に均した来方", G, 10)):
        e, r = measure(f, V, k, (.1, .5)); res["settings"].append({"name": name, "ends": e, "rows": r})
    res["remake"] = []
    for sd in REMAKE:
        e, r = measure(make_field(sd), V, 10, (.1, .5))
        res["remake"].append({"seed": sd, "name_mean": e["name_mean"], "one_mean": e["one_mean"], "half_mean": r[1]["mean"], "closer_10pct": r[0]["closer_mean_pct"], "closer_50pct": r[1]["closer_mean_pct"]})

    json.dump(res, open(RES / "a2982_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    keep = ("movers_pct", "mean", "swing", "max", "closer_mean_pct", "closer_max_pct", "moved_people")
    write_csv(RES / "by_movers.csv", [{k: r[k] for k in keep} for r in rows])
    write_csv(RES / "settings.csv", [{"name": s["name"], "name_mean": s["ends"]["name_mean"], "one_mean": s["ends"]["one_mean"], **{k: r[k] for k in keep}} for s in res["settings"] for r in s["rows"]])
    write_csv(DATA / "who_waits.csv", [{"movers_pct": r["movers_pct"], "mover_wait": r["mover_wait"], "stayer_wait": r["stayer_wait"], "stayer_wait_before": r["stayer_wait_before"]} for r in rows if 0 < r["movers_pct"] < 100])

    x = [r["movers_pct"] for r in rows]
    # 図1：近づいた割合
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    for key, ls, mk, lb in (("closer_mean_pct", "-", "o", "待ちの平均で見る"), ("closer_max_pct", "--", "s", "待ちの最大で見る")):
        y, e = err(rows, key); ax.errorbar(x, y, yerr=e, color=PURPLE, ls=ls, marker=mk, ms=6, ecolor=INK, elinewidth=1, label=lb, mfc=PURPLE if ls == "-" else "white")
        for a, b in zip(x, y):
            if 0 < a < 100: ax.annotate(f"{round_half_up(b, 1)}%", (a, b), xytext=((0, 17) if a >= 50 else (-6, 5)) if ls == "-" else (4, -17), textcoords="offset points", ha=("center" if a >= 50 else "right") if ls == "-" else "left", fontsize=9.5)
    ax.axhline(100, color=ORANGE, lw=1.6); ax.text(1, 102, "1列にまとめたとき（100%）", fontsize=9.5)
    ax.axhline(0, color=BLUE, lw=1.6); ax.text(99, 2, "頭の音のまま、だれも移らない（0%）", ha="right", fontsize=9.5)
    ax.set_ylim(-4, 112); ax.set_xlim(-3, 103); ax.set_xticks(x); ax.set_xlabel("空いた窓口へ自分で移る人の割合（%）"); ax.set_ylabel("1列の待ちまでの差が縮んだ割合（%）")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .1)); ax.set_title("1割が移るだけで、平均の差は4割あまり縮む")
    save(fig, "a2982_closer.png", SRC + "。移る時間は0と置いた。縦の細い線は引き直しの幅")

    # 図2：待ちの平均と最大（分）
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.4))
    for ax, key, tt, top in ((axes[0], "mean", "待ちの平均", 3.8), (axes[1], "max", "待ちの最大（1回でいちばん待つ人）", 31)):
        y, e = err(rows, key); ax.errorbar(x, y, yerr=e, color=PURPLE, ls="--", marker="o", ms=6, ecolor=INK, elinewidth=1, label="頭の音＋移る人")
        ax.axhline(ends["name_" + key][0], color=BLUE, lw=1.8, label="頭の音のまま"); ax.axhline(ends["one_" + key][0], color=ORANGE, lw=1.8, label="1列")
        for a, b in zip(x[1:], y[1:]): ax.annotate(t2(b), (a, b), xytext=(3, 8), textcoords="offset points", fontsize=9.5)
        ax.set_ylim(0, top); ax.set_xticks(x); ax.set_xlabel("自分で移る人の割合（%）"); ax.set_title(tt, fontsize=12)
    axes[0].set_ylabel("待ち（分）"); axes[1].legend(frameon=False, loc="center right"); fig.tight_layout()
    save(fig, "a2982_wait.png", SRC + "。窓口10。左右で縦の目盛りが違う")

    # 図3：移らない人の待ちも縮む
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); mid = [r for r in rows if 0 < r["movers_pct"] < 100]; p = np.arange(len(mid))
    for dx, key, c, h, lb in ((-.27, "stayer_wait_before", BLUE, "", "移らない人：だれも移らないとき"), (0, "stayer_wait", PURPLE, "//", "移らない人：移る人がいるとき"), (.27, "mover_wait", PURPLE, "..", "移る人：移る人がいるとき")):
        y, e = err(mid, key); ax.bar(p + dx, y, .25, yerr=e, color=c, hatch=h, edgecolor="white", error_kw={"ecolor": INK, "elinewidth": 1}, label=lb)
        for i, v in zip(p, y): ax.text(i + dx, v + .08, t2(v), ha="center", fontsize=9)
    ax.set_xticks(p); ax.set_xticklabels([f"{int(r['movers_pct'])}%" for r in mid]); ax.set_xlabel("自分で移る人の割合"); ax.set_ylabel("待ちの平均（分）"); ax.set_ylim(0, 5); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("自分では動かない人の待ちも短くなる")
    save(fig, "a2982_who.png", SRC + "。窓口10。棒の先の細い線は1,000回の平均の幅")
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
