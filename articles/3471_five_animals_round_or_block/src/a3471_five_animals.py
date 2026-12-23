"""3471 割合が2ポイントずつ違う5匹を1分で一巡して見るのと、1匹ずつ2時間続けて見るのとで、割合がいちばん高い1匹を言い当てる日は何%と何%なのか？（行動の記録の刻み）

5匹の行動を4,000日作り、一巡して「その瞬間」を付ける見方と、2時間ずつ続けて時間で計る見方で、いちばん高い1匹を当てる日を数える。
一巡にかける時間、1回の長さ、割合の差、1日の中で行動が減っていく場、作り直し5通りも比べる。
"""
import json, time
from math import erf
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_field, is_on, truth, mean_band, gap_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, SEC, TAIL, RES, DATA, BLUE, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空の行動の記録（記事3471。乱数の種 3471）"
REMAKE = [346501, 346502, 346503, 346504, 346505]
SHARES = (.21, .23, .25, .27, .29)                # G1〜G5 の置いた割合
BLOCK = 720_000                                   # 2時間（0.01秒）
ROUNDS = (1, 2, 5, 10, 20)                        # 一巡にかける時間（分）


def r4(z):
    """小数4桁に四捨五入（中の並びも同じに）"""
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, (np.integer, np.bool_)) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def flat(name, b):
    """値・幅の下・幅の上を3つの列にする"""
    return {name: b[0], name + "_low": b[1], name + "_high": b[2]}


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def pct(b):
    return [100 * v for v in b]


def show(v, nd=1):
    return f"{round_half_up(round(float(v), 9), nd):,.{nd}f}"


def span(rows, key):
    """作り直し5通りの最小と最大"""
    v = [x[key] for x in rows]
    return [min(v), max(v)]


def slow_line(F, r):
    """別の作り：r 日目を0.01秒ごとの列にする（していれば True）"""
    x = np.zeros(F["day"] + TAIL, bool)
    for b, s in zip(F["begin"][r], F["stop"][r]):
        x[max(b, 0):max(s, 0)] = True
    return x


def strip(ax, y, F, r=0, face=LIGHT, minutes=5):
    """見本図の1行：していた時間の帯"""
    for b, s in zip(F["begin"][r], F["stop"][r]):
        if s > max(b, 0) and b < minutes * 6000:
            ax.broken_barh([(max(b, 0) / 100, (min(s, minutes * 6000) - max(b, 0)) / 100)], (y - .32, .64), facecolor=face, edgecolor=INK, lw=.6)


def ticks_row(ax, y, m, step, color, minutes=5, hatch=None):
    """見本図の1行：「していた」と付いた刻み"""
    for j in range(minutes * 60 // step):
        ax.broken_barh([(j * step, step)], (y - .32, .64), facecolor=color if m[j] else "white", edgecolor=INK, lw=.6, hatch=hatch if m[j] else None)


def times(k, a):
    """k 分で一巡するとき、a 番目の1匹を見る時刻（2時間の区切りの中）"""
    return np.arange(120 // k) * k * 60 * SEC + int(k * 60 * SEC * a / 5)


def watch(seed=3471, days=4000, shares=SHARES, bout=60, rounds=(1,), swing=None):
    """5匹×2時間の区切り5つを別々に作ってつなぐ。swing：区切りごとに割合へ掛ける数
    返り値：一巡の「していた」の数［日×匹］、区切りごとの時間で計った割合［日×匹×区切り］、1日の割合［日×匹］"""
    sw = swing or [1] * 5; R = {k: np.zeros((days, 5)) for k in rounds}; C = np.zeros((days, 5, 5))
    for a in range(5):
        for h in range(5):
            F = make_field(seed=seed, days=days, share=shares[a] * sw[h], bout=bout, who=a * 5 + h, day=BLOCK); C[:, a, h] = truth(F)
            for k in rounds:
                R[k][:, a] += is_on(F, times(k, a)).sum(1)
    return R, C, C.mean(2)


def best(V, k=4):
    """いちばん大きい値が k 番目の1匹か（同じ値で並んだら等分）"""
    top = V == V.max(1, keepdims=True); return top[:, k] / top.sum(1)


def day_best(V, full):
    """その日に本当にいちばん多かった1匹を当てたか（同じ値で並んだら等分）"""
    top = V == V.max(1, keepdims=True); return (top * (full == full.max(1, keepdims=True))).sum(1) / top.sum(1)


def blocks(C, order=(0, 1, 2, 3, 4)):
    """a 番目の1匹を order[a] 番目の2時間に見たときの値"""
    return np.stack([C[:, a, order[a]] for a in range(5)], 1)


def line(case, R, C, full, order=(0, 1, 2, 3, 4), k=1):
    c = blocks(C, order); x, y, z = best(R[k]), best(c), best(full)
    return {"case": case, "days": len(full), "round_min": k, **flat("round_pct", pct(mean_band(x))), **flat("block_pct", pct(mean_band(y))), **flat("all_day_pct", pct(mean_band(z))), **flat("round_minus_block_point", pct(gap_band(x, y))),
            **flat("round_minus_all_day_point", pct(gap_band(x, z))), **flat("day_best_round_pct", pct(mean_band(day_best(R[k], full)))), **flat("day_best_block_pct", pct(mean_band(day_best(c, full))))}


def near_pick(bout=60, shares=SHARES, minutes=1):
    """近い式：1匹ごとの見込みの散らばりを式で出し、左右対称の山の形と見て、G5 の値がいちばん大きくなる日（%）。一巡・続けて・ずっとの順"""
    p = np.array(shares); v = p * (1 - p); tau = bout * (1 - p); st = 60 * minutes; r = np.exp(-st / tau); T = 7200.
    out = {}
    for name, var in (("round", v * (1 + r) / (1 - r) * st / 36000), ("block", 2 * v * tau / T * (1 - tau / T * (1 - np.exp(-T / tau)))), ("all_day", 2 * v * tau / 36000)):
        sd = np.sqrt(var); x = np.linspace(p[4] - 8 * sd[4], p[4] + 8 * sd[4], 4001); w = np.exp(-((x - p[4]) / sd[4]) ** 2 / 2)
        for k in range(4):
            w = w * np.array([.5 * (1 + erf(z)) for z in (x - p[k]) / sd[k] / 2 ** .5])
        out[name] = 100 * float(w.sum() * (x[1] - x[0]) / sd[4] / (2 * np.pi) ** .5)
    return out


def main():
    t0 = time.time(); out = {"field_check": check_field()}; X = watch(rounds=ROUNDS); R, C, full = X; rows = [line("main", *X)]; out["main"] = rows[0]
    out["near_pick_pct"] = {"main": near_pick(), **{"bout_%d" % b: near_pick(b) for b in (3, 10, 300)}, "gap_1_point": near_pick(shares=(.23, .24, .25, .26, .27)), "gap_4_point": near_pick(shares=(.17, .21, .25, .29, .33)),
                            **{"round_%d_min" % k: near_pick(minutes=k)["round"] for k in ROUNDS}}
    c = blocks(C); looks = 600
    out["off_from_that_day_sd_point"] = {"round": 100 * (R[1] / looks - full).std(ddof=1), "block": 100 * (c - full).std(ddof=1)}
    out["true_share_sd_by_day_point"] = 100 * float(np.mean(full.std(0, ddof=1))); out["true_mean_by_animal_pct"] = 100 * full.mean(0)
    out["round_mean_by_animal_pct"] = 100 * R[1].mean(0) / looks; out["block_mean_by_animal_pct"] = 100 * c.mean(0); out["round_tie_days_pct"] = 100 * ((R[1] == R[1].max(1, keepdims=True)).sum(1) > 1).mean()
    out["picked_pct"] = {"round": [100 * best(R[1], k).mean() for k in range(5)], "block": [100 * best(c, k).mean() for k in range(5)], "all_day": [100 * best(full, k).mean() for k in range(5)]}
    by_round = [line("round_%d_min" % k, *X, k=k) for k in ROUNDS]
    # 別の作り：始めの2日について、0.01秒ごとの列から数え直す
    n = bad = 0
    for a in range(5):
        tot = np.zeros(2); h_ok = 0
        for h in range(5):
            F = make_field(seed=3471, days=4000, share=SHARES[a], bout=60, who=a * 5 + h, day=BLOCK)
            if h == 0:
                day1 = {"begin": F["begin"][:1].copy(), "stop": F["stop"][:1].copy(), "day": BLOCK}; keep = [day1] if a == 0 else keep + [day1]
            for r in range(2):
                s = slow_line(F, r); tot[r] += s[times(1, a)].sum(); bad += int(s[:BLOCK].mean() != C[r, a, h]); n += 1
        bad += int((tot != R[1][:2, a]).sum()); n += 2
    out["slow_check"] = {"values": n, "mismatch": bad}; print("main", round(time.time() - t0, 1))
    pick = best(R[1]), best(c), best(full); csv = [{"day": i + 1, **{"round_G%d" % (a + 1): int(R[1][i, a]) for a in range(5)}, **{"block_pct_G%d" % (a + 1): 100 * c[i, a] for a in range(5)}, **{"all_day_pct_G%d" % (a + 1): 100 * full[i, a] for a in range(5)}} for i in range(len(full))]
    for b in (3, 10, 300):
        rows.append(line("bout_%d" % b, *watch(bout=b, days=2000)))
    rows.append(line("gap_1_point", *watch(shares=(.23, .24, .25, .26, .27), days=2000))); rows.append(line("gap_4_point", *watch(shares=(.17, .21, .25, .29, .33), days=2000)))
    Y = watch(swing=[1.3, 1.15, 1, .85, .7]); fall = [line("falling_G5_last", *Y), line("falling_G5_middle", *Y, order=(0, 1, 3, 4, 2)), line("falling_G5_first", *Y, order=(4, 3, 2, 1, 0))]
    redo = []
    for s in REMAKE:
        Z = watch(s); x, y, z = [100 * best(v).mean() for v in (Z[0][1], blocks(Z[1]), Z[2])]; redo.append({"seed": s, "round_pct": x, "block_pct": y, "round_minus_block_point": x - y, "all_day_pct": z})
    out["remake"] = {k: span(redo, k) for k in ("round_pct", "block_pct", "round_minus_block_point", "all_day_pct")}
    (RES / "a3471_main.json").write_text(json.dumps(r4(out), ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_condition.csv", rows + fall); write_csv(RES / "by_round_time.csv", by_round); write_csv(RES / "remake.csv", redo); write_csv(DATA / "per_day.csv", csv)
    print("count", round(time.time() - t0, 1))

    # ---- 図1：2つの見方 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9)); ax = axes[0]
    for a in range(5):
        strip(ax, 4 - a, keep[a]); t = times(1, a)[:5]; ax.plot(t / SEC, np.full(5, 4 - a), "v", ms=8, mfc=BLUE, mec=INK, mew=.8, zorder=5)
    ax.set_xlim(-3, 303); ax.set_xticks(range(0, 301, 60)); ax.set_yticks(range(4, -1, -1), ["G%d" % (a + 1) for a in range(5)]); ax.set_xlabel("1日目の始まりからの秒"); ax.set_title("1分で一巡（始めの5分）")
    ax = axes[1]
    for a in range(5):
        ax.broken_barh([(2 * a, 2)], (4 - a - .32, .64), facecolor=GREEN, edgecolor=INK, lw=.6)
    ax.set_xlim(0, 10); ax.set_xticks(range(0, 11, 2)); ax.set_yticks(range(4, -1, -1), ["G%d" % (a + 1) for a in range(5)]); ax.set_xlabel("1日の始まりからの時間"); ax.set_title("1匹ずつ2時間続けて（1日の全部）")
    fig.legend(handles=[Patch(fc=LIGHT, ec=INK, label="していた時間"), Line2D([], [], ls="", marker="v", mfc=BLUE, mec=INK, ms=8, label="「その瞬間」を見る時刻"), Patch(fc=GREEN, ec=INK, label="続けて見る2時間")], ncol=3, frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, -.07)); fig.tight_layout()
    save(fig, "a3471_two_ways_to_watch.png", SRC, y=-.09)

    def bars(ax, i, x, w=.26):
        for dx, k, kw in ((-w, "round_pct", dict(color=BLUE)), (0, "block_pct", dict(color=GREEN)), (w, "all_day_pct", dict(facecolor="white", edgecolor=GREEN, linewidth=1.6))):
            ax.bar(i + dx, x[k], w * .92, **kw); ax.errorbar(i + dx, x[k], yerr=[[x[k] - x[k + "_low"]], [x[k + "_high"] - x[k]]], color=INK, lw=1, capsize=2.5); ax.text(i + dx, x[k + "_high"] + 1.3, show(x[k]), ha="center", fontsize=9)
    key = [Patch(fc=BLUE, label="1分で一巡"), Patch(fc=GREEN, label="1匹ずつ2時間"), Patch(fc="white", ec=GREEN, lw=1.6, label="5匹とも10時間ずっと見る"), Line2D([], [], color=INK, lw=1, label="95%の幅")]

    # ---- 図2：1回の長さ・割合の差ごと ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, gridspec_kw={"width_ratios": [4, 3]}); by = {x["case"]: x for x in rows}
    for ax, ks, ls, tt, xl in ((axes[0], ("bout_3", "bout_10", "main", "bout_300"), ("3秒", "10秒", "60秒（主）", "300秒"), "1回の長さを替える（2ポイントおき）", "1回の長さの平均"), (axes[1], ("gap_1_point", "main", "gap_4_point"), ("1ポイント", "2ポイント（主）", "4ポイント"), "割合の差を替える（1回60秒）", "となりの1匹との割合の差")):
        for i, k in enumerate(ks):
            bars(ax, i, by[k])
        ax.axhline(20, color=INK, ls=":", lw=1); ax.set_xticks(range(len(ks)), ls); ax.set_title(tt); ax.set_xlabel(xl); ax.set_ylim(0, 108)
    axes[0].set_ylabel("G5 を言い当てる日（%）"); fig.legend(handles=key + [Line2D([], [], color=INK, ls=":", lw=1, label="でたらめに選んだとき20%")], ncol=5, frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, -.06)); fig.tight_layout()
    save(fig, "a3471_by_condition.png", SRC, y=-.08)

    # ---- 図3：一巡にかける時間、見る順番 ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True); ax = axes[0]; p = np.arange(5); m = out["main"]
    ax.errorbar(p, [x["round_pct"] for x in by_round], yerr=[[x["round_pct"] - x["round_pct_low"] for x in by_round], [x["round_pct_high"] - x["round_pct"] for x in by_round]], fmt="-o", color=BLUE, ecolor=INK, elinewidth=1, capsize=3, lw=2, label="一巡して見る")
    for i, x in enumerate(by_round):
        ax.text(i + .08, x["round_pct_high"] + 1.3, show(x["round_pct"]), fontsize=9.5)
    ax.axhline(m["block_pct"], color=GREEN, lw=2, label="1匹ずつ2時間（%s%%）" % show(m["block_pct"])); ax.axhline(m["all_day_pct"], color=GREEN, lw=1.6, ls="--", label="10時間ずっと見る（%s%%）" % show(m["all_day_pct"]))
    ax.set_xticks(p, ["%d分\n（%d回）" % (k, 600 // k) for k in ROUNDS]); ax.set_xlabel("一巡にかける時間（1匹を見る回数）"); ax.set_ylabel("G5 を言い当てる日（%）"); ax.set_title("一巡を遅くする"); ax.legend(frameon=False, fontsize=9.5, loc="lower left"); ax.set_ylim(0, 108)
    ax = axes[1]
    for i, x in enumerate(fall):
        bars(ax, i, x)
    ax.set_xticks(range(3), ["最後の2時間", "真ん中の2時間", "最初の2時間"]); ax.set_xlabel("続けて見るとき、G5 を見る時間"); ax.set_title("1日の中で行動が減っていく場"); ax.legend(handles=key, frameon=False, fontsize=9, ncol=2, loc="upper left"); fig.tight_layout()
    save(fig, "a3471_round_time_and_order.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
