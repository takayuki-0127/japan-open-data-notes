"""2845 締め時刻を合図から数えるのと、本人がスタートの線を越えてから数えるのとで、
列の後ろから出た人の止められる割合は何ポイント違うのか？（関門の時刻）

共通の場（乱数の種2841、催し200回）の同じ人・同じ進み方に、2通りの数え方で同じ締め時刻を当てる。
並びが速さの順に近い場合の振れだけ、乱数の種 [2845, 催し] を使う。作り直しは種 284501〜284503。
"""
import json
import time
from collections import defaultdict
from math import erf, sqrt
import numpy as np
import matplotlib.pyplot as plt
import common as c

R = c.round_half_up
SRC = "出典：作成者が置いた架空の長い距離の催し（記事2845、共通の場の乱数の種 2841）"
POS, CLOSE = c.base_setting()
N, EV = c.N_ENTRY, c.N_EVENT


def st(x, nd=4):
    """催しごとの値の平均・平均の標準誤差・10%点・90%点・最小・最大"""
    x = np.asarray(x, dtype=float)
    return {"mean": R(x.mean() + 0.0, nd), "se": R(x.std(ddof=1) / np.sqrt(len(x)), nd), "q10": R(c.q_inv(x, .1), nd),
            "q90": R(c.q_inv(x, .9), nd), "min": R(x.min() + 0.0, nd), "max": R(x.max(), nd)}


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def whisk(ax, x, s, horizontal=False, color=None):
    """10%点〜90%点のひげ"""
    lo, hi = s["mean"] - s["q10"], s["q90"] - s["mean"]
    k = {"xerr" if horizontal else "yerr": [[max(lo, 0)], [max(hi, 0)]]}
    a = (s["mean"], x) if horizontal else (x, s["mean"])
    ax.errorbar(*a, **k, color=color or c.INK, capsize=3, lw=1.2, fmt="none")


def head(t0):
    got = c.field_check()
    assert got == c.FIELD_EXPECTED
    print("field ok", round(time.time() - t0, 1), flush=True)
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}}

GAP = c.LINE_GAP
GROUPS = {"back1000": (4000, 5000), "front1000": (0, 1000), "all": (0, 5000), "back100": (4900, 5000)}


def rank_of(x):
    """小さい順に並べたときの順（0始まり）"""
    return np.argsort(np.argsort(x, kind="stable"), kind="stable")


def delay(rk, gap):
    return np.floor(rk * gap + .5).astype(np.int64)


def one_event(T, rk, gap, groups):
    """1回の催しで、列の組ごとに、線から・合図からの止められた関門の割合（%）を返す"""
    s0, s1 = c.judge(T, CLOSE), c.judge(T + delay(rk, gap)[None, :], CLOSE)
    out = {}
    for g, (a, b) in groups.items():
        sel = (rk >= a) & (rk < b); n = b - a
        out[g] = (np.bincount(s0[sel], minlength=7) / n * 100, np.bincount(s1[sel], minlength=7) / n * 100)
    return out


def pack(rows):
    """催しごとの（線から, 合図から）の表を要約"""
    L = np.array([x[0] for x in rows]); G = np.array([x[1] for x in rows])
    l, g = L[:, :5].sum(1), G[:, :5].sum(1)
    return {"line_pct": st(l), "gun_pct": st(g), "diff_pt": st(g - l),
            "line_by_gate_pct": [R(x, 4) for x in L[:, :5].mean(0)], "gun_by_gate_pct": [R(x, 4) for x in G[:, :5].mean(0)],
            "line_late_pct": R(L[:, 5].mean(), 4), "gun_late_pct": R(G[:, 5].mean(), 4),
            "line_finish_pct": R(L[:, 6].mean(), 4), "gun_finish_pct": R(G[:, 6].mean(), 4)}


def formula_gate1(a, b, gap):
    """式：線から数えた締めまでの残りが（3,600秒−線を越えるまで）になるとき、1kmの時間だけで関門1に間に合わない割合（%）"""
    d = delay(np.arange(a, b), gap); lim = (CLOSE[0] - d) / 60 / POS[0]
    x = (np.log(lim / 7.0) + .18 ** 2 / 2) / .18
    return float(np.mean([.5 * (1 - erf(v / sqrt(2))) for v in x]) * 100)


def main():
    t0 = time.time(); out = head(t0)
    dec = {f"{k + 1}": (500 * k, 500 * (k + 1)) for k in range(10)}
    res = defaultdict(list); decs = defaultdict(list); solo = []; added = []; events = []
    sets = [("random", .12), ("random", .06), ("random", .24), ("pace_order", .12)]
    for r in range(EV):
        d = c.draw(r); T, D, m, p = c.pass_times(d, POS, detail=True)
        rk = {"random": rank_of(d["u"]), "pace_order": rank_of(p * np.exp(.08 * np.random.default_rng([2845, r]).standard_normal(N)))}
        for nm, gap in sets:
            for g, v in one_event(T, rk[nm], gap, GROUPS).items():
                res[nm, gap, g].append(v)
        for g, v in one_event(T, rk["random"], GAP, dec).items():
            decs[g].append(v)
        b = rk["random"] >= 4000; Tb = T[:, b]; Gb = Tb + delay(rk["random"], GAP)[b][None, :]
        # 関門を1つずつ別々に見たとき（ほかの関門がないとしたとき）に締めを過ぎる割合
        solo.append([(Tb > CLOSE[:, None]).mean(1) * 100, (Gb > CLOSE[:, None]).mean(1) * 100])
        # 合図からだけで止められる人は、線からなら最後にどうなるか
        s0, s1 = c.judge(Tb, CLOSE), c.judge(Gb, CLOSE); x = (s1 < 5) & (s0 >= 5)
        added.append([x.sum(), (x & (s0 == 5)).sum(), (x & (s0 == 6)).sum(), ((s0 < 5) & (s1 >= 5)).sum(), (x & (s1 == 0)).sum()])
        a = res["random", GAP, "back1000"][-1]
        events.append({"event": r + 1, "back1000_line_pct": R(a[0][:5].sum(), 4), "back1000_gun_pct": R(a[1][:5].sum(), 4), "diff_pt": R(a[1][:5].sum() - a[0][:5].sum(), 4)})
    print("main", round(time.time() - t0, 1), flush=True)
    out["setting"] = {"line_gap_s": GAP, "last_person_delay_s": int(delay(np.array([4999]), GAP)[0]), "back1000_first_delay_s": int(delay(np.array([4000]), GAP)[0]),
                      "back1000_mean_delay_s": R(delay(np.arange(4000, 5000), GAP).mean(), 4), "gates_km": [R(x, 4) for x in POS], "close_s": [int(x) for x in CLOSE]}
    out["main"] = {g: pack(res["random", GAP, g]) for g in GROUPS}
    A = np.array(added, dtype=float)
    out["back1000_added_people"] = {k: st(A[:, i]) for i, k in enumerate(["gun_only_stopped", "of_which_line_late_goal", "of_which_line_in_time", "line_only_stopped", "of_which_stopped_gate1"])}
    S = np.array(solo)
    out["back1000_each_gate_alone"] = [{"gate": k + 1 if k < 5 else "goal", "line_over_pct": R(S[:, 0, k].mean(), 4), "gun_over_pct": R(S[:, 1, k].mean(), 4), "diff_pt": st(S[:, 1, k] - S[:, 0, k])} for k in range(6)]
    out["formula_gate1"] = {g: {"line_pct": R(formula_gate1(*GROUPS[g], 0), 4), "gun_pct": R(formula_gate1(*GROUPS[g], GAP), 4)} for g in ("back1000", "front1000", "all")}
    out["by_position"] = [{"block": k, "from": dec[k][0] + 1, "to": dec[k][1], **{q: v for q, v in pack(decs[k]).items() if q in ("line_pct", "gun_pct", "diff_pt")}} for k in dec]
    rob = []
    for nm, gap in sets:
        for g in GROUPS:
            v = pack(res[nm, gap, g])
            rob.append({"order": nm, "gap_s": gap, "group": g, "line_pct": v["line_pct"]["mean"], "gun_pct": v["gun_pct"]["mean"], "diff_pt": v["diff_pt"]["mean"], "se": v["diff_pt"]["se"], "q10": v["diff_pt"]["q10"], "q90": v["diff_pt"]["q90"]})
    out["robust"] = rob
    out["remake"] = []
    for k in (1, 2, 3):
        a = []
        for r in range(100):
            d = c.draw(r, seed=284500 + k); a.append(one_event(c.pass_times(d, POS), rank_of(d["u"]), GAP, {"b": GROUPS["back1000"]})["b"])
        v = pack(a); out["remake"].append({"seed": 284500 + k, "events": 100, "line_pct": v["line_pct"]["mean"], "gun_pct": v["gun_pct"]["mean"], "diff_pt": v["diff_pt"]})
        print("remake", k, round(time.time() - t0, 1), flush=True)

    json.dump(out, open(c.RES / "a2845_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(c.RES / "robust.csv", rob)
    wcsv(c.DATA / "by_position.csv", [{"from": x["from"], "to": x["to"], "line_pct": x["line_pct"]["mean"], "gun_pct": x["gun_pct"]["mean"], "diff_pt": x["diff_pt"]["mean"], "diff_q10": x["diff_pt"]["q10"], "diff_q90": x["diff_pt"]["q90"]} for x in out["by_position"]])
    wcsv(c.DATA / "events_back1000.csv", events)

    # 図1：列の並びごと
    fig, ax = plt.subplots(figsize=(9, 4.4)); x = np.arange(10); bp = out["by_position"]
    for off, k, col, lab in ((-.2, "line_pct", c.LIGHT, "線を越えてから数える"), (.2, "gun_pct", c.BLUE, "合図から数える")):
        ax.bar(x + off, [b[k]["mean"] for b in bp], .38, color=col, label=lab)
        for i, b in enumerate(bp):
            whisk(ax, i + off, b[k], color=c.GRAY); ax.text(i + off, b[k]["q90"] + .5, f"{R(b[k]['mean'], 1):.1f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([f"{b['from']}〜\n{b['to']}" for b in bp], fontsize=8.5)
    ax.set_xlabel("列の並び（前から何人目か、500人ずつ）"); ax.set_ylabel("途中で止められた人の割合（%）"); ax.set_ylim(0, 40)
    ax.legend(frameon=False, loc="upper left"); ax.set_title("合図から数えると、列の後ろほど止められる割合が上がる")
    save = lambda f, n, t: c.save(f, n, SRC + t, y=-.03)
    save(fig, "a2845_by_position.png", "。棒は200回の平均、ひげは催しごとの値の10%点〜90%点")

    # 図2：列の後ろ1,000人、関門ごと
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3)); x = np.arange(5); b = out["main"]["back1000"]; al = out["back1000_each_gate_alone"]
    pl = [("最初に止められた関門（順に当てたとき）", b["line_by_gate_pct"], b["gun_by_gate_pct"]), ("関門を1つだけ置いたとき、締めを過ぎる割合", [a["line_over_pct"] for a in al[:5]], [a["gun_over_pct"] for a in al[:5]])]
    for ax, (tt, l, g) in zip(axes, pl):
        for off, v, col, lab in ((-.2, l, c.LIGHT, "線を越えてから数える"), (.2, g, c.BLUE, "合図から数える")):
            ax.bar(x + off, v, .38, color=col, label=lab)
            for i, q in enumerate(v): ax.text(i + off, q + .4, f"{R(q, 2):.2f}", ha="center", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([f"関門{i + 1}\n（{int(CLOSE[i] / 60)}分）" for i in range(5)]); ax.set_ylim(0, 34); ax.set_title(tt, fontsize=11.5); ax.set_ylabel("列の後ろ1,000人のうちの割合（%）")
    axes[0].legend(frameon=False); fig.tight_layout()
    save(fig, "a2845_by_gate.png", "。200回の平均")

    # 図3：線を越える間隔と並びを変える
    fig, ax = plt.subplots(figsize=(8.6, 3.9)); names = [("random", .06, "0.06秒に1人（最後の人は約300秒後）"), ("random", .12, "0.12秒に1人（主な比べ、約600秒後）"), ("random", .24, "0.24秒に1人（約1,200秒後）"), ("pace_order", .12, "0.12秒に1人・並びが速さの順に近い")]
    for i, (nm, gap, lab) in enumerate(names):
        s = pack(res[nm, gap, "back1000"])["diff_pt"]
        ax.barh(i, s["mean"], .55, color=c.BLUE if i == 1 else (c.ORANGE if i == 3 else c.LIGHT)); whisk(ax, i, s, True); ax.text(s["q90"] + 1, i, f"{R(s['mean'], 2):.2f}ポイント", va="center", fontsize=9)
    ax.set_yticks(range(4)); ax.set_yticklabels([n[2] for n in names], fontsize=9); ax.invert_yaxis(); ax.set_xlim(0, 75)
    ax.set_xlabel("列の後ろ1,000人の、2つの数え方の差（合図から − 線から、ポイント）"); ax.set_title("線を越えるのに時間がかかる置き方ほど、差が大きい")
    save(fig, "a2845_by_gap.png", "。棒は200回の平均、ひげは催しごとの値の10%点〜90%点")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
