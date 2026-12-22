"""2849 40kmの催しと100kmの歩く催しで同じ「一定の速さ」の締め時刻にすると、途中で止められる人の割合は何倍違うのか？（関門の時刻）

締めの1kmの時間を、どちらの催しも平均の9÷7倍にそろえる。場の種2841、作り直しだけ 2849×100＋1〜3。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT

N = c.N_ENTRY
R = lambda x, n=4: c.round_half_up(x, n)


def ms(x):
    """催しごとの値の平均と、その平均の標準誤差"""
    x = np.asarray(x, dtype=float)
    return {"mean": R(x.mean()), "se": R(x.std(ddof=1) / np.sqrt(len(x)))}


def spread(x):
    """催しごとの値の幅"""
    x = np.asarray(x, dtype=float)
    return {**ms(x), "min": R(x.min()), "q10": R(c.q_inv(x, .1)), "q50": R(c.q_inv(x, .5)), "q90": R(c.q_inv(x, .9)), "max": R(x.max())}


def run(sets, seed=c.FIELD_SEED, ev=c.N_EVENT, km=40):
    """sets：名前→(位置, 締め時刻, pass_times の引数)。同じ乱数で全部の置き方を流し、人数（催し×番号）を返す。
    位置と引数が同じ置き方は、通る時刻を1回だけ作って使い回す"""
    out = {k: [] for k in sets}
    for r in range(ev):
        d = c.draw(r, seed=seed, km=km)
        memo = {}
        for k, (pos, close, kw) in sets.items():
            key = (tuple(pos), tuple(sorted(kw.items())))
            if key not in memo:
                memo[key] = c.pass_times(d, pos, **kw)
            out[k].append(np.bincount(c.judge(memo[key], close), minlength=len(pos) + 1))
    return {k: np.array(v) for k, v in out.items()}


def summ(C):
    """人数の表（催し×番号。最後の2列はゴールに遅れた・間に合った）の要約"""
    mid = C[:, :-2].sum(1); n = C[0].sum()
    return {"by_gate": [R(x) for x in C[:, :-2].mean(0)], "stopped_mid": ms(mid), "stopped_mid_pct": R(mid.mean() / n * 100),
            "late_goal": ms(C[:, -2]), "finish_pct": ms(C[:, -1] / n * 100)}


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for x in rows:
            f.write(",".join(str(v) for v in x) + "\n")


def start():
    got = c.field_check()
    ok = got == c.FIELD_EXPECTED
    print("field_check", ok)
    return {"field_check": {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": ok}}


def dump(no, out):
    with open(RES / f"a{no}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


SRC = "出典：作成者が置いた架空の場（記事2849、乱数の種 2841）"
POS, CLOSE = c.base_setting()
P100 = np.append(c.even_gates(5, 100.0), 100.0)
C100 = c.flat_close(P100, 100.0, 100 * 13.5)
P14 = np.append(np.arange(1, 15) * 20 / 3, 100.0)
W = {"pace_mean": 10.5}


def main():
    t0 = time.time()
    out = start()
    s40 = {"km40": (POS, CLOSE, {}), "km40_slow0": (POS, CLOSE, {"slow_share": 0}), "km40_walk0": (POS, CLOSE, {"walk_sd": 0})}
    s100 = {"km100": (P100, C100, W),
            "km100_half20": (P100, C100, {**W, "slow_from": 50, "slow_span": 50}),
            "km100_slow0": (P100, C100, {**W, "slow_share": 0}),
            "km100_from50": (P100, C100, {**W, "slow_from": 50}),
            "km100_walk0": (P100, C100, {**W, "walk_sd": 0}),
            "km100_14gates": (P14, c.flat_close(P14, 100.0, 100 * 13.5), W),
            "km100_literal9min": (P100, c.flat_close(P100, 100.0, 900), W)}
    q0 = run(s40); q = run(s100, km=100)
    print("runs", round(time.time() - t0, 1), flush=True)
    out["settings"] = {k: summ(v) for k, v in {**q0, **q}.items()}
    pair = {"km100_slow0": "km40_slow0", "km100_walk0": "km40_walk0"}
    mid = lambda C: C[:, :-2].sum(1)
    out["ratio"] = {k: {"base": pair.get(k, "km40"), "times": R(mid(q[k]).sum() / mid(q0[pair.get(k, "km40")]).sum()),
                        "per_event": spread(mid(q[k]) / mid(q0[pair.get(k, "km40")]))} for k in q}
    out["not_finish_ratio"] = R((N - q["km100"][:, -1]).sum() / (N - q0["km40"][:, -1]).sum())
    # 式どおりの値：遅くなり始める人の割合、締めの速さより遅い人の数、締め時刻
    from math import erf, sqrt, log
    x = (log(9 / 7) + .18 ** 2 / 2) / .18
    out["formula"] = {"slow_pct_40km": 20.0, "slow_pct_100km": R((1 - .8 ** 4) * 100), "slow_pct_100km_from50": R((1 - .8 ** 2.5) * 100),
                      "slow_pct_100km_half20": 20.0, "people_slower_than_close_pace": R(N * .5 * (1 - erf(x / sqrt(2)))),
                      "close_min_40km": [R(v / 60) for v in CLOSE], "close_min_100km": [R(v / 60) for v in C100], "gate_km_100km": [R(v) for v in P100]}
    # 途中で止められた人のうち、その関門までに遅くなり始めていた人の数
    names = ("slowed_pct", "stopped_after_slowing", "stopped_without_slowing")
    a = []
    for r in range(c.N_EVENT):
        d = c.draw(r, km=100)
        for pos, cl, kw, dist in ((POS, CLOSE, {}, 40), (P100, C100, W, 100)):
            T, D, m, p = c.pass_times({**d, "w": d["w"][:dist]}, pos, detail=True, **kw); s = c.judge(T, cl); st = s < 5
            before = D < pos[s.clip(max=5)]
            a.append([(D < dist).mean() * 100, (st & before).sum(), (st & ~before).sum()])
    a = np.array(a, dtype=float)
    out["slowed_before_stop"] = {"km40": dict(zip(names, [R(v) for v in a[0::2].mean(0)])), "km100": dict(zip(names, [R(v) for v in a[1::2].mean(0)]))}
    out["remake_60events"] = []
    for k in (1, 2, 3):
        sd = 284900 + k
        A = run({"a": (P100, C100, W)}, seed=sd, ev=60, km=100)["a"]; B = run({"b": (POS, CLOSE, {})}, seed=sd, ev=60)["b"]
        out["remake_60events"].append(R(mid(A).sum() / mid(B).sum()))
    dump(2849, out)
    S = out["settings"]; Q = out["ratio"]
    wcsv(RES / "settings.csv", ["setting", "stopped_mid", "stopped_mid_pct", "late_goal", "ratio_to_40km"],
         [[k, v["stopped_mid"]["mean"], v["stopped_mid_pct"], v["late_goal"]["mean"], Q[k]["times"] if k in Q else ""] for k, v in S.items()])
    wcsv(DATA / "events_stopped.csv", ["event", "stopped_40km", "stopped_100km", "stopped_100km_half20"],
         [[r + 1, mid(q0["km40"])[r], mid(q["km100"])[r], mid(q["km100_half20"])[r]] for r in range(c.N_EVENT)])

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ks = ["km40", "km100", "km100_half20"]; v = [S[k]["stopped_mid_pct"] for k in ks]
    ax.bar(range(3), v, color=[GRAY, ORANGE, BLUE], width=.55)
    for i, k in enumerate(ks):
        ax.text(i, v[i] + .4, f"{R(v[i], 2):.2f}%" + (f"（{R(Q[k]['times'], 2):.2f}倍）" if i else ""), ha="center", va="bottom", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels(["40km\n遅くなり始める人 20%", "100km\n同じ進み具合で 59.04% に増える", "100km\n後半で 20% にそろえる"], fontsize=9.5)
    ax.set_ylabel("途中で止められた人の割合（%）"); ax.set_ylim(0, 23)
    ax.set_title("差のほとんどは、遅くなり始める人が増える置き方の分")
    save(fig, "a2849_stopped_pct.png", SRC + "。締めの1kmの時間は、どれも平均の9÷7倍。200回の平均", y=-.04)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(5); w = .27
    for i, (k, col, lb) in enumerate((("km40", GRAY, "40km"), ("km100", ORANGE, "100km（59.04% に増える）"), ("km100_half20", BLUE, "100km（後半で 20% にそろえる）"))):
        y = S[k]["by_gate"]; ax.bar(x + (i - 1) * w, y, w * .94, color=col, label=lb)
        for a_, b_ in zip(x, y):
            ax.text(a_ + (i - 1) * w, b_ + 5, f"{R(b_, 0):.0f}", ha="center", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels([f"関門{k + 1}\n{POS[k]:.1f}km／{P100[k]:.1f}km" for k in range(5)], fontsize=9)
    ax.set_ylabel("止められた人（1回の平均、人）"); ax.set_ylim(0, 420); ax.legend(frameon=False, fontsize=9)
    ax.set_title("関門1はほぼ同じで、違いは関門2から先に出る")
    save(fig, "a2849_by_gate.png", SRC + "。5,000人のうちの人数。位置は 40km／100km の順", y=-.04)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ks = [("km100_half20", "後半（50km から先）で 20%"), ("km100_slow0", "遅くなる人なし（40km も同じ）"), ("km100_from50", "50km から先で同じ進み具合"),
          ("km100", "20km から先で同じ進み具合（主）"), ("km100_walk0", "1kmごとの上下なし（40km も同じ）"), ("km100_14gates", "関門14か所（6.667km ごと）")]
    v = [Q[k]["times"] for k, _ in ks]
    ax.barh(range(len(ks)), v, color=[BLUE if k == "km100_half20" else ORANGE if k == "km100" else LIGHT for k, _ in ks], height=.6)
    for i, y in enumerate(v):
        ax.text(y + .03, i, f"{R(y, 2):.2f}倍", va="center", fontsize=9.5)
    ax.axvline(1, color=INK, lw=1, ls="--"); ax.set_yticks(range(len(ks))); ax.set_yticklabels([b for _, b in ks], fontsize=9.5); ax.invert_yaxis()
    ax.set_xlim(0, 2.8); ax.set_xlabel("途中で止められた人の割合の比（100km÷40km、倍）")
    ax.set_title("何倍になるかは、遅くなり方の置き方で動く")
    save(fig, "a2849_ratio_by_setting.png", SRC + "。点線は1倍（差なし）", y=-.04)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
