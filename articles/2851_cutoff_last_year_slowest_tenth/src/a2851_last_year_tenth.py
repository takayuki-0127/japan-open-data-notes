"""2851 去年の通過の時刻の遅い側1割で各関門の締め時刻を決めると、今年途中で止められる人の割合は1割になるのか、何%になるのか？（関門の時刻）

催しを2つずつ組にし、前を去年・後を今年とする100組。場の種2841、年ごとの振れは [2851, 9]、作り直しだけ 2851×100＋1〜3。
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


SRC = "出典：作成者が置いた架空の場（記事2851、乱数の種 2841）"


def one(kw={}, day=0.0, q=.9, seed=c.FIELD_SEED, pairs=100, only_pass=False, gates=5, up=1.0, n=N):
    """催しを2つずつ組にし、前（去年）の時刻から締め時刻を決め、後（今年）で止められた割合を数える"""
    pos = np.append(c.even_gates(gates), 40.0); fl = c.flat_close(pos)
    g = np.random.default_rng([2851, 9]).standard_normal((pairs, 2))
    a = []
    for i in range(pairs):
        A = c.pass_times(c.draw(2 * i, seed=seed, n=n), pos, pace_mean=7 * np.exp(day * g[i, 0]), **kw)
        B = c.pass_times(c.draw(2 * i + 1, seed=seed, n=n), pos, pace_mean=7 * up * np.exp(day * g[i, 1]), **kw)
        if only_pass:                       # 去年は一定の速さの締めで止めていて、通った人の時刻だけが残る
            s = c.judge(A, fl); cl = [c.q_inv(A[k][s > k], q) for k in range(gates)]
        else:
            cl = [c.q_inv(A[k], q) for k in range(gates)]
        cl = np.array(cl + [10 ** 9]); s = c.judge(B, cl)       # ゴールの制限時間は使わない
        a.append([(s < gates).mean() * 100] + [(s == k).mean() * 100 for k in range(gates)] + [(B[k] > cl[k]).mean() * 100 for k in range(gates)]
                 + list(cl[:gates] / 60) + [(c.judge(A, cl) < gates).mean() * 100])
    a = np.array(a); m = [R(x) for x in a.mean(0)]
    return {"stopped_pct": spread(a[:, 0]), "stopped_by_gate_pct": m[1:1 + gates], "each_gate_alone_pct": m[1 + gates:1 + 2 * gates],
            "close_min": m[1 + 2 * gates:1 + 3 * gates], "last_year_same_close_pct": m[-1]}, a[:, 0]


def main():
    t0 = time.time()
    out = start()
    V = [("main", "去年の全員の時刻（主）", {}), ("only_passers", "去年通った人の時刻だけ", {"only_pass": True}),
         ("gates1", "関門1か所", {"gates": 1}), ("gates3", "関門3か所", {"gates": 3}), ("gates8", "関門8か所", {"gates": 8}),
         ("day3", "年ごとに全員の速さが3%振れる", {"day": .03}), ("up3", "今年だけ全員3%遅い", {"up": 1.03}),
         ("slow0", "遅くなる人なし", {"kw": {"slow_share": 0}}), ("slow40", "遅くなる人4割", {"kw": {"slow_share": .4}}),
         ("walk0_slow0", "上下なし・遅くなる人なし", {"kw": {"slow_share": 0, "walk_sd": 0}}), ("walk2", "1kmごとの上下2%", {"kw": {"walk_sd": .02}}),
         ("q95", "遅い側5%で決める", {"q": .95}), ("n500", "1回500人", {"n": 500})]
    raw = {}; o = {}
    for k, name, kw in V:
        o[k], raw[k] = one(**kw); o[k] = {"name": name, **o[k]}
        print(k, o[k]["stopped_pct"], round(time.time() - t0, 1), flush=True)
    out["settings"] = o
    out["flat_close_min"] = [R(v / 60) for v in c.base_setting()[1][:5]]
    out["pairs_main_over_10pct"] = int((raw["main"] > 10).sum())
    out["remake_50pairs"] = [one(seed=285100 + k, pairs=50)[0]["stopped_pct"]["mean"] for k in (1, 2, 3)]
    dump(2851, out)
    wcsv(RES / "settings.csv", ["setting", "stopped_pct", "se", "q10", "q90", "min", "max"],
         [[k, *[v["stopped_pct"][x] for x in ("mean", "se", "q10", "q90", "min", "max")]] for k, v in o.items()])
    wcsv(DATA / "pairs_stopped.csv", ["pair", "all_times_pct", "only_passers_pct", "year_swing3_pct"], [[i + 1, R(raw["main"][i]), R(raw["only_passers"][i]), R(raw["day3"][i])] for i in range(100)])

    fig, ax = plt.subplots(figsize=(8, 4.4))
    cols = [BLUE, LIGHT, GREEN, GRAY, ORANGE]
    for x, k in enumerate(("main", "only_passers")):
        b = 0
        for g, v in enumerate(o[k]["stopped_by_gate_pct"]):
            ax.bar(x, v, .5, bottom=b, color=cols[g], label=f"関門{g + 1}で止められた" if x == 0 else None); b += v
        ax.text(x, b + .4, f"{R(o[k]['stopped_pct']['mean'], 2):.2f}%", ha="center", fontsize=11)
    ax.axhline(10, color=INK, lw=1, ls="--"); ax.text(1.72, 10.2, "1割", fontsize=9, ha="right")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["去年の全員の時刻で決める", "去年通った人の時刻だけで決める"]); ax.set_xlim(-.5, 1.75); ax.set_ylim(0, 27)
    ax.set_ylabel("今年途中で止められた人の割合（%）"); h, l = ax.get_legend_handles_labels(); ax.legend(h[::-1], l[::-1], frameon=False, fontsize=9, loc="upper left")
    ax.set_title("1割で決めても、途中の5か所を合わせると1割を超える")
    save(fig, "a2851_stopped_by_gate.png", SRC + "。去年と今年の100組の平均", y=-.03)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    bins = np.arange(4, 30.01, .5)
    for k, col, lb, al in (("day3", LIGHT, "年ごとに全員の速さが3%振れる", 1), ("main", BLUE, "去年の全員の時刻（主）", .85), ("only_passers", ORANGE, "去年通った人の時刻だけ", .85)):
        ax.hist(raw[k], bins=bins, color=col, alpha=al, label=lb)
    outside = int(((raw["day3"] < 4) | (raw["day3"] > 30)).sum())
    ax.set_ylim(0, 48); ax.axvline(10, color=INK, lw=1, ls="--"); ax.text(9.8, 44, "1割", ha="right", fontsize=9)
    ax.set_xlabel("今年途中で止められた人の割合（%）"); ax.set_ylabel("組の数（100組のうち）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("組ごとの割合：年ごとの速さが振れると大きく散る")
    save(fig, "a2851_pairs_hist.png", SRC + "。棒の幅は0.5ポイント" + (f"。水色は横軸の外に{outside}組" if outside else ""), y=-.03)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ks = ["walk0_slow0", "gates1", "gates3", "main", "gates8", "slow0", "slow40", "walk2", "up3", "only_passers"]
    v = [o[k]["stopped_pct"]["mean"] for k in ks]
    ax.barh(range(len(ks)), v, color=[BLUE if k == "main" else ORANGE if k == "only_passers" else LIGHT for k in ks], height=.62)
    for i, y in enumerate(v):
        ax.text(y + .2, i, f"{R(y, 2):.2f}%", va="center", fontsize=9)
    ax.axvline(10, color=INK, lw=1, ls="--"); ax.set_yticks(range(len(ks))); ax.set_yticklabels([o[k]["name"] for k in ks], fontsize=9.5); ax.invert_yaxis()
    ax.set_xlim(0, 23); ax.set_xlabel("今年途中で止められた人の割合（100組の平均、%）")
    ax.set_title("去年の遅い側1割で決めたときの、置き方ごとの割合")
    save(fig, "a2851_by_setting.png", SRC + "。点線は1割", y=-.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
