"""2852 関門の間の距離を等しく置くのと後半に詰めて置くのとで、止められる人がいちばん多い関門の人数は何人違うのか？（関門の時刻）

締め時刻は一定の速さの時刻にどの関門も同じ余裕（主は30分）を足す。場の種2841、作り直しだけ 2852×100＋1〜3。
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


SRC = "出典：作成者が置いた架空の場（記事2852、乱数の種 2841）"
EVEN, BACK, STRONG = tuple(c.even_gates(5)), (10, 18, 25, 31, 36), (20, 25, 30, 34, 37)
SLACK = (0, 10, 15, 20, 25, 30)


def place(p, slack, **kw):
    """関門の位置 p（km）に、一定の速さの締め時刻＋slack 分を置く（ゴールは360分のまま）"""
    p = np.append(np.asarray(p, float), 40.0); cl = c.flat_close(p); cl[:-1] += int(slack * 60)
    return p, cl, kw


mx = lambda C: C[:, :-2].max(1)                 # 催しごとの、いちばん多い関門の人数
mm = lambda C: C[:, :-2].mean(0).max()          # 関門ごとに平均してからの最大


def cmp_(a, b):
    """詰めた方−等しい方（同じ催し・同じ人どうし）"""
    d = mx(a) - mx(b)
    return {**spread(d), "sd": R(d.std(ddof=1)), "back_fewer": int((d < 0).sum()), "same": int((d == 0).sum()), "back_more": int((d > 0).sum()),
            "max_of_mean_diff": R(mm(a) - mm(b))}


def main():
    t0 = time.time()
    out = start()
    sets = {f"{k}+{s}": place(p, s) for s in SLACK for k, p in (("even", EVEN), ("back", BACK), ("strong", STRONG))}
    extra = {"slow0": {"slow_share": 0}, "slow40": {"slow_share": .4}, "walk2": {"walk_sd": .02}}
    for x, kw in extra.items():
        for k, p in (("even", EVEN), ("back", BACK)):
            sets[f"{k}+20_{x}"] = place(p, 20, **kw)
    q = run(sets)
    print("runs", round(time.time() - t0, 1), flush=True)
    ties = lambda C: int(((C[:, :-2] == C[:, :-2].max(1, keepdims=True)).sum(1) > 1).sum())
    out["settings"] = {k: {**summ(v), "max_gate": ms(mx(v)), "max_of_mean": R(mm(v)), "which_gate": [int(x) for x in np.bincount(v[:, :-2].argmax(1), minlength=5)],
                           "tied_events": ties(v)} for k, v in q.items()}
    out["close_min"] = {k: [R(v / 60) for v in sets[k][1]] for k in ("even+30", "back+30", "strong+30")}
    out["diff_back_minus_even"] = {str(s): cmp_(q[f"back+{s}"], q[f"even+{s}"]) for s in SLACK}
    out["diff_strong_minus_even"] = {str(s): cmp_(q[f"strong+{s}"], q[f"even+{s}"]) for s in SLACK}
    out["diff_back_minus_even_slack20"] = {x: cmp_(q[f"back+20_{x}"], q[f"even+20_{x}"]) for x in extra}
    out["remake_100events"] = []
    for k in (1, 2, 3):
        g = run({s: sets[s] for s in ("even+20", "back+20", "even+30", "back+30")}, seed=285200 + k, ev=100)
        out["remake_100events"].append({"20": R((mx(g["back+20"]) - mx(g["even+20"])).mean()), "30": R((mx(g["back+30"]) - mx(g["even+30"])).mean())})
    dump(2852, out)
    S, D = out["settings"], out["diff_back_minus_even"]
    cols = ("mean", "se", "q10", "q90", "min", "max", "back_fewer", "same", "back_more")
    wcsv(RES / "by_slack.csv", ["slack_min", "even_max", "back_max", "diff", *cols[1:]],
         [[s, S[f"even+{s}"]["max_gate"]["mean"], S[f"back+{s}"]["max_gate"]["mean"], *[D[str(s)][k] for k in cols]] for s in SLACK])
    wcsv(DATA / "events_max_gate.csv", ["event"] + [f"{k}_slack{s}" for s in SLACK for k in ("even", "back")],
         [[r + 1] + [int(mx(q[f"{k}+{s}"])[r]) for s in SLACK for k in ("even", "back")] for r in range(c.N_EVENT)])
    sg = lambda v: f"{R(v, 1):+.1f}".replace("-", "−")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    m, lo, hi = (np.array([D[str(s)][k] for s in SLACK]) for k in ("mean", "q10", "q90"))
    ax.vlines(SLACK, lo, hi, color=LIGHT, lw=9, label="200回の真ん中の8割（10%点〜90%点）")
    ax.plot(SLACK, m, "o", color=INK, ms=6, label="200回の平均")
    for s, v in zip(SLACK, m):
        ax.text(s + .7, v, sg(v), va="center", fontsize=9.5)
    ax.axhline(0, color=INK, lw=1, ls="--")
    ax.set_xlim(-2, 34); ax.set_ylim(min(lo) - 4, max(hi) + 11); ax.set_xticks(SLACK); ax.set_xlabel("どの関門にも足した余裕（分）"); ax.set_ylabel("詰めた方−等しい方（人）")
    ax.legend(frameon=False, fontsize=9, loc="upper right"); ax.set_title("いちばん多い関門の人数の差は、余裕で向きが入れかわる")
    save(fig, "a2852_diff_by_slack.png", SRC + "。0より下は、詰めた方が少ない。同じ催しの同じ人どうしの差", y=-.03)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    d = mx(q["back+30"]) - mx(q["even+30"])
    ax.hist(d, bins=np.arange(np.floor(d.min() / 2) * 2 - 1, d.max() + 3, 2), color=BLUE, edgecolor="white", lw=.5)
    ax.axvline(0, color=INK, lw=1, ls="--"); ax.axvline(d.mean(), color=ORANGE, lw=2)
    yl = ax.get_ylim()[1] * 1.22; ax.set_ylim(0, yl)
    ax.text(d.mean() - .4, yl * .93, f"平均 {sg(d.mean())}人", color=ORANGE, ha="right", fontsize=10); ax.text(.4, yl * .93, "差なし", fontsize=9)
    ax.set_xlabel("いちばん多い関門の人数の差（詰めた方−等しい方、人）"); ax.set_ylabel("催しの数（200回のうち）")
    ax.set_title("余裕30分でも、詰めた方が多くなる回がある")
    save(fig, "a2852_diff_hist.png", SRC + "。棒の幅は2人", y=-.03)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    for ax, s in zip(axes, (0, 30)):
        for k, p, col, lb in (("even", EVEN, GRAY, "等しく置く"), ("back", BACK, BLUE, "後半に詰める")):
            ax.plot(p, S[f"{k}+{s}"]["by_gate"], "o-", color=col, lw=1.8, label=lb)
        ax.set_xlim(0, 40); ax.set_xlabel("関門の位置（km）"); ax.set_title(f"余裕{s}分", fontsize=12); ax.set_ylim(0, 380 if s == 0 else 70)
        ax.legend(frameon=False, fontsize=9, loc="upper right" if s == 0 else "upper left")
    axes[0].set_ylabel("止められた人（1回の平均、人）")
    fig.suptitle("余裕0分では関門1に集まり、30分では後ろの関門が多い", y=1.02)
    save(fig, "a2852_by_position.png", SRC + "。左右で縦軸の目盛りが違う", y=-.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
