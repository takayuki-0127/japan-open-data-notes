"""2850 速さのばらつきを同じ平均のまま2割広げると、ゴールまで行ける人の割合は何ポイント下がるのか？（関門の時刻）

1kmの時間の山の幅を0.18から0.216にし、平均7.0分はそのまま。場の種2841、作り直しだけ 2850×100＋1〜3。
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


SRC = "出典：作成者が置いた架空の場（記事2850、乱数の種 2841）"
POS, CLOSE = c.base_setting()
SIGS = (.144, .18, .198, .216, .27)


def main():
    from math import erf, sqrt, log
    t0 = time.time()
    out = start()
    sets = {f"sig{s}": (POS, CLOSE, {"pace_sig": s}) for s in SIGS}
    for l in (330, 390):
        for s in (.18, .216):
            sets[f"limit{l}_sig{s}"] = (POS, c.flat_close(POS, limit_min=l), {"pace_sig": s})
    for s in (.18, .216):
        sets[f"slow0_sig{s}"] = (POS, CLOSE, {"slow_share": 0, "pace_sig": s})
    sets["sig0.216_median_fixed"] = (POS, CLOSE, {"pace_sig": .216, "pace_mean": 7 * np.exp((.216 ** 2 - .18 ** 2) / 2)})
    q = run(sets)
    out["settings"] = {k: summ(v) for k, v in q.items()}
    fin = lambda k: q[k][:, -1] / N * 100
    d = lambda a, b: spread(fin(a) - fin(b))
    out["drop_points"] = {"main": d("sig0.18", "sig0.216"), "wider_10pct": d("sig0.18", "sig0.198"), "wider_50pct": d("sig0.18", "sig0.27"),
                          "narrower_20pct": d("sig0.18", "sig0.144"), "median_fixed": d("sig0.18", "sig0.216_median_fixed"),
                          "limit330": d("limit330_sig0.18", "limit330_sig0.216"), "limit390": d("limit390_sig0.18", "limit390_sig0.216"),
                          "slow0": d("slow0_sig0.18", "slow0_sig0.216")}
    F = lambda s: .5 * (1 - erf((log(9 / 7) + s * s / 2) / s / sqrt(2))) * 100
    out["formula_over9_pct"] = {str(s): R(F(s)) for s in SIGS}
    out["formula_drop_points"] = R(F(.216) - F(.18))
    out["formula_median_min"] = {str(s): R(7 * np.exp(-s * s / 2)) for s in (.18, .216)}
    x = q["sig0.216"].mean(0) - q["sig0.18"].mean(0)
    out["change_people"] = {"by_gate": [R(v) for v in x[:5]], "stopped_mid": R(x[:5].sum()), "late_goal": R(x[5]), "finish": R(x[6])}
    out["events_drop_positive"] = int((fin("sig0.18") > fin("sig0.216")).sum())
    # 実際に引いた1kmの時間の平均とばらつき（標準偏差）
    a = []
    for r in range(c.N_EVENT):
        z = c.draw(r, km=1)["z"]
        a.append([f(7 * np.exp(s * z - s * s / 2)) for s in (.18, .216) for f in (np.mean, np.std)])
    out["drawn_pace_min"] = dict(zip(("mean_0.18", "sd_0.18", "mean_0.216", "sd_0.216"), [R(v) for v in np.mean(a, 0)]))
    out["remake_100events"] = []
    for k in (1, 2, 3):
        g = run({s: sets[s] for s in ("sig0.18", "sig0.216")}, seed=285000 + k, ev=100)
        out["remake_100events"].append(R((g["sig0.18"][:, -1] - g["sig0.216"][:, -1]).mean() / N * 100))
    dump(2850, out)
    S = out["settings"]
    wcsv(RES / "settings.csv", ["setting", "stopped_g1", "stopped_g2", "stopped_g3", "stopped_g4", "stopped_g5", "stopped_mid", "late_goal", "finish_pct"],
         [[k, *v["by_gate"], v["stopped_mid"]["mean"], v["late_goal"]["mean"], v["finish_pct"]["mean"]] for k, v in S.items()])
    wcsv(DATA / "events_finish.csv", ["event", "finish_sig0.18", "finish_sig0.216"], [[r + 1, q["sig0.18"][r, -1], q["sig0.216"][r, -1]] for r in range(c.N_EVENT)])

    fig, ax = plt.subplots(figsize=(8, 4.4))
    g = np.arange(70, 261) * .05
    dens = lambda s: np.exp(-(np.log(g / 7) + s * s / 2) ** 2 / (2 * s * s)) / (g * s * np.sqrt(2 * np.pi)) * N * .5
    for s, col, lb in ((.18, GRAY, "もとの幅 0.18"), (.216, ORANGE, "2割広げた幅 0.216")):
        ax.plot(g, dens(s), color=col, lw=2, label=f"{lb}（9.0分より長い人 {R(F(s), 2):.2f}%）")
        ax.fill_between(g, 0, dens(s), where=g >= 9 - 1e-9, color=col, alpha=.3, lw=0)
    wcsv(DATA / "pace_shape.csv", ["pace_min", "people_per_0.5min_sig0.18", "people_per_0.5min_sig0.216"], [[R(u, 2), R(v), R(w)] for u, v, w in zip(g, dens(.18), dens(.216))])
    ax.vlines(9, 0, 520, color=INK, lw=1, ls="--"); ax.text(9.1, 450, "締めの速さ\n1km 9.0分", fontsize=9)
    ax.set_ylim(0, 950); ax.set_xlim(3.5, 13); ax.set_xlabel("1kmあたりの時間（分）"); ax.set_ylabel("人数（0.5分の幅あたり、人）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("平均7.0分のまま広げると、9.0分より長い側が増える（式）")
    save(fig, "a2850_pace_shape.png", SRC + "。曲線は置いた山の形の式", y=-.03)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    lab = [f"関門{k}" for k in range(1, 6)] + ["ゴールに\n遅れた"]; xx = np.arange(6)
    for i, (k, col, lb) in enumerate((("sig0.18", GRAY, "もとの幅 0.18"), ("sig0.216", ORANGE, "2割広げた幅 0.216"))):
        y = S[k]["by_gate"] + [S[k]["late_goal"]["mean"]]; ax.bar(xx + (i - .5) * .38, y, .36, color=col, label=lb)
        for a_, b_ in zip(xx, y):
            ax.text(a_ + (i - .5) * .38, b_ + 6, f"{R(b_, 1):.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(xx); ax.set_xticklabels(lab); ax.set_ylabel("人数（1回の平均、人）"); ax.set_ylim(0, 580); ax.legend(frameon=False, fontsize=9)
    ax.set_title("増えた分のほとんどは関門1で止められる")
    save(fig, "a2850_by_gate.png", SRC + "。5,000人のうちの人数、200回の平均", y=-.03)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    y = [S[f"sig{s}"]["finish_pct"]["mean"] for s in SIGS]
    ax.plot(SIGS, y, "o-", color=ORANGE, lw=2, label="数えた値：ゴールまで行けた割合")
    ax.plot(SIGS, [100 - F(s) for s in SIGS], "s--", color=GRAY, lw=1.5, label="式：1km 9.0分以内の人の割合")
    for s, v in zip(SIGS, y):
        ax.text(s, v - .75, f"{R(v, 2):.2f}%", ha="center", va="top", fontsize=9)
    ax.set_xticks(SIGS); ax.set_xticklabels(["0.144\n（2割狭い）", "0.18\n（もと）", "0.198\n（1割）", "0.216\n（2割）", "0.27\n（5割）"], fontsize=8.5)
    ax.set_ylim(78, 100); ax.set_xlim(.135, .28); ax.set_xlabel("1kmの時間の山の幅（かっこ内は広げ方）"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9)
    ax.set_title("山の幅を広げるほど、ゴールまで行ける人は減る")
    save(fig, "a2850_finish_by_spread.png", SRC + "。縦軸は78%から", y=-.03)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
