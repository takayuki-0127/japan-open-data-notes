"""3258 隣どうしの差の大きさで「動く機械」か「動かない機械」かを見分けると、20個の記録では何%をまちがえ、100個では何%なのか？（設定の直しすぎ）

共通の場（場の種3249）の、設定を直さないときの品の外れを記録に使う。動かない機械と動く機械（0.2）を10,000本ずつ見分ける。
場面の種は使っていない。
"""
import json
import numpy as np
from common import (make_noise, still, wander, make, mean_band, q_inv, field_check, rounded, round_half_up,
                    FIELD_EXPECTED, RES, DATA, save, plt, BLUE, BROWN, INK)

SRC = "出典：作成者が置いた架空の機械と品（記事3258。乱数の種 3249）"
CUT = 0.8                        # 見分けの値がこれを下回れば「動く機械」と言う
SEEDS = range(324901, 324906)


def band(v, k=1.0):
    """回ごとの値なら平均と幅、3つ組ならそのまま。k を掛けて並びで返す"""
    return [k * x for x in (v if isinstance(v, tuple) else mean_band(v))]


def low_mid_high(v):
    """回ごとの値の10・50・90%点"""
    return [float(q_inv(v, q)) for q in (.1, .5, .9)]


def flat(d):
    """値・幅の下・幅の上の並びを、csv の3列に開く"""
    out = {}
    for k, v in d.items():
        if isinstance(v, list):
            out[k], out[k + "_low"], out[k + "_high"] = v
        else:
            out[k] = v
    return out


def wcsv(path, rows):
    rows = [flat(r) for r in rows]
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}".replace("-", "−")


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def neighbor(x):
    """見分けの値［回］：隣どうしの差の2乗の平均の半分 ÷ 記録全体の散らばりの2乗（個数−1で割る）"""
    d = np.diff(x, axis=0)
    return (d * d).mean(0) / 2 / x.var(0, ddof=1)


def wrong(s, v, cut=CUT):
    """s：動かない機械、v：動く機械の見分けの値。まちがいの割合（%）"""
    a, b = s < cut, v >= cut
    return {"wrong_pct": band((a * 1.0 + b) / 2, 100), "still_called_moving_pct": band(a, 100), "moving_called_still_pct": band(b, 100)}


def best_cut(s, v):
    """0.3〜1.3 を0.01刻みで試して、まちがいがいちばん少ない線"""
    c = np.arange(30, 131) / 100; e = [((s < x).mean() + (v >= x).mean()) / 2 for x in c]; i = int(np.argmin(e))
    return {"cut": float(c[i]), "wrong_pct": float(100 * e[i])}


def main():
    out = {"field_check": checked()}
    z, w = make_noise(), wander(); y = z + w
    value = {n: (neighbor(z[:n]), neighbor(y[:n])) for n in (10, 20, 30, 50, 100, 200, 500)}
    out["by_count"] = [{"items": n, **wrong(*value[n])} for n in value]; wcsv(RES / "by_count.csv", out["by_count"])
    out["main"] = {str(n): {**wrong(*value[n]), "best_cut": best_cut(*value[n]), "still_value_q10_q50_q90": low_mid_high(value[n][0]),
                            "moving_value_q10_q50_q90": low_mid_high(value[n][1])} for n in (20, 100)}
    out["by_cut"] = [{"cut": c, "items": n, **wrong(*value[n], c)} for c in (.6, .7, .8, .9, 1.0) for n in (20, 100)]
    wcsv(RES / "by_cut.csv", out["by_cut"])
    # ---- 差だけで分ける ----
    d, e = np.diff(z, axis=0), np.diff(y, axis=0)
    out["difference_only"] = {"sd_still": float(d.std()), "sd_moving": float(e.std()), "sd_still_rule": 2 ** .5, "sd_moving_rule": 2.04 ** .5}
    for n in (20, 100):
        s, v = (d[:n - 1] ** 2).mean(0), (e[:n - 1] ** 2).mean(0); cuts = np.quantile(s, np.arange(1, 50) / 50)
        out["difference_only"][f"best_wrong_pct_{n}"] = float(100 * min(((s > c).mean() + (v <= c).mean()) / 2 for c in cuts))
    del d, e
    # ---- 置き方を変える ----
    cases = []
    def add(name, a, b):
        cases.extend({"case": name, "items": n, **wrong(neighbor(a[:n]), neighbor(b[:n]))} for n in (20, 100))
    add("動き0.05", z, z + wander(.05)); add("動き0.1", z, z + wander(.1)); add("動き0.2（主な場）", z, y); add("動き0.5", z, z + wander(.5))
    add("2割直している最中", make(z, still())["out"], make(z, w)["out"])
    for nm, sh in (("均しいばらつき", "flat"), ("時々大きいばらつき", "tails"), ("隣どうしが似る", "alike")):
        q = make_noise(shape=sh); add(nm, q, q + w)
    out["cases"] = cases; wcsv(RES / "cases.csv", cases)
    out["remake"] = []
    for s in SEEDS:
        a = make_noise(s); b = a + wander(seed=s)
        out["remake"].append({"seed": s, **{f"wrong{n}": wrong(neighbor(a[:n]), neighbor(b[:n]))["wrong_pct"] for n in (20, 100)}})
    ed = np.arange(0, 61) / 20 * .7
    wcsv(DATA / "value_counts.csv", [{"from": float(ed[i]), "to": float(ed[i + 1]), **{f"{k}_{n}": int(c) for n in (20, 100) for k, c in
         zip(("still", "moving"), (np.histogram(value[n][j], ed)[0][i] for j in (0, 1)))}} for i in range(60)])
    dump("a3258_main.json", out)

    # ---- 図1 ----
    r = out["by_count"]; x = np.arange(len(r)); fig, ax = plt.subplots(figsize=(8.8, 4.5))
    ax.axhline(50, color=INK, ls=":", lw=1); ax.text(6.35, 51.5, "半分ずつの当て推量 50%", ha="right", fontsize=9.5)
    for k, ls, mk, fc, lb in (("moving_called_still_pct", "-", "o", BROWN, "動く機械を「動かない」と言う"),
                              ("still_called_moving_pct", "--", "o", "white", "動かない機械を「動く」と言う")):
        ax.plot(x, [q[k][0] for q in r], color=BROWN, ls=ls, marker=mk, mfc=fc, ms=8, label=lb)
    ax.plot(x, [q["wrong_pct"][0] for q in r], color=INK, lw=2.2, marker="D", ms=6, label="2つの平均（まちがい）")
    for i, q in enumerate(r):
        if q["items"] in (20, 100):
            ax.annotate(lab(q["wrong_pct"][0]) + "%", (i, q["wrong_pct"][0]), xytext=(6, 7) if q["items"] == 20 else (-8, -17), textcoords="offset points", ha="left" if q["items"] == 20 else "right", fontsize=10.5)
    ax.set_xticks(x); ax.set_xticklabels([f"{q['items']}個" for q in r]); ax.set_ylim(0, 100); ax.set_xlim(-.4, 6.4)
    ax.set_xlabel("見分けに使う記録の長さ"); ax.set_ylabel("まちがえた割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title("20個ではまちがいが当て推量に近く、動く機械の見落としに片寄る（動き0.2・線0.8）", fontsize=12)
    save(fig, "a3258_wrong_by_count.png", SRC + "。直さない記録")
    # ---- 図2 ----
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.2), sharey=True)
    for a, n in zip(ax, (20, 100)):
        s, v = value[n]; b = np.arange(0, 41) / 20
        a.hist(v, b, color=BROWN, alpha=.55, label="動く機械（0.2）"); a.hist(s, b, histtype="step", color=BROWN, lw=2, label="動かない機械")
        a.axvline(CUT, color=INK, ls=":", lw=1.3); a.set_title(f"{n}個の記録", fontsize=12); a.set_xlabel("見分けの値"); a.set_xlim(0, 2)
        a.set_ylim(0, 3000)
        a.text(CUT - .04, 2870, "「動く」と言う", ha="right", fontsize=9.5); a.text(CUT + .04, 2870, "「動かない」と言う", fontsize=9.5)
    ax[0].set_ylabel("記録の本数（10,000本ずつ）"); ax[0].legend(frameon=False, fontsize=9.5, loc="upper right", bbox_to_anchor=(1.03, .93))
    fig.suptitle("20個では2つの山が重なり、100個でも重なりが残る", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3258_two_hills.png", SRC + "。点線は見分けの線0.8")
    # ---- 図3 ----
    pick = ["動き0.05", "動き0.1", "動き0.2（主な場）", "動き0.5", "隣どうしが似る", "2割直している最中"]
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.3), sharey=True)
    for a, n in zip(ax, (20, 100)):
        for j, p in enumerate(pick):
            q = next(c for c in cases if c["case"] == p and c["items"] == n)["wrong_pct"]; yy = len(pick) - 1 - j
            a.barh(yy, q[0], .58, color=BLUE if "直している" in p else BROWN)
            a.errorbar(q[0], yy, xerr=[[q[0] - q[1]], [q[2] - q[0]]], color=INK, lw=1, capsize=3); a.text(q[2] + 1, yy, lab(q[0], 1) + "%", va="center", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=.8), zorder=6)
        a.axvline(50, color=INK, ls=":", lw=1, zorder=1); a.set_xlim(0, 64); a.set_title(f"{n}個の記録", fontsize=12); a.set_xlabel("まちがえた割合（%）")
    ax[0].set_yticks(range(len(pick))); ax[0].set_yticklabels(pick[::-1])
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=BROWN, label="直さない記録"), Patch(color=BLUE, label="毎回2割直している記録")], frameon=False, fontsize=9.5, ncol=2, loc="lower center", bbox_to_anchor=(.55, -.06))
    fig.suptitle("記録を長くしても、見分けられない置き方がある", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3258_when_it_fails.png", SRC + "。点線は当て推量の50%", y=-.07)


if __name__ == "__main__":
    main()
