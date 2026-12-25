import json
import common
from common import *

ART = 3659
SRC = "出典：作成者が置いた架空のデータ（記事3659。乱数の種 3657）"
REMAKE = [365701, 365702, 365703, 365704, 365705]
PLACES = {"先読みなし": dict(w=dict(ahead=0.0)), "気づくまで0.3秒": dict(w=dict(notice=0.3)), "広がり方の平均1.2秒": dict(s=dict(mean=1.2)),
          "止まるときの間1.0m": dict(w=dict(stand=1.0)), "ゆるめる0.5秒": dict(w=dict(down=0.5)), "速める0.8秒": dict(w=dict(up=0.8)),
          "毎秒0.2mより遅いと止まる": dict(w=dict(stop_speed=0.2)), "広がり方の人ごとの差なし": dict(s=dict(sd=0.0)),
          "刻み0.05秒": dict(dt=0.05), "刻み0.025秒": dict(dt=0.025)}


class Case:
    """場1つ分。place は、決まりを1つだけ変えた置き方の名前"""
    def __init__(self, seed=FIELD_SEED, place=None, **more):
        p = PLACES.get(place, {}); common.DT = p.get("dt", 0.1)          # 刻みを変えるときは、共通の場の刻みを置きかえる
        self.z, self.u, self.sec, self.y = draw_field(seed)
        self.sk, self.wk = p.get("s", {}), {**p.get("w", {}), **more}

    def walk(self, lim, go, **k):
        return walk(lim, spreads(self.y, lim.shape[1] + 1, **self.sk), go, **{**self.wk, **k})

    def usual(self, lead=LEAD):
        """ふだんの長さ（式）"""
        return usual_length(lead=lead, stand=self.wk.get("stand", STAND_GAP), spread=self.sk.get("mean", SPREAD))


def last(w):
    """いちばん後ろの人の止まる秒"""
    return w["stopped"][:, -1]


def field_result():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def span(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    return {k: [min(r[k][0] for r in rows), max(r[k][0] for r in rows)] for k in rows[0]}


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in r) + "\n")


def write_json(out):
    with open(RES / f"a{ART}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def show(ax, x, band, color, **kw):
    """値の点と幅の線"""
    b = np.array(band); ax.errorbar(x, b[:, 0], yerr=[b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]], color=color, ecolor=INK, elinewidth=1, capsize=3, **kw)


def bars(ax, x, band, width, **kw):
    b = np.array(band); ax.bar(x, b[:, 0], width, yerr=[b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]], error_kw=dict(ecolor=INK, elinewidth=1, capsize=3), **kw)


def tag(ax, x, y, v, nd=1, unit="", **kw):
    ax.text(x, y, f"{round_half_up(v, nd):.{nd}f}{unit}", ha="center", va="bottom", fontsize=9.5, **kw)


LEAD_HERE, LOW_HERE = 1.2, .9                  # この場面の先頭の速さと、上限のいちばん低い値（毎秒m）
SDS, HALF = (.05, .1, .15), 15                 # 上限の人ごとのばらつき（毎秒m）と、歩く分


def scene(c, more=None):
    """止まりながら歩く15分の、終わりの長さと倍率"""
    go = lead_plan(c.u, c.sec)[:int(steps_of(HALF * 60))]; E = {}
    for sd in SDS:
        w = c.walk(limits(c.z, sd=sd, low=LOW_HERE), go, lead=LEAD_HERE); E[sd] = w["length"][-1]
        if more is not None: more[sd] = w["length"]
    return {**{f"end_{sd}": mean_band(E[sd]) for sd in SDS}, **{f"ratio_{sd}": ratio_band(E[sd], E[.05]) for sd in SDS[1:]}}


def formula(c, sd):
    """止まらない列の長さの式：ふだんの長さ＋（先頭の速さ−いちばん低い上限）×秒。列ごと"""
    return c.usual(LEAD_HERE) + np.maximum(LEAD_HERE - limits(c.z, sd=sd, low=LOW_HERE).min(1), 0) * HALF * 60


def main():
    c = Case(); L = {}; out = {"field_check": field_result(), "main": scene(c, L)}; go = lead_plan(c.u, c.sec)[:9000]
    out["usual"] = c.usual(LEAD_HERE); out["lead_stop_sec_mean"] = float((~go).sum(0).mean() * DT)
    keep = {sd: c.walk(limits(c.z, sd=sd, low=LOW_HERE), no_stop(HALF), lead=LEAD_HERE)["length"][-1] for sd in SDS}
    f = {sd: formula(c, sd) for sd in SDS}
    out["no_stop"] = {**{f"end_{sd}": mean_band(keep[sd]) for sd in SDS}, **{f"ratio_{sd}": ratio_band(keep[sd], keep[.05]) for sd in SDS[1:]},
                      **{f"formula_{sd}": float(f[sd].mean()) for sd in SDS}, **{f"formula_ratio_{sd}": float(f[sd].mean() / f[.05].mean()) for sd in SDS[1:]}}
    out["lowest_limit"] = {str(sd): float(limits(c.z, sd=sd, low=LOW_HERE).min(1).mean()) for sd in SDS}
    out["lines"] = {str(sd): {"p10": float(q_inv(L[sd][-1], .1)), "median": float(q_inv(L[sd][-1], .5)), "p90": float(q_inv(L[sd][-1], .9)), "shorter_than_mean_lines": int((L[sd][-1] < L[sd][-1].mean()).sum())} for sd in SDS}
    out["whole_15min"] = {n: {**{f"{sd}": mean_band(g(L[sd])) for sd in SDS}, **{f"ratio_{sd}": ratio_band(g(L[sd]), g(L[.05])) for sd in SDS[1:]}} for n, g in (("mean", lambda t: t.mean(0)), ("longest", lambda t: t.max(0)))}
    # 終わりの時が、先頭の止まりからどれだけたった所か（止まっている最中は0秒）
    since = go[::-1].argmin(0) * DT; back = L[.15][-1] <= L[.05][-1]; B = np.array([0, 15, 60, 1e9])
    out["reverse"] = {"lines": int(back.sum()), "since_last_stop_sec": [float(t) for t in since[back]], "end_0.05": [float(t) for t in L[.05][-1][back]], "end_0.15": [float(t) for t in L[.15][-1][back]]}
    out["by_since"] = [{"from_sec": float(a), "to_sec": float(b), "lines": int(s.sum()), "reverse_lines": int((back & s).sum()), **{f"end_{sd}": float(L[sd][-1][s].mean()) for sd in SDS}} for a, b in zip(B[:-1], B[1:]) for s in [(since >= a) & (since < b)]]
    out["places"] = {}
    for p in PLACES:
        q = Case(place=p); d = scene(q); g = {sd: formula(q, sd).mean() for sd in SDS}; out["places"][p] = {**d, **{f"no_stop_formula_ratio_{sd}": float(g[sd] / g[.05]) for sd in SDS[1:]}}
    rows = [scene(Case(seed=s)) for s in REMAKE]; out["remake"] = {str(s): r for s, r in zip(REMAKE, rows)}; out["remake_span"] = span(rows)
    write_json(out)
    K = list(out["main"]); flat = lambda d: [x for k in K for x in d[k]]
    write_csv(RES / "settings.csv", ["changed", "value"] + [k + t for k in K for t in ("", "_low", "_high")], [["主な場", "-"] + flat(out["main"]), ["止まらない列", "-"] + flat(out["no_stop"])]
              + [["置き方", p] + flat(d) for p, d in out["places"].items()] + [["作り直し", s] + flat(d) for s, d in out["remake"].items()])
    write_csv(DATA / "end_length_200.csv", ["line"] + [f"stops_{sd}" for sd in SDS] + [f"no_stop_{sd}" for sd in SDS] + ["since_last_stop_sec"],
              [[i + 1] + [float(L[sd][-1][i]) for sd in SDS] + [float(keep[sd][i]) for sd in SDS] + [float(since[i])] for i in range(RUNS)])
    sec = np.arange(99, 9000, 100); write_csv(DATA / "mean_length_by_time.csv", ["minute"] + [f"stops_{sd}" for sd in SDS], [[float((k + 1) * DT / 60)] + [float(L[sd][k].mean()) for sd in SDS] for k in sec])

    # ---- 図1：15分後の長さ ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(3)
    M, N = [out["main"][f"end_{sd}"] for sd in SDS], [out["no_stop"][f"end_{sd}"] for sd in SDS]
    bars(ax, x - .2, M, .36, color=BLUE, label="ときどき止まりながら歩く列"); bars(ax, x + .2, N, .36, color=GREEN, label="止まらずに歩く列")
    ax.axhline(out["usual"], color=INK, ls=":", lw=1.4, label="ふだんの長さ（式）")
    for i in range(3): tag(ax, i - .2, max(M[i][2], out["usual"]) + 3, M[i][0], unit="m"); tag(ax, i + .2, N[i][2] + 3, N[i][0], unit="m")
    ax.set_xticks(x); ax.set_xticklabels(["上限のばらつき\n毎秒0.05m", "2倍\n（0.1m）", "3倍\n（0.15m）"]); ax.set_ylim(0, 250); ax.set_ylabel("15分歩いたあとの列の長さ（m）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("止まりながら歩くこの場では、列の伸びは小さい")
    save(fig, "a3659_end_length.png", SRC + "。200通りの平均、縦の細い線は幅")

    # ---- 図2：200通りの1つずつ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True); j = (np.arange(RUNS) * 0.618034 % 1 - .5) * .5
    for ax, D, col, t in zip(axes, ({sd: L[sd][-1] for sd in SDS}, keep), (BLUE, GREEN), ("ときどき止まりながら歩く列", "止まらずに歩く列")):
        for i, sd in enumerate(SDS):
            ax.plot(i + j, D[sd], "o", color=LIGHT, ms=3.5, label="列1つずつ（200通り）" if i == 0 else None); ax.plot([i - .32, i + .32], [D[sd].mean()] * 2, color=col, lw=2.6, label="平均" if i == 0 else None)
            ax.plot([i - .32, i + .32], [q_inv(D[sd], .5)] * 2, color=INK, lw=1.4, ls="--", label="真ん中の列" if i == 0 else None)
        ax.set_xticks(range(3)); ax.set_xticklabels(["0.05", "0.1（2倍）", "0.15（3倍）"]); ax.set_xlabel("上限の人ごとのばらつき（毎秒m）"); ax.set_title(t, fontsize=12); ax.set_ylim(0, 380); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    axes[0].set_ylabel("15分歩いたあとの列の長さ（m）"); fig.tight_layout(w_pad=2)
    save(fig, "a3659_each_line.png", SRC)

    # ---- 図3：倍率 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for i, sd in enumerate(SDS[1:]):
        k = f"ratio_{sd}"; P = [d[k][0] for d in out["places"].values()]; R = [r[k][0] for r in rows]
        ax.plot(P, [i + .22] * len(P), "o", color=GRAY, ms=5, label="決まりを1つ変えた列" if i == 0 else None); ax.plot(R, [i - .22] * 5, "s", color=GRAY, ms=5, mfc="white", label="場の作り直し5通り" if i == 0 else None)
        for d, col, lab in ((out["main"], BLUE, "止まりながら歩く列"), (out["no_stop"], GREEN, "止まらずに歩く列")):
            m, a, b = d[k]; ax.errorbar([m], [i], xerr=[[m - a], [b - m]], fmt="o", color=col, ecolor=INK, elinewidth=1, capsize=3, ms=9, label=lab if i == 0 else None); ax.text(m, i + .1 if col == GREEN else i + .32, f"{round_half_up(m, 2)}倍", ha="center", fontsize=9.5)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["ばらつき2倍", "ばらつき3倍"]); ax.set_ylim(-.5, 1.6); ax.set_xlim(.9, 3.2); ax.axvline(1, color=GRAY, lw=1); ax.set_xlabel("15分後の列の長さが、ばらつき0.05のときの何倍か")
    ax.legend(frameon=False, fontsize=9.5, ncol=4, loc="upper center", bbox_to_anchor=(.45, -.16)); ax.set_title("どの置き方でも、止まりながら歩くほうが倍率は小さい")
    save(fig, "a3659_ratio.png", SRC + "。横の細い線は幅", y=-.1)


if __name__ == "__main__":
    main()
