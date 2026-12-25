import json
import common
from common import *

ART = 3660
SRC = "出典：作成者が置いた架空のデータ（記事3660。乱数の種 3657）"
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


FAST = 1.2                                     # 速めた先頭の速さ（毎秒m）
del PLACES["刻み0.025秒"]                      # 30分を歩かせるので、刻みの確かめは0.05秒までにする


def ends(c, stops=STOPS, speeds=(LEAD, FAST), keep=None):
    """30分の終わりの長さ・平均の長さ・いちばん長いとき・40番目の人の止まる秒・先頭の進む距離（列ごと）"""
    go = lead_plan(c.u[:, :stops], c.sec[:, :stops]) if stops else no_stop(MINUTES); o = {}
    for ld in speeds:
        w = c.walk(limits(c.z), go, lead=ld); q = w["length"]; o[ld] = dict(end=q[-1].copy(), mean=q.mean(0), longest=q.max(0), last=last(w), lead_m=w["x"][:, 0].copy())
        if keep is not None: keep[stops, ld] = q[:, 0].copy()
    return o


def scene(c, stops=STOPS):
    o = ends(c, stops); return {"end_1.1": mean_band(o[LEAD]["end"]), "end_1.2": mean_band(o[FAST]["end"]), "ratio": ratio_band(o[FAST]["end"], o[LEAD]["end"])}


def formula(c, ld):
    """止まらない列の長さの式：ふだんの長さ＋（先頭の速さ−いちばん低い上限）×秒。平均"""
    return float((c.usual(ld) + np.maximum(ld - limits(c.z).min(1), 0) * MINUTES * 60).mean())


def main():
    c = Case(); one = {}; S = (LEAD, 1.15, FAST, 1.25, 1.3); A, N = ends(c, speeds=S, keep=one), ends(c, 0, S, one)
    out = {"field_check": field_result(), "lead_speed": {}}
    for ld in S:
        out["lead_speed"][str(ld)] = {**{k: mean_band(A[ld][k]) for k in ("end", "mean", "longest", "last")}, "lead_m": float(A[ld]["lead_m"].mean()), "no_stop_end": mean_band(N[ld]["end"]), "no_stop_formula": formula(c, ld), "usual": c.usual(ld)}
    out["main"] = {**{f"ratio_{k}": ratio_band(A[FAST][k], A[LEAD][k]) for k in ("end", "mean", "longest", "last")}, "no_stop_ratio": ratio_band(N[FAST]["end"], N[LEAD]["end"]), "no_stop_formula_ratio": formula(c, FAST) / formula(c, LEAD),
                   "usual_ratio": c.usual(FAST) / c.usual(), "lead_m_ratio": float(A[FAST]["lead_m"].mean() / A[LEAD]["lead_m"].mean()), "shorter_lines": int((A[FAST]["end"] <= A[LEAD]["end"]).sum()),
                   "end_added_m": mean_band(A[FAST]["end"] - A[LEAD]["end"]), "usual_added_m": c.usual(FAST) - c.usual(), "lead_stop_sec_mean": float(steps_of(c.sec).sum(1).mean() * DT)}
    low = limits(c.z).min(1); out["lowest_limit"] = {"mean": float(low.mean()), "lines_below_1.2": int((low < FAST).sum()), "lines_below_1.1": int((low < LEAD).sum())}
    out["stops"] = {"0": {"end_1.1": mean_band(N[LEAD]["end"]), "end_1.2": mean_band(N[FAST]["end"]), "ratio": out["main"]["no_stop_ratio"], "lead_stop_sec_mean": 0.0}}
    for k in (5, 10, 20): out["stops"][str(k)] = {**scene(c, k), "lead_stop_sec_mean": float(steps_of(c.sec[:, :k]).sum(1).mean() * DT)}
    out["places"] = {}
    for p in PLACES:
        q = Case(place=p); out["places"][p] = {**scene(q), "no_stop_formula_ratio": formula(q, FAST) / formula(q, LEAD)}
    rows = [scene(Case(seed=s)) for s in REMAKE]; out["remake"] = {str(s): r for s, r in zip(REMAKE, rows)}; out["remake_span"] = span(rows)
    write_json(out)
    flat = lambda d: [x for k in ("end_1.1", "end_1.2", "ratio") for x in d[k]]
    write_csv(RES / "settings.csv", ["changed", "value"] + [k + t for k in ("end_1.1", "end_1.2", "ratio") for t in ("", "_low", "_high")], [["先頭の止まる回数", k] + flat(d) for k, d in out["stops"].items()]
              + [["置き方", p] + flat(d) for p, d in out["places"].items()] + [["作り直し", s] + flat(d) for s, d in out["remake"].items()])
    write_csv(DATA / "end_length_200.csv", ["line", "stops_1.1", "stops_1.2", "no_stop_1.1", "no_stop_1.2"], [[i + 1] + [float(D[ld]["end"][i]) for D in (A, N) for ld in (LEAD, FAST)] for i in range(RUNS)])
    K = np.arange(9, 18000, 10); write_csv(DATA / "line1_length.csv", ["minute", "stops_1.1", "stops_1.2", "no_stop_1.1", "no_stop_1.2"], [[float((k + 1) * DT / 60)] + [float(one[s, ld][k]) for s in (20, 0) for ld in (LEAD, FAST)] for k in K])

    # ---- 図1：30分の終わりの長さ ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); D = out["lead_speed"]
    for i, k in enumerate(("end", "no_stop_end")):
        for d, ld, col in ((-.2, "1.1", BLUE), (.2, "1.2", ORANGE)):
            b = D[ld][k]; no = i == 1; bars(ax, [i + d], [b], .36, color="white" if no else col, edgecolor=GREEN if no else col, linewidth=2, hatch=("//" if ld == "1.2" else None) if no else None, label=("止まらない列・" if no else "20回止まる列・") + f"先頭が毎秒{ld}m"); tag(ax, i + d, b[2] + 2, b[0], unit="m")
    for i, k in enumerate(("ratio_end", "no_stop_ratio")): ax.text(i, 158, f"{round_half_up(out['main'][k][0], 2):.2f}倍", ha="center", fontsize=13)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["先頭が20回止まる30分", "一度も止まらない30分"]); ax.set_ylim(0, 175); ax.set_ylabel("30分の終わりの列の長さ（m）")
    ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.1)); ax.set_title("20回止まるこの場では、先頭を1割足らず速めても1割は伸びない")
    save(fig, "a3660_end_length.png", SRC + "。200通りの平均、縦の細い線は幅", y=-.1)

    # ---- 図2：止まる回数と倍率 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4)); ks = [0, 5, 10, 20]; R = [out["stops"][str(k)]["ratio"] for k in ks]
    ax = axes[0]; ax.axhline(1, color=GRAY, lw=1); ax.axhline(out["main"]["usual_ratio"], color=INK, ls=":", lw=1.4, label="ふだんの長さだけの倍率（式）")
    show(ax, ks[1:], R[1:], BLUE, fmt="o-", ms=8, label="止まりながら歩く列"); show(ax, [0], R[:1], GREEN, fmt="o", ms=8, label="止まらない列")
    for k, r in zip(ks, R): ax.text(k + .5, r[2] + .02, f"{round_half_up(r[0], 2):.2f}倍", fontsize=9.5)
    ax.set_xticks(ks); ax.set_xlim(-1, 23); ax.set_ylim(.9, 2.2); ax.set_xlabel("30分に先頭が止まる回数"); ax.set_ylabel("終わりの長さが、毎秒1.1mのときの何倍か"); ax.legend(frameon=False, fontsize=9.5); ax.set_title("止まる回数が少ないほど、倍率は大きい", fontsize=12)
    ax = axes[1]; x = [float(s) for s in D]; ax.plot(x, [D[s]["no_stop_formula"] for s in D], ":", color=INK, lw=1.4, label="止まらない列（式）")
    show(ax, x, [D[s]["no_stop_end"] for s in D], GREEN, fmt="o", ms=7, label="止まらない列"); show(ax, x[1:], [D[s]["end"] for s in D][1:], ORANGE, fmt="o", ms=7, label="20回止まる列（速めた）"); show(ax, x[:1], [D["1.1"]["end"]], BLUE, fmt="o", ms=7, label="20回止まる列（毎秒1.1m）")
    ax.set_xticks(x); ax.set_ylim(0, 340); ax.set_xlabel("先頭の速さ（毎秒m）"); ax.set_ylabel("30分の終わりの列の長さ（m）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("先頭をもっと速めたとき", fontsize=12)
    fig.tight_layout(w_pad=3); save(fig, "a3660_stops_and_speed.png", SRC + "。縦の細い線は幅")

    # ---- 図3：1つ目の列の30分 ----
    fig, ax = plt.subplots(figsize=(9, 4.4)); t = (K + 1) * DT / 60
    ax.plot(t, one[0, FAST][K], ":", color=GREEN, lw=2, label="止まらない・毎秒1.2m"); ax.plot(t, one[0, LEAD][K], color=GREEN, lw=1.6, label="止まらない・毎秒1.1m")
    ax.plot(t, one[20, FAST][K], color=ORANGE, lw=1.5, label="20回止まる・毎秒1.2m"); ax.plot(t, one[20, LEAD][K], color=BLUE, lw=1.5, label="20回止まる・毎秒1.1m")
    ax.set_xlim(0, 30); ax.set_ylim(0, None); ax.set_xlabel("歩き始めてからの分"); ax.set_ylabel("列の長さ（m）"); ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.16)); ax.set_title("1つ目の列の30分：止まるたびに縮み、伸びがたまらない")
    save(fig, "a3660_line1_30min.png", SRC + "。200通りの1つ目の列", y=-.14)


if __name__ == "__main__":
    main()
