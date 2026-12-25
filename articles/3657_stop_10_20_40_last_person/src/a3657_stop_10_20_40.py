import json
import common
from common import *

ART = 3657
SRC = "出典：作成者が置いた架空のデータ（記事3657。乱数の種 3657）"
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


STOP = (10, 20, 40)
STEPS = {"0.1": None, "0.05": "刻み0.05秒", "0.025": "刻み0.025秒"}


def scene(c, stops=STOP):
    return {str(s): mean_band(last(c.walk(limits(c.z), one_stop(s)))) for s in stops}


def detail(c, s):
    w = c.walk(limits(c.z), one_stop(s)); v = last(w)
    return {"last": mean_band(v), "lead_minus_last": s - float(v.mean()), "zero_share_pct": 100 * float((v == 0).mean()), "p10": float(q_inv(v, .1)),
            "p90": float(q_inv(v, .9)), "longer_than_lead_share_pct": 100 * float((v > s).mean())}, w["stopped"].mean(0), v


def main():
    out = {"field_check": field_result(), "main": {}, "no_ahead": {}}; place, dots = {}, {}
    for s in (5, 10, 20, 30, 40, 60):
        out["main"][str(s)], place["main", s], dots[s] = detail(Case(), s)
        out["no_ahead"][str(s)], place["none", s], _ = detail(Case(place="先読みなし"), s)
    out["people"] = {n: {str(s): {str(i): float(place[n, s][i - 2]) for i in (2, 6, 11, 21, 31, 40)} for s in STOP} for n in ("main", "none")}
    c = Case(place="先読みなし"); out["no_ahead_watch_after"] = {str(a): mean_band(last(c.walk(limits(c.z), one_stop(10, after=a)))) for a in (180, 240, 600)}
    c = Case(); out["main_watch_after_600"] = mean_band(last(c.walk(limits(c.z), one_stop(10, after=600))))
    out["ahead"] = {str(a): scene(Case(ahead=a)) for a in (0., .1, .2, .3, .4, .5, .6, .7)}
    out["places"] = {p: scene(Case(place=p)) for p in PLACES if not p.startswith("刻み")}
    rows = [scene(Case(seed=s)) for s in REMAKE]; out["remake"] = {str(s): r for s, r in zip(REMAKE, rows)}; out["remake_span"] = span(rows)
    # 計算の刻みを細かくする：主な場と先読みなし、先読みの向きが入れかわるあたり
    out["step"] = {}
    for d, p in STEPS.items():
        q = {"main": Case(place=p), "no_ahead": Case(place=p, ahead=0.), "ahead_0.2": Case(place=p, ahead=.2), "ahead_0.3": Case(place=p, ahead=.3)}; o = out["step"][d] = {}
        for k, c in q.items():
            for s in (5, 10, 20, 40) if k in ("main", "no_ahead") else (10,):
                v = last(c.walk(limits(c.z), one_stop(s))); o[f"{k}_{s}"] = {"last": mean_band(v), "zero_share_pct": 100 * float((v < 1e-9).mean())}
    write_json(out)
    flat = lambda d: [x for s in STOP for x in d[str(s)]]
    H = [f"stop{s}{t}" for s in STOP for t in ("", "_low", "_high")]
    write_csv(RES / "settings.csv", ["changed", "value"] + H, [["主な場", "-"] + flat({k: out["main"][k]["last"] for k in map(str, STOP)})] + [["置き方", p] + flat(d) for p, d in out["places"].items()]
              + [["先読みの秒", a] + flat(d) for a, d in out["ahead"].items()] + [["作り直し", s] + flat(d) for s, d in out["remake"].items()]
              + [[n, d] + flat({str(s): o[f"{k}_{s}"]["last"] for s in STOP}) for k, n in (("main", "刻み"), ("no_ahead", "先読みなしで刻み")) for d, o in out["step"].items()])
    write_csv(DATA / "by_person.csv", ["person"] + [f"{n}_stop{s}" for n in ("main", "no_ahead") for s in STOP],
              [[i + 2] + [float(place[n, s][i]) for n in ("main", "none") for s in STOP] for i in range(39)])
    write_csv(DATA / "last_person_200.csv", ["line"] + [f"stop{s}" for s in STOP], [[i + 1] + [float(dots[s][i]) for s in STOP] for i in range(RUNS)])

    # ---- 図1：先頭の止まる秒と、いちばん後ろの人の止まる秒 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = np.arange(3)
    M, N = [out["main"][str(s)]["last"] for s in STOP], [out["no_ahead"][str(s)]["last"] for s in STOP]
    bars(ax, x - .2, M, .36, color=BLUE, label="先を読んで歩く列（主な場）"); bars(ax, x + .2, N, .36, color=BROWN, label="先読みなしの列（逆の例）")
    for i, s in enumerate(STOP):
        ax.plot([i - .42, i + .42], [s, s], color=INK, lw=2, label="先頭の人" if i == 0 else None)
        for j, (d, mk, col) in enumerate((("0.05", "o", "white"), ("0.025", "o", GRAY))):
            for k, dx in (("main", -.2), ("no_ahead", .2)): ax.plot(i + dx - .06 + .12 * j, out["step"][d][f"{k}_{s}"]["last"][0], mk, color=col, mec=INK, mew=.8, ms=7, ls="", zorder=5, label=f"計算の刻みを{d}秒に細かくした値" if i == 0 and k == "main" else None)
        top = lambda k, b: max(b[2], *(out["step"][d][f"{k}_{s}"]["last"][0] + .8 for d in ("0.05", "0.025"))); tag(ax, i - .2, top("main", M[i]) + .6, M[i][0]); tag(ax, i + .2, top("no_ahead", N[i]) + .6, N[i][0])
    ax.set_xticks(x); ax.set_xticklabels([f"先頭が{s}秒止まる" for s in STOP]); ax.set_ylim(0, 72); ax.set_ylabel("40番目の人の止まる秒（平均）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("先を読んで歩くこの場では先頭より短く、先読みをなくすと長い")
    save(fig, "a3657_last_person.png", SRC + "。200通りの平均、縦の細い線は幅。棒と数字は刻み0.1秒の値")

    # ---- 図2：列の何番目かごと ----
    fig, axes = plt.subplots(1, 3, figsize=(11, 4)); p = np.arange(2, 41)
    for ax, s in zip(axes, STOP):
        ax.axhline(s, color=INK, lw=1.6, label="先頭の人"); ax.plot(p, place["none", s], color=BROWN, lw=2, label="先読みなしの列"); ax.plot(p, place["main", s], color=BLUE, lw=2, label="主な場の列")
        ax.set_ylim(0, 60); ax.set_xlim(1, 41); ax.set_xticks([2, 10, 20, 30, 40]); ax.set_xlabel("先頭から何番目か"); ax.set_title(f"先頭が{s}秒止まる", fontsize=12)
    axes[0].set_ylabel("止まる秒（平均）"); fig.tight_layout(w_pad=2)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, .02))
    save(fig, "a3657_by_person.png", SRC + "。200通りの平均、刻み0.1秒の値", y=-.08)

    # ---- 図3：先読みの長さを変える ----
    fig, axes = plt.subplots(1, 3, figsize=(11, 4)); a = [float(k) for k in out["ahead"]]
    for ax, s in zip(axes, STOP):
        B = [out["ahead"][k][str(s)] for k in out["ahead"]]; ax.axhline(s, color=INK, lw=1.6, label="先頭の人")
        show(ax, a[1:5] + a[6:], B[1:5] + B[6:], GRAY, fmt="o", ms=6, label="先読みの長さを変えた列"); show(ax, a[:1], B[:1], BROWN, fmt="o", ms=8, label="先読みなしの列"); show(ax, a[5:6], B[5:6], BLUE, fmt="o", ms=8, label="主な場の列（0.5秒）")
        ax.set_ylim(-1, 60); ax.set_xlabel("先読みの長さ（秒）"); ax.set_title(f"先頭が{s}秒止まる", fontsize=12)
    axes[0].set_ylabel("40番目の人の止まる秒（平均）"); fig.tight_layout(w_pad=2)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, ncol=4, loc="upper center", bbox_to_anchor=(.5, .02))
    save(fig, "a3657_look_ahead.png", SRC + "。200通りの平均、縦の細い線は幅、刻み0.1秒の値", y=-.08)


if __name__ == "__main__":
    main()
