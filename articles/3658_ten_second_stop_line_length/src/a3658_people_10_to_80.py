import json
import common
from common import *

ART = 3658
SRC = "出典：作成者が置いた架空のデータ（記事3658。乱数の種 3657）"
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


PEOPLES = (10, 20, 40, 80)
STEPS = {"0.1": None, "0.05": "刻み0.05秒", "0.025": "刻み0.025秒"}


def one(c, s, n):
    return c.walk(limits(c.z, n), one_stop(s, after=100 + 2 * n))


def scene(c, stops=(10, 20), peoples=PEOPLES):
    return {f"{s}_{n}": mean_band(last(one(c, s, n))) for s in stops for n in peoples}


def main():
    out = {"field_check": field_result(), "main": {}, "no_ahead": {}}; V, line = {}, {}
    for name, place in (("main", None), ("no_ahead", "先読みなし")):
        for s in (10, 20):
            for n in PEOPLES + (160,):
                w = one(Case(place=place), s, n); v = V[name, s, n] = last(w)
                out[name][f"{s}_{n}"] = {"last": mean_band(v), "zero_share_pct": 100 * float((v == 0).mean()), "p10": float(q_inv(v, .1)), "p90": float(q_inv(v, .9)),
                                         "longer_than_lead_share_pct": 100 * float((v > s).mean())}
                if n == 160: line[name, s] = w["stopped"]
    out["pair_diff"] = {name: {f"{s}_{b}_minus_{a}": mean_band(V[name, s, b] - V[name, s, a]) for s in (10, 20) for a, b in ((10, 20), (20, 40), (40, 80), (80, 160), (40, 160))} for name in ("main", "no_ahead")}
    out["stopped_only"] = {f"{s}_{n}": {"lines": int((V["main", s, n] > 0).sum()), "mean_sec": float(V["main", s, n][V["main", s, n] > 0].mean())} for s in (10, 20) for n in PEOPLES + (160,)}
    out["same_as_nth_in_160"] = {f"{s}_{n}": float(np.abs(V["main", s, n] - line["main", s][:, n - 2]).max()) for s in (10, 20) for n in PEOPLES}
    out["ahead"] = {str(a): scene(Case(ahead=a), (10,)) for a in (0., .1, .2, .3, .4, .5, .6, .7)}
    out["places"] = {p: scene(Case(place=p)) for p in PLACES if not p.startswith("刻み")}
    # 刻みを細かくする：160人の列を1回歩かせ、10・20・40・80・160番目の人を読む（後ろに人がいても、前の人の歩き方は変わらない）
    out["step"], fine = {}, {}
    for d, place in STEPS.items():
        out["step"][d] = {}
        for s in (10, 20):
            q = one(Case(place=place), s, 160)["stopped"]; fine[d, s] = q.mean(0); v = {n: q[:, n - 2] for n in PEOPLES + (160,)}
            out["step"][d].update({f"{s}_{n}": {"last": mean_band(v[n]), "zero_share_pct": 100 * float((v[n] < 1e-9).mean())} for n in v})
            out["step"][d].update({f"{s}_{b}_minus_{a}": mean_band(v[b] - v[a]) for a, b in ((20, 40), (40, 80), (80, 160))})
    # 先読みなしでも刻みを細かくする。場の作り直し5通りも、刻み0.05秒で80人の列を歩かせ、40番目と80番目を比べる
    out["step_no_ahead"] = {}
    for d, place in STEPS.items():
        q = one(Case(place=place, ahead=0.), 10, 80)["stopped"]; out["step_no_ahead"][d] = {f"10_{n}": mean_band(q[:, n - 2]) for n in PEOPLES}
    again = []
    for s in REMAKE:
        q = one(Case(seed=s, place="刻み0.05秒"), 10, 80)["stopped"]; again.append({**{f"10_{n}": mean_band(q[:, n - 2]) for n in PEOPLES}, "10_80_minus_40": mean_band(q[:, 78] - q[:, 38])})
    out["remake_step0.05"] = {str(s): r for s, r in zip(REMAKE, again)}; out["remake_step0.05_span"] = span(again)
    rows = [scene(Case(seed=s)) for s in REMAKE]; out["remake"] = {str(s): r for s, r in zip(REMAKE, rows)}; out["remake_span"] = span(rows)
    write_json(out)
    K = [f"{s}_{n}" for s in (10, 20) for n in PEOPLES]; flat = lambda d: [x for k in K for x in d[k]]
    write_csv(RES / "settings.csv", ["changed", "value"] + [f"stop{k.replace('_', '_people')}{t}" for k in K for t in ("", "_low", "_high")],
              [["主な場", "-"] + flat({k: out["main"][k]["last"] for k in K})] + [["置き方", p] + flat(d) for p, d in out["places"].items()] + [["作り直し", s] + flat(d) for s, d in out["remake"].items()]
              + [["刻み", d] + flat({k: v[k]["last"] for k in K}) for d, v in out["step"].items()])
    write_csv(DATA / "by_person_160.csv", ["person", "main_stop10", "main_stop20", "no_ahead_stop10", "no_ahead_stop20", "main_stop10_zero_share_pct", "step0.025_stop10", "step0.025_stop20"],
              [[i + 2] + [float(line[k][:, i].mean()) for k in (("main", 10), ("main", 20), ("no_ahead", 10), ("no_ahead", 20))] + [100 * float((line["main", 10][:, i] == 0).mean())] + [float(fine["0.025", s][i]) for s in (10, 20)] for i in range(159)])

    # ---- 図1：人数と、いちばん後ろの人の止まる秒 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6)); x = np.arange(4)
    for ax, s in zip(axes, (10, 20)):
        M, N = [out["main"][f"{s}_{n}"]["last"] for n in PEOPLES], [out["no_ahead"][f"{s}_{n}"]["last"] for n in PEOPLES]
        bars(ax, x - .2, M, .36, color=BLUE, label="先を読んで歩く列（主な場）"); bars(ax, x + .2, N, .36, color=BROWN, label="先読みなしの列（逆の例）"); ax.axhline(s, color=INK, lw=1.6, label="先頭の人")
        for j, (d, col) in enumerate((("0.05", "white"), ("0.025", GRAY))):
            ax.plot(x - .26 + .12 * j, [out["step"][d][f"{s}_{n}"]["last"][0] for n in PEOPLES], "o", color=col, mec=INK, mew=.8, ms=6, zorder=5, label=f"主な場で、計算の刻みを{d}秒に細かくした値")
        for i in range(4): tag(ax, i - .2, max(M[i][2], *(out["step"][d][f"{s}_{PEOPLES[i]}"]["last"][0] + .9 for d in ("0.05", "0.025"))) + .6, M[i][0]); tag(ax, i + .2, N[i][2] + .6, N[i][0])
        ax.set_xticks(x); ax.set_xticklabels([f"{n}人" for n in PEOPLES]); ax.set_ylim(0, 58); ax.set_xlabel("列の人数"); ax.set_title(f"先頭が{s}秒止まる", fontsize=12)
    axes[0].set_ylabel("いちばん後ろの人の止まる秒（平均）"); fig.tight_layout(w_pad=2)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, .02))
    save(fig, "a3658_by_people.png", SRC + "。200通りの平均、縦の細い線は幅。棒と数字は刻み0.1秒の値", y=-.13)

    # ---- 図2：160人の列の、何番目かごと ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4)); p = np.arange(2, 161)
    for ax, s in zip(axes, (10, 20)):
        ax.axhline(s, color=INK, lw=1.6, label="先頭の人"); ax.plot(p, line["main", s].mean(0), color=BLUE, lw=2, label="主な場の列（刻み0.1秒）")
        ax.plot(p, fine["0.05", s], ":", color=GRAY, lw=2, label="刻み0.05秒"); ax.plot(p, fine["0.025", s], color=GRAY, lw=2, label="刻み0.025秒")
        ax.set_xticks([10, 20, 40, 80, 120, 160]); ax.set_xlim(0, 162); ax.set_ylim(0, 1.12 * s); ax.set_yticks(range(0, s + 1, s // 5)); ax.set_xlabel("先頭から何番目か（160人の列）"); ax.set_title(f"先頭が{s}秒止まる", fontsize=12)
    axes[0].set_ylabel("止まる秒（平均）"); fig.tight_layout(w_pad=2)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, ncol=4, loc="upper center", bbox_to_anchor=(.5, .02))
    save(fig, "a3658_along_the_line.png", SRC + "。200通りの平均", y=-.08)

    # ---- 図3：10秒の止まりで、止まらずに済む列と、長く止まる列 ----
    fig, axes = plt.subplots(1, 5, figsize=(11, 4), sharey=True)
    for ax, n in zip(axes, PEOPLES + (160,)):
        v = V["main", 10, n]; z = 100 * (v == 0).mean(); h = 100 * np.histogram(v[v > 0], np.arange(0, 13, 1))[0] / RUNS
        ax.barh(np.arange(12) + .5, h, .9, color=BLUE); ax.barh(-.9, z, .9, color=LIGHT, edgecolor=BLUE); ax.text(z + 1, -.9, f"{round_half_up(z, 1)}%", va="center", fontsize=9)
        ax.axhline(10, color=INK, lw=1.2); ax.set_xlim(0, 48); ax.set_title(f"{n}人", fontsize=12); ax.set_xlabel("列の割合（%）", fontsize=10)
    axes[0].set_yticks([-.9, 0, 2, 4, 6, 8, 10, 12]); axes[0].set_yticklabels(["止まらない", "0", "2", "4", "6", "8", "10", "12"]); axes[0].set_ylabel("いちばん後ろの人の止まる秒")
    fig.tight_layout(w_pad=1); save(fig, "a3658_spread_of_lines.png", SRC + "。先頭が10秒止まるとき、200通りの分かれ方（刻み0.1秒）。黒い横線は先頭の10秒")


if __name__ == "__main__":
    main()
