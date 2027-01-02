"""4012 10匹がばらばらに歩くのと、2匹・5匹で1列になって同じ跡を踏むのとでは、線に跡が1本もない晩は何%ずつなのか？（雪の足跡）

1列は1本の道に見える。2匹の列は5本の道、5匹の列は2本の道。道の歩き方は共通の場の1匹と同じ。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 4012
N = 20_000                                      # 主な値の晩の数。刻み5mの確かめは半分
TURNS = (STRAIGHT, TURN, WINDING)
NAMES = {STRAIGHT: "ほぼまっすぐ（10度）", TURN: "共通の場（25度）", WINDING: "よく曲がる（60度）"}
COL = {STRAIGHT: GREEN, TURN: BLUE, WINDING: ORANGE}
KEY = {0: "0deg", STRAIGHT: "10deg", TURN: "25deg", WINDING: "60deg"}
SRC = f"出典：作成者が置いた架空の雪の原（乱数の種 {NO}）"
r4 = lambda v: round_half_up(v, 4)
t1 = lambda v: f"{round_half_up(v, 1):.1f}"
SEED = [NO, 1]
again_seed = lambda j: [NO * 100 + j, 1]        # 作り直し


def few(nights, kw):
    return nights // 2 if kw.get("step") == 5 else nights


def write_csv(path, head, rows):
    assert len(set(head)) == len(head)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def dump(out):
    raw = field_check(); got = rounded(raw)
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    assert out["field_check"]["all_equal"]
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def tally(fun, seed, nights=N, **kw):
    """まとまり（500晩）ごとに fun（（分子, 分母）の並び）を流した表"""
    return np.array([fun(w) for w in blocks(seed, few(nights, kw), **kw)], float)


def pct(tab, scale=100):
    """組ごとの [値, ±幅]"""
    return [[r4(scale * v) for v in ratio(tab[:, i])] for i in range(tab.shape[1])]


def span(rows):
    """作り直し5通りの、列ごとの [いちばん小さい値, いちばん大きい値]"""
    r = np.array(rows); return [[r4(a), r4(b)] for a, b in zip(r.min(0), r.max(0))]

ROADS = {10: "ばらばら", 5: "2匹の列", 2: "5匹の列", 1: "10匹で1列"}
MIXED = {"5匹の列1つと、ばらばら5匹": 6, "2匹の列3つと、ばらばら4匹": 7, "5匹の列1つ・2匹の列2つ・1匹": 4}      # 道の本数


def nothing(w, length=LINE):
    """道が1〜10本の時の、跡が1本もない晩。同じ晩の始めの1本、始めの2本…を使う"""
    c = table(crossings(w, length), w).cumsum(1); m = len(c)
    return [((c[:, r - 1] == 0).sum(), m) for r in range(1, 11)] + [(c[:, r - 1].sum() / 100, m) for r in range(1, 11)]


def in_a_row(seed, nights=N, days=3, **kw):
    """続けて何晩も跡がない割合。次の晩は、前の晩に歩き終わった所から、長さと向きを引き直して歩く。道10・5・2本ごとに、2晩続き・3晩続き"""
    rng = np.random.default_rng(seed); out = []
    for _ in range(nights // BLOCK):
        p = walk(rng, **kw); c = table(crossings(p), p).cumsum(1); empty = [c[:, r - 1] == 0 for r in (10, 5, 2)]; row = []
        for d in range(2, days + 1):
            v = walk(rng, **kw); v["x"] = v["x"] + p["x"][..., -1:] - v["x"][..., :1]; v["y"] = v["y"] + p["y"][..., -1:] - v["y"][..., :1]
            c = table(crossings(v), v).cumsum(1); empty = [e & (c[:, r - 1] == 0) for e, r in zip(empty, (10, 5, 2))]; row += [(e.sum(), BLOCK) for e in empty]; p = v
        out.append(row)
    return np.array(out, float)


def by_hand(seed, nights=200):
    """別の作りの照らし：原を写した枚数だけ線をずらし、道の1歩ごとに線をまたいだかを見て、道ごとの跡を数える。食い違った道の数"""
    w = next(blocks(seed, 500)); fast = table(crossings(w), w); bad = 0
    for m in range(nights):
        for a in range(ANIMALS):
            x, y, c = w["x"][m, a], w["y"][m, a], 0
            for j in range(-3, 4):
                for s in np.nonzero((y[1:] >= j * WIDE) != (y[:-1] >= j * WIDE))[0]:
                    at = x[s] + (j * WIDE - y[s]) / (y[s + 1] - y[s]) * (x[s + 1] - x[s]); c += any(i * WIDE <= at < i * WIDE + LINE for i in range(-3, 4))
            bad += c != fast[m, a]
    return int(bad)


def main():
    res = {t: pct(tally(nothing, SEED, turn=t)) for t in (0, *TURNS)}
    redo = {t: span([[v[0] for v in pct(tally(nothing, again_seed(j), turn=t))] for j in range(1, 6)]) for t in TURNS}
    more = {t: pct(np.concatenate([tally(nothing, again_seed(j), turn=t) for j in range(11, 16)])) for t in TURNS}         # 別の種で10万晩
    step = {s: {t: pct(tally(nothing, SEED, step=s, turn=t)) for t in TURNS} for s in (10, 5)}
    line = {ln: {t: pct(tally(lambda w: nothing(w, ln), SEED, turn=t)) for t in TURNS} for ln in (500, 2000)}
    row = {t: pct(in_a_row(SEED, turn=t)) for t in TURNS}
    P = lambda v: {ROADS[r]: v[r - 1] for r in (10, 5, 2, 1)}; one = {t: res[t][0][0] / 100 for t in res}
    dump({"main": {KEY[t]: {"none_pct": P(v), "one_road_to_the_power_pct": {ROADS[r]: r4(100 * one[t] ** r) for r in (10, 5, 2)}, "mean_tracks": {ROADS[r]: v[9 + r][0] for r in (10, 5, 2, 1)}, **({"redo": P(redo[t]), "extra_100000_nights": P(more[t])} if t else {}), "mixed_rows": {k: v[r - 1] for k, r in MIXED.items()}} for t, v in res.items()},
          "nights_in_a_row": {KEY[t]: {ROADS[r]: {"2晩": v[i], "2晩（1晩の値の2乗）": r4(100 * (res[t][r - 1][0] / 100) ** 2), "3晩": v[3 + i], "3晩（1晩の値の3乗）": r4(100 * (res[t][r - 1][0] / 100) ** 3)} for i, r in enumerate((10, 5, 2))} for t, v in row.items()},
          "step_m": {str(s): {KEY[t]: P(v) for t, v in q.items()} for s, q in step.items()}, "line_m": {str(ln): {KEY[t]: P(v) for t, v in q.items()} for ln, q in line.items()}, "by_hand_mismatch_of_2000": by_hand(SEED)})
    nm = lambda t: NAMES.get(t, "まったく曲がらない（0度）")
    write_csv(RES / "by_roads.csv", ["道の本数"] + [f"{nm(t)}（%）" for t in res], [[r] + [res[t][r - 1][0] for t in res] for r in range(1, 11)])
    write_csv(RES / "checks.csv", ["変えた決まり", "歩き方"] + [f"{v}（%）" for v in ROADS.values()], [[a, NAMES[t]] + [v[r - 1][0] for r in ROADS] for d, f in ((step, "刻み{}m"), (line, "線の長さ{}m")) for s, q in d.items() for a in [f.format(s)] for t, v in q.items()])
    w = next(blocks(SEED, 500)); c = table(crossings(w), w); write_csv(DATA / "first_500_nights.csv", ["晩"] + [f"{v}の跡（本）" for v in ROADS.values()], [[i + 1] + [int(c[i, :r].sum()) for r in ROADS] for i in range(500)])

    # 図1：ばらばらと5匹の列
    tot = {r: c[:, :r].sum(1) for r in ROADS}; n = int(np.nonzero((tot[10] == 2) & (tot[2] == 0))[0][0]); q = crossings(w)
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 5.9), sharey=True)
    for ax, r in zip(axs, (10, 2)):
        one_night = {k: v[n:n + 1, :r] for k, v in w.items() if k != "step"} | {"step": w["step"]}; draw_night(ax, one_night, 0, [PURPLE] + [GRAY] * 9, lw=1.4 if r == 10 else 3.6); k = (q["night"] == n) & (q["animal"] < r)
        ax.plot([0, LINE], [4, 4], color=INK, lw=4, solid_capstyle="butt", label="人が歩く線"); ax.scatter(q["at"][k], np.full(k.sum(), 4), s=70, color=BROWN, zorder=5, clip_on=False, label="横切った所"); ax.set_xticks(range(0, 2001, 500)); ax.set_yticks(range(0, 2001, 500)); ax.set_title(f"{'10匹がばらばら' if r == 10 else '5匹の列が2つ'}：道は{r}本、線の跡は{int(k.sum())}本")
    axs[1].set_ylabel(""); h, l = axs[0].get_legend_handles_labels(); h += [plt.Line2D([], [], color=PURPLE), plt.Line2D([], [], color=GRAY)]; l += ["注目する1本の道（左右で同じ道）", "ほかの道"]
    fig.tight_layout(); fig.legend(h, l, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.05)); save(fig, f"a{NO}_night_map.png", SRC + f"。{n + 1}晩め（ばらばらで平均の約2.4本に近い2本、5匹の列では0本だった、はじめの晩）。曲がり方25度。どちらも動物は10匹", y=-.06)

    # 図2：跡が1本もない晩
    fig, ax = plt.subplots(figsize=(9.6, 5.2)); H = {10: None, 5: "///", 2: "..."}
    for i, t in enumerate(TURNS):
        for j, r in enumerate((10, 5, 2)):
            v, e = res[t][r - 1]; x = i + (j - 1) * .28; ax.bar(x, v, .25, color=COL[t] if j == 0 else "white", edgecolor=COL[t], hatch=H[r], lw=1.5); ax.errorbar(x, v, e, color=INK, capsize=3, lw=1); ax.text(x, v + e + 1.3, f"{t1(v)}%", ha="center", fontsize=10.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([NAMES[t] for t in TURNS]); ax.set_ylim(0, 100); ax.set_ylabel("線に跡が1本もない晩（%）"); ax.legend([plt.Rectangle((0, 0), 1, 1, fc=GRAY if r == 10 else "white", ec=GRAY, hatch=H[r]) for r in H], ["10匹がばらばら", "2匹の列が5つ", "5匹の列が2つ"], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.09)); ax.set_title("動物は10匹いるのに、線に跡が1本もない晩")
    save(fig, f"a{NO}_empty_nights.png", SRC + "。20,000晩ずつ", y=-.07)

    # 図3：続けて跡がない
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.6), sharey=True)
    for ax, i, r in zip(axs, range(3), (10, 5, 2)):
        for t in TURNS:
            a = res[t][r - 1][0]; ax.plot([1, 2, 3], [a, row[t][i][0], row[t][3 + i][0]], color=COL[t], marker="o", lw=2.6, label=NAMES[t]); ax.plot([1, 2, 3], [100 * (a / 100) ** d for d in (1, 2, 3)], color=COL[t], ls=":", marker=".", lw=1.5); ax.text(3.08, row[t][3 + i][0] + ({TURN: 2.6, STRAIGHT: -1.2}.get(t, 0) if r == 10 else 0), f"{t1(row[t][3 + i][0])}%", va="center", fontsize=10.5, color=COL[t])
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["1晩", "2晩続き", "3晩続き"]); ax.set_xlim(.8, 3.6); ax.set_ylim(0, 100); ax.set_title({10: "10匹がばらばら", 5: "2匹の列が5つ", 2: "5匹の列が2つ"}[r])
    axs[0].set_ylabel("ずっと跡が1本もない割合（%）"); h, l = axs[0].get_legend_handles_labels(); h.append(plt.Line2D([], [], color=GRAY, ls=":", marker=".")); l.append("1晩の値を掛けた見込み"); fig.tight_layout(); fig.legend(h, l, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.5, -.08)); save(fig, f"a{NO}_in_a_row.png", SRC + "。20,000回ずつ。次の晩は、前の晩に歩き終わった所から歩く。雪は毎晩新しくなる", y=-.09)


if __name__ == "__main__":
    t0 = time.time(); main(); print("秒", round(time.time() - t0, 1), "（計算の時間", round(time.process_time(), 1), "）")
