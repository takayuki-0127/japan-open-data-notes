"""4011 雪が夜の半ばまで降り、後ろ半分・4分の1の時間の跡だけが残ると、線に跡を付けた動物の数は、全部残るときの何%ずつなのか？（雪の足跡）

線を横切った時刻が雪のやむ前なら、その跡は消えると置く。一晩のどの時刻に歩くかの決まりを変えて数える。
"""
import csv, json, time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 4011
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

PARTS = {.5: "後ろ半分", .25: "後ろ4分の1", .75: "後ろ4分の3"}
EVEN, DUSK, DAWN, ANY, FAST = "一晩に均して歩く", "日暮れに同じ速さで歩き始める", "同じ速さで夜明けに歩き終わる", "同じ速さで、始める時刻はでたらめ", "2倍の速さで、始める時刻はでたらめ"
LABELS = [f"{w}_{p}" for p in PARTS for w in ("animals", "tracks")]


def clock(kind, w, c, u):
    """横切った時刻（一晩を0〜1とする）。同じ速さ＝いちばん長い2,700mをちょうど一晩で歩く速さ。u は動物ごとの0〜1の乱数"""
    s = w["sum"][c["night"], c["animal"]]
    if kind == EVEN: return c["s"] / s
    if kind == DUSK: return c["s"] / LONG
    if kind == DAWN: return 1 - (s - c["s"]) / LONG
    k = 1 if kind == ANY else 2                 # 夜明けまでに歩き終わるように、始める時刻をでたらめに選ぶ
    return u[c["night"], c["animal"]] * (1 - s / LONG / k) + c["s"] / LONG / k


def left(kind, seed, nights=N, detail=False, **kw):
    """まとまりごとの、（残った数, 全部の数）。detail なら、付けた跡の本数（1本・2本・3本以上）ごとの動物も足す"""
    r2 = np.random.default_rng([*seed, 9]); out = []
    for w in blocks(seed, few(nights, kw), **kw):
        c = crossings(w); t = table(c, w); when = clock(kind, w, c, r2.random(t.shape)); row = []
        for part in PARTS:
            k = table(c, w, when >= 1 - part); row += [((k > 0).sum(), (t > 0).sum()), (k.sum(), t.sum())]
        if detail:
            for part in (.5, .25):
                k = table(c, w, when >= 1 - part) > 0
                for on in (t == 1, t == 2, t >= 3): row.append(((k & on).sum(), on.sum()))
            row += [((t == 1).sum(), (t > 0).sum()), (t.sum() / 100, (t > 0).sum())]
        out.append(row)
    return np.array(out, float)


def by_hand(seed, nights=80):
    """別の作りの照らし：線を横切る前に道を切り、後ろ半分の道だけで横切りを数え直す。食い違った動物の数"""
    w = next(blocks(seed, 500)); c = crossings(w); k = table(c, w, clock(EVEN, w, c, None) >= .5); bad = 0
    for m in range(nights):
        for a in range(ANIMALS):
            half, y, x, st, n = w["sum"][m, a] / 2, w["y"][m, a], w["x"][m, a], w["step"], 0
            for s in range(int(half // st), int(np.ceil(w["sum"][m, a] / st))):
                f0 = (half - s * st) / min(st, w["sum"][m, a] - s * st) if s * st < half else 0.; x0, y0 = x[s] + f0 * (x[s + 1] - x[s]), y[s] + f0 * (y[s + 1] - y[s])
                for j in range(-3, 4):
                    if (y0 >= j * WIDE) != (y[s + 1] >= j * WIDE):
                        at = x0 + (j * WIDE - y0) / (y[s + 1] - y0) * (x[s + 1] - x0); n += at % WIDE < LINE
            bad += n != k[m, a]
    return int(bad)


def draw(ax, w, n, cut, star):
    """雪がやむ前の道は点線、あとの道は実線"""
    for a in range(ANIMALS):
        m = int(np.ceil(w["sum"][n, a] / w["step"])) + 1; x, y = w["x"][n, a, :m] % WIDE, w["y"][n, a, :m] % WIDE; h = int(round(w["sum"][n, a] * cut / w["step"]))
        for i, j, ls, lw in ((0, h + 1, ":", 1.1), (h, m, "-", 1.9)):
            X, Y = x[i:j], y[i:j]; q = np.nonzero((np.abs(np.diff(X)) > WIDE / 2) | (np.abs(np.diff(Y)) > WIDE / 2))[0] + 1
            ax.plot(np.insert(X, q, np.nan), np.insert(Y, q, np.nan), color=PURPLE if a == star else GRAY, ls=ls, lw=lw)
    ax.set_xlim(0, WIDE); ax.set_ylim(0, WIDE); ax.set_aspect("equal"); ax.set_xticks(range(0, 2001, 500)); ax.set_yticks(range(0, 2001, 500)); ax.set_xlabel("東西（m）")


def main():
    res = {t: {EVEN: pct(left(EVEN, SEED, detail=True, turn=t))} for t in TURNS}
    for t in TURNS:
        for k in (DUSK, DAWN, ANY, FAST): res[t][k] = pct(left(k, SEED, turn=t))
    redo = {t: span([[v[0] for v in pct(left(EVEN, again_seed(j), turn=t))] for j in range(1, 6)]) for t in TURNS}
    more = {TURN: pct(np.concatenate([left(EVEN, again_seed(j), turn=TURN) for j in range(11, 16)]))}      # 別の種で10万晩
    step = {s: {t: pct(left(EVEN, SEED, step=s, turn=t)) for t in TURNS} for s in (10, 5)}
    size = {nm: pct(left(EVEN, SEED, **kw)) for nm, kw in (("全員1,500m歩く", dict(short=1500, long=1500)), ("歩く長さ2倍", dict(short=600, long=5400)))}
    six = lambda v: dict(zip(LABELS, v[:6])); G = ("1本", "2本", "3本以上")
    dump({"main": {KEY[t]: {**six(res[t][EVEN]), "redo": dict(zip(LABELS, redo[t])), "by_tracks_half": dict(zip(G, res[t][EVEN][6:9])), "by_tracks_quarter": dict(zip(G, res[t][EVEN][9:12])), "one_track_animals_pct": res[t][EVEN][12], "tracks_per_animal": res[t][EVEN][13]} for t in TURNS},
          "extra_100000_nights_25deg": six(more[TURN]), "when_they_walk": {k: {KEY[t]: six(res[t][k]) for t in TURNS} for k in (DUSK, DAWN, ANY, FAST)}, "step_m": {str(s): {KEY[t]: six(v) for t, v in q.items()} for s, q in step.items()},
          "walk_length_25deg": {k: six(v) for k, v in size.items()}, "by_hand_mismatch_of_800": by_hand(SEED)})
    head = ["歩く時刻の決まり", "歩き方"] + [f"{p}：{w}（%）" for p in PARTS.values() for w in ("動物の数", "跡の本数")]
    write_csv(RES / "when_they_walk.csv", head, [[k, NAMES[t]] + [v[0] for v in res[t][k][:6]] for k in (EVEN, DUSK, DAWN, ANY, FAST) for t in TURNS])
    write_csv(RES / "checks.csv", ["変えた決まり", *head[1:]], [[f"刻み{s}m", NAMES[t]] + [x[0] for x in v[:6]] for s, q in step.items() for t, v in q.items()] + [[k, NAMES[TURN]] + [x[0] for x in v[:6]] for k, v in size.items()])
    write_csv(DATA / "by_track_count.csv", ["歩き方", "一晩に付けた跡", "後ろ半分で残る動物（%）", "後ろ4分の1で残る動物（%）"], [[NAMES[t], g, res[t][EVEN][6 + i][0], res[t][EVEN][9 + i][0]] for t in TURNS for i, g in enumerate(G)])

    # 図1：一晩の跡のうち、残る分
    w = next(blocks(SEED, 500)); c = crossings(w); when = clock(EVEN, w, c, None); t, k = table(c, w), table(c, w, when >= .5)
    apart = lambda n: np.diff(np.sort(c["at"][c["night"] == n])).min() > 60                            # 印が重ならない晩
    n = int([m for m in np.nonzero((t.sum(1) == 3) & (k.sum(1) == 1) & ((t > 0).sum(1) == 2) & ((k > 0).sum(1) == 1) & ((k > 0) & (t == 2)).any(1))[0] if apart(m)][0]); star = int(np.argmax(t[n]))
    fig, ax = plt.subplots(figsize=(7.4, 7)); draw(ax, w, n, .5, star); ax.set_ylabel("南北（m）"); ax.plot([0, LINE], [4, 4], color=INK, lw=4, solid_capstyle="butt")
    q = c["night"] == n; on = when[q] >= .5; at = c["at"][q]
    ax.scatter(at[on], np.full(on.sum(), 4), s=80, color=BROWN, zorder=6, clip_on=False); ax.scatter(at[~on], np.full((~on).sum(), 4), s=80, facecolor="white", edgecolor=BROWN, lw=2, zorder=5, clip_on=False)
    L = lambda **kw: plt.Line2D([], [], **kw); ax.legend([L(color=INK, lw=4), L(color=PURPLE), L(color=GRAY), L(color=GRAY, ls=":"), L(marker="o", ls="", color=BROWN, ms=8), L(marker="o", ls="", mfc="white", mec=BROWN, mew=2, ms=8)],
              ["人が歩く線", "注目する1匹の、残った跡", "ほかの9匹の、残った跡", "点線：雪に消えた跡（前の半分）", f"残った横切り（{int(on.sum())}本）", f"消えた横切り（{int((~on).sum())}本）"], frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.09))
    ax.set_title(f"跡は{int(t[n].sum())}本から{int(k[n].sum())}本に、付けた動物は{int((t[n] > 0).sum())}匹から{int((k[n] > 0).sum())}匹に"); save(fig, f"a{NO}_night_map.png", SRC + f"。{n + 1}晩め（跡3本・動物2匹のうち1本・1匹が残り、印が重ならないはじめの晩）。曲がり方25度。一晩に均して歩く場", y=-.13)

    # 図2：動物の数と跡の本数
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.9), sharey=True)
    for ax, i, p in zip(axs, (0, 2), (50, 25)):
        for x, t in enumerate(TURNS):
            v, h = res[t][EVEN][i]; ax.bar(x, v, .55, color=COL[t]); ax.errorbar(x, v, h, color=INK, capsize=4, lw=1.2); ax.text(x, v + h + 1.2, f"{t1(v)}%", ha="center", fontsize=12)
        ax.axhline(p, color=INK, ls=":", lw=1.6); ax.set_xticks(range(3)); ax.set_xticklabels([NAMES[t].replace("（", "\n（") for t in TURNS]); ax.set_ylim(0, 80); ax.set_title(f"後ろ{'半分' if p == 50 else '4分の1'}の跡だけが残る")
        ax.legend([plt.Line2D([], [], color=INK, ls=":")], [f"跡の本数（式で{p}%）"], frameon=False, loc="upper left")
    axs[0].set_ylabel("線に跡を付けた動物の数（全部残る時の%）"); fig.tight_layout(); save(fig, f"a{NO}_left_animals.png", SRC + "。20,000晩ずつ。どの動物も一晩に均して歩く場")

    # 図3：いつ歩くか
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.6), sharey=True); ks = (EVEN, DUSK, DAWN, ANY, FAST)
    for ax, i, p in zip(axs, (0, 2), (50, 25)):
        for j, t in enumerate(TURNS):
            for y, k in enumerate(ks): v = res[t][k][i][0]; ax.barh(y + (j - 1) * .27, v, .25, color=COL[t], label=NAMES[t] if y == 0 else None); ax.text(v + 1, y + (j - 1) * .27, t1(v), va="center", fontsize=10, bbox=dict(fc="white", ec="none", pad=.6))
        ax.axvline(p, color=INK, ls=":", lw=1.6, label="残った時間の割合"); ax.set_xlim(0, 100); ax.set_xlabel("跡を付けた動物の数（全部残る時の%）"); ax.set_title(f"後ろ{'半分' if p == 50 else '4分の1'}の跡だけが残る")
    axs[0].set_yticks(range(5)); axs[0].set_yticklabels([k.replace("、", "、\n").replace("に同じ", "に\n同じ").replace("で夜明け", "で\n夜明け") for k in ks]); axs[0].invert_yaxis(); fig.tight_layout(); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(.55, -.06)); save(fig, f"a{NO}_when.png", SRC + "。20,000晩ずつ。同じ速さ＝いちばん長い2,700mを一晩で歩く速さ", y=-.07)


if __name__ == "__main__":
    t0 = time.time(); main(); print("秒", round(time.time() - t0, 1), "（計算の時間", round(time.process_time(), 1), "）")
