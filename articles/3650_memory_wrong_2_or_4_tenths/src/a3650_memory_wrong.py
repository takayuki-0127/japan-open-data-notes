"""3650 覚えが2割・4割外れているとき、ありそうな順の得は端から順に比べて何分ずつか。外れる割合を知って探し方を変えると、どれだけ取り戻せるか（なくし物の探し方）

外れの回では、物は20部屋のどこかに同じ割合である。探す人は、その回が外れかどうかを知らない。
"""
import csv, json
from common import *

REMAKE = (364501, 364502, 364503, 364504, 364505)      # 場を作り直す5通りの種
KINDS = (("主な場", "base"), ("弱い偏り", "flat"), ("強い偏り", "steep"), ("ありそうな部屋が近くに集まる", "cluster"),
         ("1回で5割", "find50"), ("20部屋が1列", "row"), ("40部屋", "rooms40"))


class Field:
    """共通の場と、置き方を1つだけ変えた場。p＝ありそうな割合、room＝物のある部屋、v＝見つかるかを決める値"""
    def __init__(self, kind="base", seed=FIELD_SEED):
        self.seed, self.redo = seed, 0 if seed == FIELD_SEED else seed % 100 + 100
        self.cols, self.rows = {"row": (20, 1), "rooms40": (8, 5)}.get(kind, (COLS, ROWS)); self.n = self.cols * self.rows
        self.find = .5 if kind == "find50" else FIND; self.walk = walk_seconds(self.cols, self.rows)
        self.p, self.room, self.v = draw_field(seed, rooms=self.n, sd={"flat": .5, "steep": 1.5}.get(kind, SD))
        if kind == "cluster":          # でたらめに選んだ1部屋から近い順に、大きい割合を置く
            c = np.random.default_rng([seed, 3]).integers(self.n, size=RUNS); near = np.argsort(self.walk[c], 1, kind="stable")
            q = np.empty_like(self.p); np.put_along_axis(q, near, np.sort(self.p, 1)[:, ::-1], 1); self.p = q
            self.room = pick_room(q, np.random.default_rng([seed, 1]).random(RUNS))
        self.likely, self.edge = likely_order(self.p), edge_order(RUNS, self.n)

    def rng(self, art):
        """場面で引く乱数（作り直しでは別の並びを使う）"""
        return np.random.default_rng([art, 0] if not self.redo else [art, self.redo, 0])


def mins(x):
    """秒の列の平均と幅を、分で"""
    return mean_band(np.asarray(x) / 60)


def pc(x):
    """当てはまる回の割合と幅（%）"""
    return mean_band(np.asarray(x, float) * 100)


def span(rows, i=0):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    v = [r[i] if isinstance(r, (tuple, list)) else r for r in rows]; return [float(min(v)), float(max(v))]


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp); w.writerow(head)
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, (float, np.floating)) else x for x in r])


def finish(out, art):
    got = rounded(field_check()); out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    json.dump(out, open(RES / f"a{art}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("field_check", out["field_check"]["all_equal"])


WRONG = (0, .1, .2, .3, .4, .5, .6, .8, 1)      # 覚えが外れている割合
THINK = (0, .2, .4, .6)                         # 探す人が、これだけ外れると見込んだ割合


class Memory:
    """1つの場で、外れる割合を変えて数える"""
    def __init__(self, f):
        r = f.rng(3650); self.f, self.u = f, r.random(RUNS); self.other = np.minimum((r.random(RUNS) * f.n).astype(int), f.n - 1); self.k = found_try(f.v, f.find)

    def room(self, wrong):
        return np.where(self.u < wrong, self.other, self.f.room)

    def belief(self, think):
        """外れる割合を think と見込んだときの、部屋ごとの見込み"""
        return (1 - think) * self.f.p + think / self.f.n

    def fixed(self, wrong):
        """ありそうな順と端から順の時間（秒）"""
        return tuple(cycle_time(o, self.room(wrong), self.k, self.f.walk) for o in (self.f.likely, self.f.edge))

    def lower(self, wrong, think):
        """外れた分を下げる順の時間（秒）"""
        return lower_time(self.belief(think), self.room(wrong), self.k, self.f.walk, find=self.f.find)

    def formula(self, wrong):
        q = self.belief(wrong); return [float(cycle_mean(o, q, self.f.walk, find=self.f.find).mean() / 60) for o in (self.f.likely, self.f.edge)]


def short(m):
    """置き方を変えた場・作り直した場で出す値"""
    o = {}
    for w in (0, .2, .4):
        a, b = m.fixed(w); la, lb = m.formula(w); o[f"gain_{w}"] = mins(b - a); o[f"formula_gain_{w}"] = lb - la
        if w:
            o[f"believe_all-know_{w}"] = mins(m.lower(w, 0) - m.lower(w, w))
    return o


def one_by_one(m, i, wrong, think):
    """別の作り：外れた分を下げる順を、1回分ずつ、部屋の見込みの表を書きかえながらたどる（秒）"""
    f = m.f; b = [float(x) for x in m.belief(think)[i]]; target = int(m.other[i] if m.u[i] < wrong else f.room[i]); t = here = tries = 0
    while True:
        r = max(range(f.n), key=lambda j: (b[j], -j)); t += int(f.walk[here, r]) + LOOK_S; here = r; b[r] *= 1 - f.find
        if r == target:
            tries += 1
            if f.v[i, tries - 1] < f.find:
                return t


def main():
    m = Memory(Field()); out = {"by_wrong": {}, "lower": {}}; T = {}; rows = []
    for w in WRONG:
        a, b = m.fixed(w); la, lb = m.formula(w); o = {"likely": mins(a), "edge": mins(b), "gain": mins(b - a), "formula_likely": la, "formula_edge": lb, "formula_gain": lb - la, "likely_earlier_pct": pc(a < b), "same_pct": pc(a == b)}
        hit = m.u < w                                                         # 外れの回・当たりの回に分けた得
        if 0 < w < 1:
            o["gain_wrong_runs"], o["gain_right_runs"] = mins((b - a)[hit]), mins((b - a)[~hit])
        o["wrong_runs"] = int(hit.sum()); out["by_wrong"][str(w)] = o; rows.append([w * 100, *o["gain"], o["formula_gain"], *o["likely"], *o["edge"], o["likely_earlier_pct"][0]]); T[w] = (a, b)
    write_csv(DATA / "by_wrong.csv", ["wrong_pct", "gain_min", "gain_low", "gain_high", "gain_formula", "likely_min", "likely_low", "likely_high", "edge_min", "edge_low", "edge_high", "likely_earlier_pct"], rows)
    g0, g1 = out["by_wrong"]["0"]["formula_gain"], out["by_wrong"]["1"]["formula_gain"]; out["formula_gain_zero_at_pct"] = 100 * g0 / (g0 - g1)
    rows = []
    for w in (0, .2, .4, .6):
        x = {q: m.lower(w, q) for q in THINK}; out["lower"][str(w)] = {"mean": {str(q): mins(x[q]) for q in THINK}, "minus_right": {str(q): mins(x[q] - x[w]) for q in THINK if q != w},
            "edge-right": mins(T[w][1] - x[w]), "edge-believe_all": mins(T[w][1] - x[0]), "likely-right": mins(T[w][0] - x[w]), "likely-believe_all": mins(T[w][0] - x[0])}
        rows += [[w * 100, q * 100, *mins(x[q])] for q in THINK]
        if w == .4:
            out["one_by_one_equal"] = all(one_by_one(m, i, .4, .4) == x[.4][i] for i in range(1000))
    write_csv(DATA / "think_vs_true.csv", ["true_wrong_pct", "thought_wrong_pct", "minutes", "low", "high"], rows)
    out["kinds"] = {n: short(Memory(Field(k))) for n, k in KINDS}
    ms = [Memory(Field(seed=s)) for s in REMAKE]; re = [short(q) for q in ms]; out["remake"] = {k: span([r[k] for r in re]) for k in re[0]}
    # 作り直した場の、外れなしの3つの順の平均（分）
    fx = [q.fixed(0) for q in ms]; out["remake_minutes"] = {"likely": span([mins(a) for a, _ in fx]), "edge": span([mins(b) for _, b in fx]), "lower": span([mins(q.lower(0, 0)) for q in ms])}
    write_csv(RES / "cases.csv", ["case", *(f"{k}{b}" for k in ("gain_0", "gain_0.2", "gain_0.4", "believe_all-know_0.2", "believe_all-know_0.4") for b in ("", "_low", "_high"))],
              [[n, *(x for k in ("gain_0", "gain_0.2", "gain_0.4", "believe_all-know_0.2", "believe_all-know_0.4") for x in r[k])] for n, r in out["kinds"].items()])

    src = "出典：作成者が置いた架空のデータ（記事3650）。架空の20部屋、20,000回。"
    # 図1：外れる割合と、2つの順の時間
    x = np.array(WRONG) * 100; B = list(out["by_wrong"].values()); fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for k, c, n, mk in (("likely", BLUE, "ありそうな順", "o"), ("edge", GREEN, "端から順", "s")):
        ax.plot(x, [r[k][0] for r in B], mk + "-", color=c, lw=2, ms=6, label=n + "（数えた値）"); ax.plot(x, [r["formula_" + k] for r in B], ":", color=INK, lw=1.3, label="計算の値" if k == "edge" else None)
    for w in (0, .2, .4):
        r = out["by_wrong"][str(w)]; ax.plot([w * 100] * 2, [r["likely"][0], r["edge"][0]], color=GRAY, lw=1); ax.text(w * 100 + 1, (r["likely"][0] + r["edge"][0]) / 2 - .25 if w < .4 else r["likely"][0] - 1.2, f"{round_half_up(r['gain'][0], 2):.2f}分", fontsize=10)
    ax.set(xlim=(-3, 103), ylim=(30, 50), xlabel="覚えが外れている割合（%）", ylabel="見つかるまでの平均（分。30分から表示）"); ax.legend(frameon=False, loc="upper left")
    ax.set_title("覚えが外れるほど、ありそうな順の得は縮む"); save(fig, "a3650_gain_by_wrong.png", src + "間の数字は、端から順 − ありそうな順")
    # 図2：外れる割合の見込みがずれたときの延び
    fig, axs = plt.subplots(1, 4, figsize=(11, 4.2), sharey=True)
    for ax, w in zip(axs, (0, .2, .4, .6)):
        L = out["lower"][str(w)]; v = [L["mean"][str(q)] for q in THINK]
        for i, (q, r) in enumerate(zip(THINK, v)):
            ax.bar(i, r[0], .7, facecolor=PURPLE if q == w else "white", edgecolor=PURPLE, hatch=None if q == w else "///", lw=1.2); ax.text(i, 20, f"{round_half_up(r[0], 2):.2f}", ha="center", fontsize=9.5, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        ax.axhline(out["by_wrong"][str(w)]["edge"][0], color=GREEN, lw=1.8); ax.set_xticks(range(4), ["0", "2割", "4割", "6割"]); ax.set_ylim(0, 52)
        ax.set_title("外れない" if w == 0 else f"本当は{int(w * 10)}割外れる", fontsize=12); ax.set_xlabel("探す人の見込んだ割合", fontsize=10)
    axs[0].set_ylabel("見つかるまでの平均（分）"); fig.legend([plt.Rectangle((0, 0), 1, 1, color=PURPLE), plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=PURPLE, hatch="///"), plt.Line2D([], [], color=GREEN, lw=1.8)],
        ["外れた分を下げる順・見込みが本当と同じ", "外れた分を下げる順・見込みが本当と違う", "端から順"], frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.09), fontsize=10); fig.tight_layout()
    save(fig, "a3650_think_vs_true.png", src, y=-.1)
    # 図3：置き方を変えたときの得
    d = out["kinds"]; y = np.arange(len(d))[::-1]; fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.3), sharey=True)
    for ax, w in zip(axs, (.2, .4)):
        v = [r[f"gain_{w}"] for r in d.values()]; ax.barh(y, [r[0] for r in v], .6, color=[BLUE] + [GRAY] * (len(d) - 1)); ax.errorbar([r[0] for r in v], y, xerr=[[r[0] - r[1] for r in v], [r[2] - r[0] for r in v]], fmt="none", ecolor=INK, capsize=3, lw=1)
        for yy, r in zip(y, v):
            ax.text(r[2] + .25 if r[0] > 0 else r[1] - .25, yy, f"{round_half_up(r[0], 2):.2f}".replace("-", "−"), va="center", ha="left" if r[0] > 0 else "right", fontsize=9.5)
        ax.axvline(0, color=INK, lw=1); ax.set_xlim(-9, 9.5); ax.set_title(f"覚えが{int(w * 10)}割外れる", fontsize=12); ax.set_xlabel("端から順 − ありそうな順（分）\n← 端から順が早い　　ありそうな順が早い →", fontsize=10)
    axs[0].set_yticks(y, d.keys()); fig.tight_layout(); save(fig, "a3650_cases.png", src + "線は、平均の幅（±1.96×標準誤差）")
    finish(out, 3650)


if __name__ == "__main__":
    main()
