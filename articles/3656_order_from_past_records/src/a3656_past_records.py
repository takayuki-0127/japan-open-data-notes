"""3656 前に見つかった場所の記録が10回分・100回分のとき、その記録で決めた順は、本当のありそうな順より何分ずつ遅いのか？（なくし物の探し方）

記録は、本当のありそうな割合のとおりに引いた「前に見つかった部屋」。回数の多い部屋から順に見る（同じ回数なら番号の小さい部屋が先）。
本当のありそうな順・端から順と、同じ回どうしで比べる。
"""
import json
from common import *

ART = 3656
SRC = "出典：作成者が置いた架空の20部屋と記録（乱数の種 3645・3656）"
RECORDS = (1, 3, 10, 30, 100, 300, 1000)


class Field:
    """共通の場と、置き方を1つだけ変えた場"""
    def __init__(self, kind="base", seed=FIELD_SEED):
        self.redo = 0 if seed == FIELD_SEED else seed % 100 + 100
        self.cols, self.rows = {"row": (20, 1), "rooms40": (8, 5)}.get(kind, (COLS, ROWS))
        self.n = self.cols * self.rows; self.find = .5 if kind == "find50" else FIND
        self.p, self.room, self.v = draw_field(seed, rooms=self.n, sd={"flat": .5, "steep": 1.5}.get(kind, SD))
        self.walk = walk_seconds(self.cols, self.rows)
        if kind == "cluster":          # でたらめに選んだ1部屋から近い順に、大きい割合を置く
            c = np.random.default_rng([seed, 3]).integers(self.n, size=RUNS); near = np.argsort(self.walk[c], 1, kind="stable")
            q = np.empty_like(self.p); np.put_along_axis(q, near, np.sort(self.p, 1)[:, ::-1], 1); self.p = q
            self.room = pick_room(q, np.random.default_rng([seed, 1]).random(RUNS))
        self.likely = likely_order(self.p); self.k = found_try(self.v, self.find)

    def rng(self, i=0):
        return np.random.default_rng([ART, i] if not self.redo else [ART, self.redo, i])


KINDS = {"flat": "弱い偏り", "steep": "強い偏り", "cluster": "近くに集まる", "find50": "1回で5割", "row": "1列", "rooms40": "40部屋"}
REMAKE = [364501, 364502, 364503, 364504, 364505]


def m(x):
    """秒の列を分にして、平均と幅"""
    return mean_band(np.asarray(x) / 60)


def pc(x):
    return mean_band(np.asarray(x, float) * 100)


def dist(x):
    x = np.asarray(x) / 60
    return {"median": float(q_inv(x, .5)), "p90": float(q_inv(x, .9)), "max": float(x.max())}


def field_result():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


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


def lap_walk(f, order):
    """1回りの中で部屋から部屋へ歩く時間（分）の平均"""
    return float(f.walk[order[:, :-1], order[:, 1:]].sum(1).mean() / 60)


def scene(f, records):
    g = f.rng(); edge = edge_order(RUNS, f.n); go = lambda q: cycle_time(q, f.room, f.k, f.walk); calc = lambda q: cycle_mean(q, f.p, f.walk, find=f.find) / 60
    true, e = go(f.likely), go(edge); ct, ce = calc(f.likely), calc(edge); T, X = {}, {}
    o = {"true": m(true), "edge": m(e), "calc_true": float(ct.mean()), "calc_edge": float(ce.mean()), "edge_minus_true": m(e - true), "lap_walk_true": lap_walk(f, f.likely), "lap_walk_edge": lap_walk(f, edge)}
    c = np.zeros((RUNS, f.n), np.int64); cum = np.cumsum(f.p, 1)
    for i in range(1, records[-1] + 1):
        r = np.minimum((cum <= g.random(RUNS)[:, None]).sum(1), f.n - 1); c[np.arange(RUNS), r] += 1
        if i in records:
            q = likely_order(c); T[i] = go(q); cq = calc(q); X[i] = cq
            o[str(i)] = {"minutes": m(T[i]), "late": m(T[i] - true), "calc_late": float((cq - ct).mean()), "edge_minus_record": m(e - T[i]), "calc_edge_minus_record": float((ce - cq).mean()), "calc_slower_than_edge_pct": pc(cq > ce + 1e-9),
                         "earlier_than_true_pct": pc(T[i] < true), "same_as_true_pct": pc(T[i] == true), "calc_faster_than_true_pct": pc(cq < ct - 1e-9), "top_right_pct": pc(q[:, 0] == f.likely[:, 0]), "rooms_in_record": mean_band((c > 0).sum(1)),
                         "lap_walk": lap_walk(f, q), "calc_late_p10_p50_p90": [float(q_inv(cq - ct, z)) for z in (.1, .5, .9)], **dist(T[i])}
    o["ten_minus_hundred"] = m(T[10] - T[100]); o["calc_ten_minus_hundred"] = float((X[10] - X[100]).mean()); return o, X, ct, ce


def by_hand(f, c_run, records):
    """別の作り：記録を1回ずつ数え、部屋を1つずつたどる（乱数は同じ）"""
    g = f.rng(); U = np.array([g.random(RUNS)[:c_run] for _ in range(records)]); out = []
    for c in range(c_run):
        cnt = [0] * f.n
        for i in range(records):
            s, r = 0., 0
            for r in range(f.n):
                s += f.p[c, r]
                if s > U[i, c]: break
            cnt[r] += 1
        order = sorted(range(f.n), key=lambda q: (-cnt[q], q)); t = here = j = i = 0
        while True:
            r = order[i % f.n]; i += 1; t += int(f.walk[here, r]) + LOOK_S; here = r
            if r == f.room[c]:
                if f.v[c, j] < f.find: break
                j += 1
        out.append(t)
    return np.array(out)


def main():
    f = Field(); out = {"field_check": field_result()}; o, X, ct, ce = scene(f, RECORDS); out["main"] = o
    g = f.rng(); c = np.zeros((RUNS, f.n), np.int64); cum = np.cumsum(f.p, 1)
    for _ in range(10): c[np.arange(RUNS), np.minimum((cum <= g.random(RUNS)[:, None]).sum(1), f.n - 1)] += 1
    out["by_hand_first_500_equal"] = bool((by_hand(f, 500, 10) == cycle_time(likely_order(c), f.room, f.k, f.walk)[:500]).all())
    out["remake"] = {str(s): scene(Field(seed=s), (10, 100))[0] for s in REMAKE}; out["kinds"] = {k: scene(Field(k), (10, 100))[0] for k in KINDS}
    write_json(out)
    H = ["records", "minutes", "minutes_low", "minutes_high", "late", "late_low", "late_high", "calc_late", "edge_minus_record", "edge_minus_record_low", "edge_minus_record_high", "calc_slower_than_edge_pct", "top_right_pct", "rooms_in_record", "lap_walk"]
    row = lambda i, d: [i, *d["minutes"], *d["late"], d["calc_late"], *d["edge_minus_record"], d["calc_slower_than_edge_pct"][0], d["top_right_pct"][0], d["rooms_in_record"][0], d["lap_walk"]]
    write_csv(DATA / "by_records.csv", H, [row(i, o[str(i)]) for i in RECORDS]); write_csv(RES / "settings.csv", ["changed", "value"] + H, [[n, k] + row(i, z[str(i)]) for n in ("remake", "kinds") for k, z in out[n].items() for i in (10, 100)])
    bins = np.arange(-20, 10.1, 1); h = {i: 100 * np.histogram(np.clip(X[i] - ce, -20, 9.99), bins)[0] / RUNS for i in (10, 100)}
    write_csv(DATA / "record_minus_edge.csv", ["from_minutes", "to_minutes", "records10_pct", "records100_pct"], [[float(a), float(b), float(p), float(q)] for a, b, p, q in zip(bins[:-1], bins[1:], h[10], h[100])])

    # ---- 図1：記録の数 ----
    fig, ax = plt.subplots(figsize=(8, 4.4)); show(ax, RECORDS, [o[str(i)]["minutes"] for i in RECORDS], ORANGE, marker="o", ms=7, lw=1.8, label="記録で決めた順"); ax.axhline(o["true"][0], color=BLUE, lw=1.8, label="本当のありそうな順"); ax.axhline(o["edge"][0], color=GREEN, lw=1.8, label="端から順（記録を使わない）")
    for i in (10, 100): ax.text(i * 1.08, o[str(i)]["minutes"][2] + .4, f"＋{round_half_up(o[str(i)]['late'][0], 2):.2f}分", fontsize=10)
    ax.set_xscale("log"); ax.set_xticks(RECORDS); ax.set_xticklabels([f"{i:,}" for i in RECORDS]); ax.minorticks_off(); ax.set_ylim(33, 42.5); ax.set_xlabel("記録の数（回分。目盛りは10倍ごとに同じ幅）"); ax.set_ylabel("見つかるまでの平均（分。軸は33分から）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right", bbox_to_anchor=(1, .84)); ax.set_title("記録が増えるほど、本当のありそうな順に近づく"); save(fig, "a3656_by_records.png", SRC + "。縦の線は幅、数字は本当の順との差")

    # ---- 図2：端から順より遅い順になった回 ----
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, i in zip(axes, (10, 100)):
        mid = (bins[:-1] + bins[1:]) / 2; ax.bar(mid, h[i], width=.9, color=[LIGHT if z < 0 else ORANGE for z in mid]); ax.axvline(0, color=INK, lw=1); ax.set_title(f"記録{i}回分", fontsize=12); ax.set_xlabel("記録で決めた順 − 端から順（計算の平均、分）")
        ax.text(.97, .9, f"端から順より\n遅い順：{round_half_up(o[str(i)]['calc_slower_than_edge_pct'][0], 1)}%", transform=ax.transAxes, ha="right", fontsize=9.5)
    from matplotlib.patches import Patch
    axes[0].legend(handles=[Patch(color=LIGHT, label="端から順より早い"), Patch(color=ORANGE, label="端から順より遅い")], frameon=False, fontsize=9.5, loc="upper left"); axes[0].set_ylabel("回の割合（%）"); fig.tight_layout(w_pad=2)
    save(fig, "a3656_against_edge.png", SRC + "。両端の棒は、その先も含む")

    # ---- 図3：置き方を変える ----
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True); names = ["主な場"] + list(KINDS.values()); Z = [o] + list(out["kinds"].values()); yy = np.arange(len(Z))
    for j, i in enumerate((10, 100)):
        for ax, key in zip(axes, ("late", "edge_minus_record")):
            b = np.array([z[str(i)][key] for z in Z]); ax.barh(yy + (j - .5) * .36, b[:, 0], height=.34, color=ORANGE if i == 10 else "white", edgecolor=ORANGE, hatch=None if i == 10 else "///", xerr=[b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]], ecolor=INK, capsize=2, label=f"記録{i}回分")
    for ax in axes: ax.axvline(0, color=INK, lw=.8)
    axes[0].set_yticks(yy); axes[0].set_yticklabels(names); axes[0].invert_yaxis(); axes[0].set_title("本当の順より何分遅いか", fontsize=12); axes[1].set_title("端から順より何分早いか", fontsize=12); axes[0].set_xlabel("分"); axes[1].set_xlabel("分（0より左なら、端から順のほうが早い）"); axes[0].legend(frameon=False, fontsize=9.5, loc="center right", bbox_to_anchor=(1, .33))
    fig.tight_layout(w_pad=2); save(fig, "a3656_settings.png", SRC + "。黒い線は幅")


if __name__ == "__main__":
    main()
