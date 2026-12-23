"""3157 1ページに図は1枚までと決めると、20枚の図のうち離れる図は何ポイント増え、いちばん遠い図は説明の何ページ先になるのか（図の送り）

文を先に流す決まりに「1ページに図は1枚まで」の上限を付け、上限なしと同じ文書で比べる。
上限2枚、図を入れるまで文を止める決まりに付けた上限1枚、図の枚数や置き方を変えた場合も数える。場面で足す乱数はない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, in_order, flow, away, lag, blank_sum, mean_band, ratio_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, DOCS, FIGS, FIGS_MAX, LINES, PAGE, DATA, RES, BLUE, ORANGE, PURPLE, LIGHT, INK)

SRC = "出典：作成者が置いた架空の文書（乱数の種 3153）。"
REMAKE = (315301, 315302, 315303, 315304, 315305)      # 場を作り直すときの種
SETTINGS = (("1ページ30行", {}, {"page": 30}), ("1ページ50行", {}, {"page": 50}), ("文章300行", {"lines": 300}, {"lines": 300}), ("文章1,200行", {"lines": 1200}, {"lines": 1200}),
            ("高さ4〜12行", {"low": 4, "high": 12}, {}), ("高さ14〜26行", {"low": 14, "high": 26}, {}), ("高さ全部14行", {"low": 14, "high": 14}, {}), ("ちょうどは入れない", {}, {"exact": False}))


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}"


def times(t, k=100.0):
    """［値, 下, 上］を k 倍する（割合を%にするとき100）"""
    return [k * v for v in t]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def remake_range(main, rows, keys):
    """作り直し5通りの範囲と、主な値がその中に入るか"""
    out = {}
    for k in keys:
        v = [r[k] for r in rows]; out[k] = {"main": main[k], "min": min(v), "max": max(v), "inside": bool(min(v) <= main[k] <= max(v))}
    return out


def err(rows, key):
    """点や棒に付ける幅の線（下と上の長さ）"""
    return np.maximum(np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]]), 0)


def even_say(n, seed=FIELD_SEED):
    """文章を n 個の等しい区間に分け、1区間に1枚ずつ説明の行を置く"""
    u = np.random.default_rng([seed, 0]).random((DOCS, FIGS_MAX))[:, :n]
    return 1 + np.floor((np.arange(n) + u) * LINES / n).astype(np.int64)


def one_doc(say, high, stop=False, limit=99):
    """1本だけを順に流す作り。ページごとの並び（文の行の数か、図の番号と高さ）と、説明のページ・図のページを返す（見本図と照らし合わせに使う）"""
    pages, room, used, t, q, sp, fp = [[]], PAGE, 0, 0, 0, {}, {}
    while True:
        held = False
        if q < len(say) and say[q] <= t:
            if high[q] <= room and used < limit:
                pages[-1].append(("fig", q, int(high[q]))); fp[q] = len(pages); room -= high[q]; used += 1; q += 1
                continue
            held = True
        goal = (t if stop else LINES) if held else (say[q] if q < len(say) else LINES); d = min(room, goal - t)
        if d > 0:
            pages[-1].append(("text", t, int(d))); sp.update({i: len(pages) for i in range(len(say)) if t < say[i] <= t + d}); t += d; room -= d
        if t >= LINES and q >= len(say): break
        if held or room == 0: pages.append([]); room, used = PAGE, 0
    return pages, [sp[i] for i in range(len(say))], [fp[i] for i in range(len(say))]


def text_end_page(F, s, h, limit):
    """文章の最後の行のあるページ。600行目を説明の行とする高さ0の図を足して読む"""
    N = len(s); z = np.zeros((N, 1), np.int64)
    return flow(np.concatenate([s, z + LINES], 1), np.concatenate([h, z], 1), limit=limit)["say_page"][:, -1:]


def line(F, page=PAGE):
    g = lag(F); far = g.max(1)
    return {**flat("away_pct", times(mean_band(away(F).mean(1)))), **flat("farthest", mean_band(far)), **flat("mean_lag", mean_band(g.mean(1))),
            **flat("pages", mean_band(F["pages"])), **flat("blank_pct", times(ratio_band(*blank_sum(F, page)))), "farthest_median": int(q_inv(far, .5)), "farthest_p90": int(q_inv(far, .9)), "farthest_max": int(far.max())}


def pair(s, h, **pk):
    """上限なしと上限1枚を並べる"""
    A, C = flow(s, h, **pk), flow(s, h, limit=1, **pk); a, c = away(A).mean(1), away(C).mean(1)
    return {**flat("free_pct", times(mean_band(a))), **flat("cap1_pct", times(mean_band(c))), **flat("gain", times(mean_band(c - a))),
            **flat("free_far", mean_band(lag(A).max(1))), **flat("cap1_far", mean_band(lag(C).max(1)))}


def main():
    out = {"field_check": check_field()}; S, H = make_field(); s, h = in_order(S, H)
    rules = (("先に流す・上限なし", {}), ("先に流す・上限2枚", {"limit": 2}), ("先に流す・上限1枚", {"limit": 1}), ("止める・上限なし", {"stop": True}), ("止める・上限1枚", {"stop": True, "limit": 1}))
    R = {k: flow(s, h, **kw) for k, kw in rules}; table = [{"rule": k, **line(F)} for k, F in R.items()]
    A, C, D = R["先に流す・上限なし"], R["先に流す・上限1枚"], R["先に流す・上限2枚"]; a, c = away(A).mean(1), away(C).mean(1)
    E, G = away(R["止める・上限なし"]).mean(1), away(R["止める・上限1枚"]).mean(1)
    # ---- 主な値 ----
    main_ = pair(s, h); after = (C["fig_page"] > text_end_page(C, s, h, 1)).sum(1)
    out["main"] = {**main_, "cap2_gain": times(mean_band(away(D).mean(1) - a)), "stop_cap1_gain": times(mean_band(G - E)), "after_text_figs": mean_band(after),
                   "formula_pct": float(100 * h.mean() / PAGE), "docs_away_more_same_fewer_pct": [float(100 * x.mean()) for x in (c > a, c == a, c < a)],
                   "docs_farther_same_nearer_pct": [float(100 * x.mean()) for x in (lag(C).max(1) > lag(A).max(1), lag(C).max(1) == lag(A).max(1), lag(C).max(1) < lag(A).max(1))]}
    out["rules"] = table
    spread = [{"pages_ahead": i, "free_docs_pct": float(100 * (lag(A).max(1) == i).mean()), "cap1_docs_pct": float(100 * (lag(C).max(1) == i).mean())} for i in range(int(lag(C).max()) + 1)]
    # ---- 枚数・置き方 ----
    rob = [{"setting": "主な場（20枚）", **main_}]
    for n in (10, 30):
        s1, h1 = in_order(S, H, n); r = {"setting": "%d枚" % n, **pair(s1, h1)}; rob.append(r); K = flow(s1, h1, limit=1)
        out["figs_%d" % n] = {"cap1": line(K), "stop_cap1": line(flow(s1, h1, stop=True, limit=1)), "after_text_figs": mean_band((K["fig_page"] > text_end_page(K, s1, h1, 1)).sum(1)),
                              "cap2_gain": times(mean_band(away(flow(s1, h1, limit=2)).mean(1) - away(flow(s1, h1)).mean(1)))}
    rob += [{"setting": "1区間に1枚ずつ", **pair(even_say(FIGS), H[:, :FIGS])}, {"setting": "30枚を1区間に1枚ずつ", **pair(even_say(FIGS_MAX), H)}]
    out["even_rules"] = [{"figs": n, "rule": k, **line(flow(even_say(n), H[:, :n], **kw))} for n in (FIGS, FIGS_MAX) for k, kw in rules]
    for nm, fk, pk in SETTINGS: rob.append({"setting": nm, **pair(*in_order(*make_field(**fk)), **pk)})
    remake = [{"seed": k, **pair(*in_order(*make_field(k)))} for k in REMAKE]
    # ---- 別の作り（1本ずつ流す）との照らし合わせ ----
    bad = 0
    for i in range(300):
        for (k, kw) in rules:
            p, x, y = one_doc(s[i], h[i], **kw); bad += not (len(p) == R[k]["pages"][i] and x == R[k]["say_page"][i].tolist() and y == R[k]["fig_page"][i].tolist())
    out["recheck"] = {"docs": 300, "rules": len(rules), "mismatch": bad, "most_figs_on_a_page_cap1": int(max(np.bincount(row).max() for row in C["fig_page"]))}
    out.update(spread=spread, robust=rob, remake=remake, remake_range=remake_range(main_, remake, ("free_pct", "cap1_pct", "gain", "free_far", "cap1_far")))
    with open(RES / "a3157_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    write_csv(RES / "rules.csv", table); write_csv(RES / "robust.csv", rob); write_csv(RES / "remake.csv", remake); write_csv(DATA / "farthest_spread.csv", spread)

    # ---- 図1：1本目の文書の見本 ----
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.6)); first, last = 3, 16
    for ax, kw, col, tt in ((axes[0], {}, BLUE, "上限なし"), (axes[1], {"limit": 1}, PURPLE, "1ページに図は1枚まで")):
        P, x, y = one_doc(s[0], h[0], **kw); spot, box = {}, {}
        for p, blocks in enumerate(P, 1):
            at = 0
            for b in blocks:
                if b[0] == "fig": box[b[1]] = (p, at, b[2])
                else: spot.update({i: (p, at + int(s[0, i]) - b[1]) for i in range(FIGS) if b[1] < s[0, i] <= b[1] + b[2]})
                if first <= p <= last:
                    ax.add_patch(plt.Rectangle((p - .42, at), .84, b[2], fc=LIGHT if b[0] == "text" else col, ec="none" if b[0] == "text" else "white", lw=1.2))
                    if b[0] == "fig": ax.text(p, at + b[2] / 2, "図%d" % (b[1] + 1), ha="center", va="center", color="white", fontsize=8.5)
                at += b[2]
            if first <= p <= last: ax.add_patch(plt.Rectangle((p - .42, 0), .84, PAGE, fill=False, ec=INK, lw=.8))
        for i in range(FIGS):
            (p, u), (q, v, k) = spot[i], box[i]
            if first <= p <= last: ax.plot([p - .42, p + .42], [u, u], color=INK, lw=1.3); near = any(j < i and spot[j][0] == p and u - spot[j][1] < 4 for j in range(i)); ax.text(p + (.16 if near else .40), u + (.5 if u < 4 else -.5), str(i + 1), ha="right", va="top" if u < 4 else "bottom", fontsize=7.5, color="white" if u < 4 else INK)
        ax.set_xlim(first - .55, last + .55); ax.set_ylim(PAGE + .5, -.5); ax.set_xticks(range(first, last + 1)); ax.set_yticks([]); ax.tick_params(length=0)
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.set_title(tt, fontsize=12, loc="left")
    axes[1].set_xlabel("ページ（濃い箱が図、薄い所が文。横線と小さい数字は、その番号の図の説明の行）", fontsize=10)
    fig.suptitle("上限を付けると待つ図がたまり、説明から遠くなる（1本目の文書）", fontsize=13, y=.99); fig.tight_layout()
    save(fig, "a3157_sample_pages.png", SRC + "文を先に流す決まり、20枚の図の文書の%d〜%dページ" % (first, last))

    # ---- 図2：決まりごとの、離れる図・いちばん遠い図・空き ----
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.6), sharey=True); look = ((BLUE, ""), (PURPLE, "///"), (PURPLE, ""), (ORANGE, ""), (ORANGE, "///")); t = np.arange(5)[::-1]
    for ax, key, top, nm, nd, un in ((axes[0], "away_pct", 98, "離れる図の割合（%）", 1, "%"), (axes[1], "farthest", 4.7, "いちばん遠い図（何ページ先か、平均）", 2, ""), (axes[2], "blank_pct", 18.5, "ページの空き（%）", 1, "%")):
        for i, (r, (col, ha)) in enumerate(zip(table, look)):
            ax.barh(t[i], r[key], height=.62, color="white" if ha else col, edgecolor=col, hatch=ha, lw=1.4); ax.text(r[key + "_hi"] + top * .015, t[i], show(r[key], nd) + un, va="center", fontsize=10)
        ax.errorbar([r[key] for r in table], t, xerr=err(table, key), fmt="none", ecolor=INK, elinewidth=1); ax.set_xlim(0, top); ax.set_xlabel(nm, fontsize=10)
    axes[0].set_yticks(t); axes[0].set_yticklabels([r["rule"] for r in table]); fig.suptitle("この場の置き方では、上限1枚は、先に流すと遠くなり、止めるとページが空く", fontsize=13, y=1.0); fig.tight_layout()
    save(fig, "a3157_rules.png", SRC + "20枚の図の文書20,000本。空きは最後のページを除く。細い線は値の幅（±1.96×標準誤差）")

    # ---- 図3：枚数と置き方 ----
    order = ["10枚", "主な場（20枚）", "30枚", "1区間に1枚ずつ", "30枚を1区間に1枚ずつ"] + [x[0] for x in SETTINGS if x[0] != "高さ全部14行"]; by = {r["setting"]: r for r in rob}; q = [by[k] for k in order]; t = np.arange(len(q))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
    for ax, u, v, top, nm, nd in ((axes[0], "free_pct", "cap1_pct", 104, "離れる図の割合（%）", 1), (axes[1], "free_far", "cap1_far", 10.4, "いちばん遠い図（何ページ先か、平均）", 2)):
        for i, r in zip(t, q): ax.plot([r[u], r[v]], [i, i], color=INK, lw=.8, zorder=1); ax.text(r[v] + top * .018, i, show(r[v], nd), va="center", fontsize=9); ax.text(r[u] - top * .018, i, show(r[u], nd), va="center", ha="right", fontsize=9)
        ax.scatter([r[u] for r in q], t, color=BLUE, s=46, zorder=2, label="上限なし"); ax.scatter([r[v] for r in q], t, color=PURPLE, s=46, marker="s", zorder=2, label="1ページに1枚まで"); ax.set_xlim(0, top); ax.set_xlabel(nm)
    axes[0].set_yticks(t); axes[0].set_yticklabels(order); axes[0].legend(frameon=False, fontsize=10, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    fig.suptitle("上限1枚の効き方は、図の混み方と散らばり方で大きく変わる", fontsize=13, y=1.02); fig.tight_layout()
    save(fig, "a3157_settings.png", SRC + "文を先に流す決まり。書いていない所は20枚・1ページ40行・文章600行・高さ8〜20行。1通り20,000本")


if __name__ == "__main__":
    main()
