"""4097 量が2倍の大きい杯2つと小さい杯3つへ、2回くり返して注ぐと、大きい杯と小さい杯の濃さの比は、
並べる順を変えるといくつからいくつまで動くのか？（注ぎ分けの濃さ）

比＝大きい杯の濃さの平均÷小さい杯の濃さの平均。大きい杯は1回の量も2倍。10通りの並べ方を全部試す。
ぶれなしの値は式で出る。ぶれ1割を入れた値を20,000回ずつ数える。
"""
import csv, itertools, json
from common import *

NO = 4097
SRC = "出典：作成者が置いた架空のデータ（記事4097）。急須400ml、杯5つ、出終わりの濃さは出始めの2.33倍"
R, T = repeat_order, turn_order


def orders(big=2):
    return [tuple(int(i in s) for i in range(5)) for s in itertools.combinations(range(5), big)]


def label(p):
    return "".join("大" if x else "小" for x in p)


P = orders(); NAMES = [label(p) for p in P]


def ratio(z, order, perm, times=2.0, **kw):
    """大きい杯÷小さい杯の濃さの比と、5杯の濃さの開き（回ごと）"""
    w = np.where(np.asarray(perm, bool), times, 1.0); b = np.asarray(perm, bool)
    a, c = pour(z, order, share=w / w.sum(), **kw); d = c / a
    return d[:, b].mean(1) / d[:, ~b].mean(1), d.max(1) / d.min(1)


def table(z, order, perms=P, which=0, **kw):
    return np.stack([ratio(z, order, p, **kw)[which] for p in perms], 1)


def plain_row(order, perms=P, **kw):
    return [float(v) for v in table(NO_ERR, order, perms, err=0.0, **kw)[0]]


def ends(row, names=NAMES):
    if not np.isfinite(row).all():   # 1滴も入らない杯が出た回があるときは、平均を出さない
        return {"low": "", "low_order": "", "high": "", "high_order": ""}
    i, j = int(np.argmin(row)), int(np.argmax(row))
    flat = max(row) - min(row) < 1e-9
    return {"low": row[i], "low_order": "どれも同じ" if flat else names[i], "high": row[j], "high_order": "どれも同じ" if flat else names[j]}


def drops(z, order, perm, shape, err, n=20000):
    """別の作り：0.02mlの滴に分け、1滴ずつ、いま注いでいる杯に足す"""
    w = [2.0 if x else 1.0 for x in perm]; total = sum(w); k = len(order) // 5
    amt, col = [0.0] * 5, [0.0] * 5; j = 0
    left = w[order[0]] / total / k * max(1 + err * z[0], 0)
    ds = dark((np.arange(n) + 0.5) / n, shape)
    for i in range(n):
        while left <= 0 and j < len(order) - 1:
            j += 1; left += w[order[j]] / total / k * max(1 + err * z[j], 0)
        amt[order[j]] += 1 / n; col[order[j]] += ds[i] / n; left -= 1 / n
    d = [c / a for a, c in zip(amt, col)]
    m = lambda s: sum(d[i] for i in range(5) if perm[i] == s) / sum(1 for x in perm if x == s)
    return m(1) / m(0)


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    z = draw(np.random.default_rng([NO, 1]))
    x = table(z, R(2)); mean = x.mean(0); hw = half_width(x)
    remake = np.array([table(draw(np.random.default_rng([NO * 100 + q, 1])), R(2)).mean(0) for q in range(1, 6)])
    rng = np.random.default_rng([NO, 2]); big = np.concatenate([table(draw(rng), R(2)) for _ in range(10)])
    pl = {s: plain_row(R(2), shape=s) for s in SHAPES}
    er = {s: [float(v) for v in table(z, R(2), shape=s).mean(0)] for s in SHAPES}
    g2 = table(z, R(2), which=1).mean(0); gt = table(z, T(2), which=1).mean(0)
    out["orders"] = [{"order": NAMES[i], "plain_line": pl["line"][i], "err10_line": float(mean[i]), "half_width": float(hw[i]),
                      "remake_low": float(remake[:, i].min()), "remake_high": float(remake[:, i].max()),
                      "outside_remake": bool(mean[i] < remake[:, i].min() or mean[i] > remake[:, i].max()),
                      "runs200k": float(big[:, i].mean()), "runs200k_half_width": float(half_width(big[:, i])),
                      "run_q10": float(np.quantile(x[:, i], .1)), "run_q90": float(np.quantile(x[:, i], .9)),
                      "big_darker_pct": float((x[:, i] > 1).mean() * 100),
                      "plain_late": pl["late"][i], "plain_early": pl["early"][i], "err10_late": er["late"][i], "err10_early": er["early"][i],
                      "cup_gap_repeat2": float(g2[i]), "cup_gap_turn2": float(gt[i])} for i in range(10)]
    # 注ぎ方と形
    ways = [("くり返し1回", R(1)), ("くり返し2回", R(2)), ("くり返し4回", R(4)), ("折り返し2回", T(2))]
    out["ways"] = [{"way": n, "shape": SHAPE_NAMES[s], "plain": ends(plain_row(o, shape=s)),
                    "err10": ends([float(v) for v in table(z, o, shape=s).mean(0)])} for n, o in ways for s in SHAPES]
    out["repeat1_empty_cup_runs"] = {NAMES[i]: int((pour(z, R(1), share=np.where(np.array(p) == 1, 2, 1) / 7)[0].min(1) <= 0).sum()) for i, p in enumerate(P)}
    # 逆の例：折り返し2回の、両端の並べ方
    a, b = P.index((1, 1, 0, 0, 0)), P.index((0, 0, 0, 1, 1)); rev = []
    for s, bend in [("line", BEND)] + [(s, v) for s in ("late", "early") for v in (1.1, 2.2, 4.4)]:
        t = table(z, T(2), shape=s, bend=bend); h = half_width(t); f = plain_row(T(2), shape=s, bend=bend)
        rev.append({"shape": SHAPE_NAMES[s], "bend": 0 if s == "line" else bend, "big_first_plain": f[a], "small_first_plain": f[b],
                    "big_first_err10": float(t[:, a].mean()), "big_first_hw": float(h[a]), "small_first_err10": float(t[:, b].mean()), "small_first_hw": float(h[b]),
                    "big_first_big_darker_pct": float((t[:, a] > 1).mean() * 100), "small_first_big_darker_pct": float((t[:, b] > 1).mean() * 100)})
    out["turn2_reverse"] = rev
    # 決まりを1つ変える（くり返し2回）
    rob = []
    for n, kw in [("主な場", {}), ("ぶれ2割", dict(err=.2)), ("終わりを見込みの量で止める", dict(end="stop")), ("残りを見て分ける", dict(end="watch")),
                  ("出始め0.8・出終わり1.2", dict(low=.8, high=1.2)), ("出始め0.4・出終わり1.6", dict(low=.4, high=1.6)),
                  ("大きい杯の量が1.5倍", dict(times=1.5)), ("大きい杯の量が3倍", dict(times=3.0))]:
        rob.append({"variant": n, "err": ends([float(v) for v in table(z, R(2), **kw).mean(0)]),
                    "plain": ends(plain_row(R(2), **{k: v for k, v in kw.items() if k in ("low", "high", "times")}))})
    P3 = orders(3); N3 = [label(p) for p in P3]
    out["robust"] = rob
    out["three_big_two_small"] = [{"way": n, "shape": SHAPE_NAMES[s], "plain": ends(plain_row(o, P3, shape=s), N3),
                                   "err10": ends([float(v) for v in table(z, o, P3, shape=s).mean(0)], N3)}
                                  for n, o in (("くり返し2回", R(2)), ("折り返し2回", T(2))) for s in SHAPES]
    dif = [abs(drops(z[i], o, p, s, .1) - float(ratio(z[i:i + 1], o, p, shape=s)[0][0]))
           for i, p in enumerate(P[:4] + P[-2:]) for o in (R(2), T(2)) for s in SHAPES]
    out["drop_by_drop_check"] = {"cases": len(dif), "max_abs_difference": max(dif)}
    (RES / "a4097_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    keys = list(out["orders"][0]); write_csv(RES / "orders.csv", keys, [[r[k] for k in keys] for r in out["orders"]])
    write_csv(RES / "ways.csv", ["way", "shape", "plain_low", "plain_low_order", "plain_high", "plain_high_order", "err10_low", "err10_low_order", "err10_high", "err10_high_order"],
              [[r["way"], r["shape"], *r["plain"].values(), *r["err10"].values()] for r in out["ways"]])
    write_csv(DATA / "ratio_by_run.csv", ["run"] + NAMES, [[i + 1] + ["%.6f" % v for v in x[i]] for i in range(2000)])

    # 図1：10通りの並べ方と比
    idx = np.argsort(mean, kind="stable"); fig, ax = plt.subplots(1, 2, figsize=(10.5, 5.4), gridspec_kw={"width_ratios": [1, 1.7]}, sharey=True)
    for y, i in enumerate(idx):
        pos = 0.0
        for v in P[i]:
            ax[0].barh(y, 1.84 if v else .84, left=pos, height=.62, color=BLUE if v else LIGHT); pos += 2 if v else 1
        q = np.quantile(x[:, i], (.1, .9)); ax[1].plot(q, [y, y], color=GRAY, lw=5, solid_capstyle="butt", alpha=.6)
        ax[1].plot(mean[i], y, "o", color=BLUE, ms=8); ax[1].text(max(q) + .008, y, "%.3f" % round_half_up(mean[i], 3), va="center", fontsize=10, zorder=5, bbox=dict(fc="white", ec="none", pad=.8))
    ax[0].set_yticks(range(10)); ax[0].set_yticklabels([NAMES[i] for i in idx]); ax[0].set_xticks([]); ax[0].spines["bottom"].set_visible(False)
    ax[0].set_title("注ぐ順（左から）", fontsize=11); ax[0].set_ylim(9.6, -.6)
    ax[0].legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, LIGHT)], ["大きい杯（114ml）", "小さい杯（57ml）"], loc="upper center", bbox_to_anchor=(.5, -.01), ncol=2, frameon=False, fontsize=9)
    ax[1].axvline(1, color=INK, lw=1, ls=":"); ax[1].set_xlabel("大きい杯の濃さ÷小さい杯の濃さ（点：平均、灰色：回の10%点〜90%点）"); ax[1].set_xlim(.78, 1.32)
    fig.suptitle("並べる順だけで、比は約0.8から約1.2まで動く（まっすぐな形・くり返し2回・ぶれ1割）", fontsize=13)
    fig.tight_layout(); save(fig, "a4097_orders.png", SRC)
    # 図2：折り返し2回で向きが逆になる
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); rows = [r for r in rev if r["bend"] in (0, 2.2)]; k = np.arange(3)
    for off, key, col, lab in ((-.12, "big_first", PURPLE, "大大小小小（大きい杯が先）"), (.12, "small_first", ORANGE, "小小小大大（大きい杯が後）")):
        v = [r[key + "_err10"] for r in rows]; ax.plot(k + off, v, "o", color=col, ms=10, label=lab)
        for i, u in enumerate(v): ax.text(k[i] + off + (.05 if off > 0 else -.05), u, "%.2f" % round_half_up(u, 2), ha="left" if off > 0 else "right", va="center", zorder=5, bbox=dict(fc="white", ec="none", pad=.8))
    ax.axhline(1, color=INK, lw=1, ls=":"); ax.set_xticks(k); ax.set_xticklabels([r["shape"] for r in rows]); ax.set_xlim(-.5, 2.5); ax.set_ylim(.84, 1.18)
    ax.set_ylabel("大きい杯の濃さ÷小さい杯の濃さ"); ax.legend(frameon=False, loc="upper right", fontsize=10)
    ax.set_title("折り返し2回では、濃くなる側が濃さの形で入れかわる（ぶれ1割）"); fig.tight_layout(); save(fig, "a4097_turn_reverse.png", SRC)
    # 図3：注ぎ方と形ごとの幅
    fig, ax = plt.subplots(figsize=(9, 5)); y = 0; yt = []; yl = []
    for n, _ in ways:
        for s in SHAPES:
            r = next(r for r in out["ways"] if r["way"] == n and r["shape"] == SHAPE_NAMES[s])["plain"]; col = ORANGE if n.startswith("折") else BLUE
            ax.plot([r["low"], r["high"]], [y, y], "-o", color=col, lw=4, ms=6)
            ax.text(r["high"] + .02, y, "どの並べ方でも1倍" if r["low_order"] == "どれも同じ" else "%.2f〜%.2f" % (round_half_up(r["low"], 2), round_half_up(r["high"], 2)), va="center", fontsize=9.5)
            yt.append(y); yl.append(n + "・" + SHAPE_NAMES[s]); y += 1
        y += .6
    ax.axvline(1, color=INK, lw=1, ls=":"); ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=10); ax.invert_yaxis(); ax.set_xlim(.6, 1.75)
    ax.set_xlabel("大きい杯の濃さ÷小さい杯の濃さ（10通りの並べ方のいちばん小さい値〜大きい値、ぶれなし）")
    ax.set_title("同じ順のくり返しは、細かく分けるほど並べる順で動く幅が狭い"); fig.tight_layout(); save(fig, "a4097_ways.png", SRC)


if __name__ == "__main__":
    main()
