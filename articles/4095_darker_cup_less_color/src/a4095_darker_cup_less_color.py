"""4095 1回の量が1割ぶれると、濃い方の杯に入った色の量の方が少ない組は、折り返し2回と、くり返し4回とで何%ずつなのか？（注ぎ分けの濃さ）

5杯から取る10組のうち、濃い方の杯の方が、入った色の量は少ない組（逆の組）を数える。
"""
import csv, json, random
from common import *

NO = 4095
SRC = f"出典：作成者が置いた架空の急須（記事{NO}。乱数の種 {NO}）"
I, J = np.triu_indices(CUPS, 1)
TURN, REP = turn_order(2), repeat_order(4)
ORDERS = (("turn2", "折り返し2回", TURN), ("repeat4", "くり返し4回", REP), ("repeat1", "くり返し1回", repeat_order(1)))
LABEL = {"line": "まっすぐ", "late": "終わりほど急", "early": "始めが急"}


def gen(part=1, seed=None):
    """乱数。主な値は [記事番号, 1]、作り直しは [記事番号×100＋1〜5, 1]、20万回は [記事番号, 2]"""
    return np.random.default_rng([NO if seed is None else NO * 100 + seed, part])


def tidy(v, nd=4):
    """書き出す前に、小数4桁に四捨五入する"""
    if isinstance(v, dict):
        return {str(k): tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round_half_up(v, nd)
    return v


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow(tidy(list(r)))


def checked_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def wrong(z, order, **k):
    """回×10組の、逆の組かどうか"""
    a, c = pour(z, order, **k); d = c / a
    return (d[:, I] - d[:, J]) * (c[:, I] - c[:, J]) < 0


def share(z, orders=ORDERS, **k):
    return np.stack([wrong(z, o, **k).mean(1) * 100 for _, _, o in orders], 1)


def one_pair_at_a_time(order, runs, seed):
    """照らし合わせ用の別の作り：別の乱数で、1回ずつ注ぎ、1組ずつ見る"""
    r = random.Random(seed); bad = tot = 0; m = len(order)
    for _ in range(runs):
        gone = 0.0; a = [0.0] * 5; c = [0.0] * 5
        for j, cup in enumerate(order):
            q = 1 - gone if j == m - 1 else min(max(r.gauss(1 / m, ERR / m), 0), 1 - gone)
            a[cup] += q; c[cup] += .6 * q + .4 * ((gone + q) ** 2 - gone ** 2); gone += q
        for i in range(5):
            for j in range(i):
                tot += 1; hi, lo = (i, j) if c[i] / a[i] > c[j] / a[j] else (j, i); bad += c[hi] < c[lo]
    return 100 * bad / tot


def main():
    out = {"field_check": checked_field()}; z = draw(gen()); redo = [draw(gen(1, q)) for q in range(1, 6)]
    names = [o[0] for o in ORDERS]; rows = []
    def study(name, again=False, **k):
        x = share(z, **k); d = {n: {"mean": float(x[:, i].mean()), "half": float(half_width(x[:, i]))} for i, n in enumerate(names)}
        if again:
            r = np.array([share(q, **k).mean(0) for q in redo])
            for i, n in enumerate(names):
                d[n]["redo"] = [float(r[:, i].min()), float(r[:, i].max())]
            d["repeat4_more_in_redo"] = int((r[:, 1] > r[:, 0]).sum())
        rows.append([name] + [v for n in names for v in (d[n]["mean"], d[n]["half"])] + [d[n]["redo"][j] if again else "" for n in names[:2] for j in (0, 1)])
        return d
    # 1. 主な値・3つの形・逆になる例
    out["shapes"] = {s: study(LABEL[s], True, shape=s) for s in SHAPES}
    out["err30"] = {s: study(LABEL[s] + "・ぶれ3割", True, shape=s, err=.3) for s in SHAPES}
    # 2. 20万回
    out["runs_200000"] = {}
    for key, k in (("err10", {}), ("err30", dict(err=.3))):
        rng = np.random.default_rng([NO, 2]); x = np.concatenate([share(draw(rng), **k) for _ in range(10)])
        out["runs_200000"][key] = {n: [float(x[:, i].mean()), float(half_width(x[:, i]))] for i, n in enumerate(names)}
    # 3. 決まりを変える
    out["variants"] = {}
    for name, k in [("ぶれ1%", dict(err=.01)), ("ぶれ5%", dict(err=.05)), ("ぶれ2割", dict(err=.2)), ("終わりほど急・ぶれ5%", dict(err=.05, shape="late")), ("始めが急・ぶれ5%", dict(err=.05, shape="early")),
                    ("終わりほど急・ぶれ2割", dict(err=.2, shape="late")), ("始めが急・ぶれ2割", dict(err=.2, shape="early")), ("出始め0.8〜出終わり1.2", dict(low=.8, high=1.2)), ("出始め0.4〜出終わり1.6", dict(low=.4, high=1.6)),
                    ("最後も見込みで止める", dict(end="stop")), ("残りを見て分ける", dict(end="watch"))]:
        out["variants"][name] = study(name, **k)
    wcsv(RES / "wrong_pairs_by_setting.csv", ["setting"] + [f"{n}{t}" for n in names for t in ("", "_half")] + ["turn2_redo_min", "turn2_redo_max", "repeat4_redo_min", "repeat4_redo_max"], rows)
    out["other_rounds"] = {n: float(wrong(z, o).mean() * 100) for n, o in (("くり返し2回", repeat_order(2)), ("くり返し8回", repeat_order(8)), ("折り返し4回", turn_order(4)))}
    # 4. ぶれを細かく動かす
    errs = [0.01, .025, .05, .075, .1, .125, .15, .175, .2, .225, .25, .26, .27, .28, .29, .3, .325, .35]; sweep = {}
    for s in SHAPES:
        sweep[s] = np.array([share(z, ORDERS[:2], shape=s, err=e).mean(0) for e in errs])
    wcsv(DATA / "by_err.csv", ["err"] + [f"{s}_{n}" for s in SHAPES for n in names[:2]], [[e] + [v for s in SHAPES for v in sweep[s][i]] for i, e in enumerate(errs)])
    def cross(y):
        for i in range(1, len(errs)):
            a, b = y[i - 1, 1] - y[i - 1, 0], y[i, 1] - y[i, 0]
            if a < 0 <= b:
                return errs[i - 1] + (errs[i] - errs[i - 1]) * -a / (b - a)
        return None
    out["cross_err_percent"] = {s: 100 * cross(sweep[s]) if cross(sweep[s]) else "0.35まででは入れかわらない" for s in SHAPES}
    r = [100 * cross(np.array([share(q, ORDERS[:2], err=e).mean(0) for e in errs])) for q in redo]; out["cross_err_percent"]["line_redo"] = [min(r), max(r)]
    # 5. 濃さの差が大きい組に絞る
    cut = (0, .01, .02, .03, .05, .1); out["by_dark_gap"] = {}; rr = []
    for n, name, o in ORDERS[:2]:
        a, c = pour(z, o); d = c / a; w = wrong(z, o); far = np.maximum(d[:, I], d[:, J]) / np.minimum(d[:, I], d[:, J]) - 1
        for e in cut:
            m = far >= e; v = [float(m.mean() * 100), float(w[m].mean() * 100), int(m.sum())]; out["by_dark_gap"][f"{n}_{e}"] = dict(zip(("pairs_percent", "wrong_percent", "pairs"), v)); rr.append([n, e] + v)
    wcsv(RES / "by_dark_gap.csv", ["order", "dark_gap_at_least", "pairs_percent", "wrong_percent", "pairs"], rr)
    # 6. 内わけ
    out["inside"] = {}
    for n, name, o in ORDERS[:2]:
        a, c = pour(z, o); d = c / a; w = wrong(z, o); cv = lambda x: float((x.std(1, ddof=1) / x.mean(1)).mean() * 100)
        out["inside"][n] = {"dark_scatter_percent": cv(d), "amount_scatter_percent": cv(a), "color_scatter_percent": cv(c), "any_wrong_runs_percent": float(w.any(1).mean() * 100), "wrong_pairs_10_50_90": [int(v) for v in np.quantile(w.sum(1), (.1, .5, .9), method="inverted_cdf")],
                            "darkest_has_most_color_percent": float((d.argmax(1) == c.argmax(1)).mean() * 100), "most_amount_has_most_color_percent": float((a.argmax(1) == c.argmax(1)).mean() * 100)}
    out["one_pair_check"] = {n: one_pair_at_a_time(o, 4000, 11) for n, _, o in ORDERS[:2]}
    # 図にする1回：逆の組の数が、折り返し2回で3組・くり返し4回で2組（平均を丸めた数）で、図の点どうしが離れている最初の回
    p2 = [(c / a, c * 5) for a, c in (pour(z, TURN), pour(z, REP))]; both = [np.concatenate([p2[0][i], p2[1][i]], 1) for i in (0, 1)]
    unit = [np.ptp(v, axis=1)[:, None] for v in both]
    near = [np.hypot((d[:, I] - d[:, J]) / unit[0], (c[:, I] - c[:, J]) / unit[1]).min(1) for d, c in p2]
    hit = int(np.flatnonzero((wrong(z, TURN).sum(1) == 3) & (wrong(z, REP).sum(1) == 2) & (near[0] > .16) & (near[1] > .16))[0]); out["drawn_run"] = hit + 1
    pts = {n: (lambda p: (p[0][0], p[1][0], p[1][0] / p[0][0]))(pour(z[hit:hit + 1], o)) for n, _, o in ORDERS[:2]}
    wcsv(DATA / "drawn_run.csv", ["order", "cup", "amount_ml", "color_per_even_share", "dark"], [[n, i + 1, p[0][i] * POT_ML, p[1][i] * 5, p[2][i]] for n, p in pts.items() for i in range(5)])
    (RES / "a4095_main.json").write_text(json.dumps(tidy(out), ensure_ascii=False, indent=1))

    # 図1：ぶれを動かす
    fig, ax = plt.subplots(1, 3, figsize=(11.8, 4.5), sharey=True)
    for a, s in zip(ax, SHAPES):
        for j, (col, t, ls) in enumerate(((ORANGE, "折り返し2回", "-"), (BLUE, "くり返し4回", "-"))):
            a.plot([100 * e for e in errs], sweep[s][:, j], ls, marker="o", ms=4, color=col, lw=2, label=t)
        a.axvline(10, color=INK, lw=.8, ls=":"); a.set_title(SHAPE_NAMES[s]); a.set_xlabel("1回の量のぶれ（%）"); a.set_ylim(0, 45); a.set_xlim(0, 36)
    ax[0].text(10.5, 42, "1割（主な値）", fontsize=9.5); ax[0].set_ylabel("逆の組の割合（%）"); ax[0].legend(frameon=False, loc="lower right")
    fig.suptitle("ぶれが小さいうちは折り返しに多く、ぶれが大きくなるとくり返しの方が多くなる", y=1.0, fontsize=13); fig.tight_layout(); save(fig, "a4095_by_err.png", SRC)
    # 図2：1回の場
    fig, ax = plt.subplots(1, 2, figsize=(10.8, 4.9), sharex=True, sharey=True)
    for a, (n, name, _), col in zip(ax, ORDERS, (ORANGE, BLUE)):
        q, c, d = pts[n]; c = c * 5; k = 0
        for i, j in zip(I, J):
            if (d[i] - d[j]) * (c[i] - c[j]) < 0:
                a.plot([d[i], d[j]], [c[i], c[j]], color=PURPLE, lw=1.8, label="逆の組" if k == 0 else None); k += 1
        a.scatter(d, c, s=80, color=col, zorder=3)
        for i in range(5):
            a.annotate(f"杯{i + 1}", (d[i], c[i]), xytext=(8, 5), textcoords="offset points", fontsize=10)
        a.set_title(f"{name}（逆の組は10組のうち{k}組）"); a.set_xlabel("杯の濃さ（全部の平均を1）"); a.legend(frameon=False, loc="lower right"); a.margins(.14)
    ax[0].set_ylabel("杯に入った色の量（5等分を1）")
    fig.suptitle("線が右下がりの組は、濃い方の杯の色の量が少ない（組の数が平均に近く、点が重ならない最初の回）", y=1.0, fontsize=13); fig.tight_layout(); save(fig, "a4095_one_run.png", SRC)
    # 図3：濃さの差で絞る
    fig, a = plt.subplots(figsize=(8.6, 4.7)); xs = np.arange(len(cut))
    for j, ((n, name, _), col) in enumerate(zip(ORDERS[:2], (ORANGE, BLUE))):
        v = [out["by_dark_gap"][f"{n}_{e}"]["wrong_percent"] if out["by_dark_gap"][f"{n}_{e}"]["pairs"] >= 1000 else np.nan for e in cut]
        a.bar(xs + (j - .5) * .4, v, .38, color=col, label=name)
        for x, y in zip(xs, v):
            a.text(x + (j - .5) * .4, (0 if np.isnan(y) else y) + .5, "―" if np.isnan(y) else f"{round_half_up(y, 1):.1f}", ha="center", fontsize=9)
    a.set_xticks(xs, ["全部の組"] + [f"{round(100 * e)}%以上" for e in cut[1:]]); a.set_xlabel("2杯の濃さの差（濃い方÷薄い方−1）でしぼる"); a.set_ylabel("逆の組の割合（%）"); a.legend(frameon=False); a.set_ylim(0, 40)
    a.set_title("濃さの差が大きい組にしぼると、逆の組は減る（ぶれ1割、まっすぐな形）", fontsize=12); save(fig, "a4095_by_dark_gap.png", SRC)


if __name__ == "__main__":
    main()
