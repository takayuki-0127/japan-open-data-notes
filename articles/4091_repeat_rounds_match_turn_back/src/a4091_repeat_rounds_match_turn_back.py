"""記事4091：同じ順のくり返しを増やし、濃さの開きが折り返し2回と並ぶ回数を数える"""
import csv, json, time
from common import *

NO = 4091
SOURCE = "出典：作成者が置いた架空のデータ（記事%d）" % NO
SHAPE_OPT = [("まっすぐな形", {}), ("終わりほど急な形", dict(shape="late")), ("始めが急な形", dict(shape="early"))]


def gen(part=1):
    return np.random.default_rng([NO, part])


def remake(j):
    """作り直しの種（j は1から5）"""
    return np.random.default_rng([NO * 100 + j, 1])


def tidy(v, nd=4):
    """表・json に書く前に、小数4桁へ四捨五入する"""
    if isinstance(v, dict): return {str(k): tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)): return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)): return bool(v)
    if isinstance(v, (int, np.integer)): return int(v)
    if isinstance(v, (float, np.floating)): return round_half_up(v, nd)
    return v


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([tidy(list(r)) for r in rows])


def stat(x):
    """平均と幅（±1.96×標準誤差）"""
    return {"mean": float(np.mean(x)), "half": float(half_width(x))}


def finish(out, t0):
    exp, got = FIELD_EXPECTED, rounded(field_check())
    out = {"field_check": {"expected": exp, "got": got, "all_equal": got == exp}, **out}
    assert got == exp
    with open(RES / ("a%d_main.json" % NO), "w", encoding="utf-8") as f:
        json.dump(tidy(out), f, ensure_ascii=False, indent=1)
    print("秒", round(time.time() - t0, 1))


ROUNDS = range(1, 17)


def turn2(z, **k):
    return gap(*pour(z, turn_order(2), **k))


def rep(z, n, **k):
    return gap(*pour(z, repeat_order(n), **k))


def match(z, top=16, **k):
    """くり返しの開きの平均が、折り返し2回の平均以下に初めてなる回数。top 回まで見て並ばなければ None"""
    t = turn2(z, **k).mean()
    return next((n for n in range(1, top + 1) if rep(z, n, **k).mean() <= t), None)


def first(curve, level):
    """1回目からの開きの列が、初めて level 以下になる回数"""
    return next((n for n, v in enumerate(curve, 1) if v <= level), None)


def main():
    t0 = time.time(); z = draw(gen()); zs = [draw(remake(j)) for j in range(1, 6)]; out = {"by_shape": {}, "runs200k": {}}; rows = []; cur = {}
    for name, k in SHAPE_OPT:
        g = [stat(rep(z, n, **k)) for n in ROUNDS]; again = np.array([[rep(w, n, **k).mean() for n in ROUNDS] for w in zs]); t = [stat(gap(*pour(z, turn_order(n), **k))) for n in (2, 4, 8)]
        ta = [float(turn2(w, **k).mean()) for w in zs]; ex = [float(gap(*pour(NO_ERR, repeat_order(n), err=0., **k))[0]) for n in ROUNDS]; ext = float(gap(*pour(NO_ERR, turn_order(2), err=0., **k))[0])
        cur[name] = [x["mean"] for x in g], t[0]["mean"]
        rows += [[name, "くり返し", n, g[n - 1]["mean"], g[n - 1]["half"], again[:, n - 1].min(), again[:, n - 1].max(), ex[n - 1]] for n in ROUNDS]
        rows += [[name, "折り返し", n, x["mean"], x["half"], min(ta) if n == 2 else "", max(ta) if n == 2 else "", ext if n == 2 else ""] for n, x in zip((2, 4, 8), t)]
        out["by_shape"][name] = {"match": first([x["mean"] for x in g], t[0]["mean"]), "match_remake": [first(c, v) for c, v in zip(again, ta)], "turn2": t[0], "turn2_remake_low": min(ta), "turn2_remake_high": max(ta), "turn2_formula": ext}
    write_csv(RES / "gap_by_rounds.csv", ["形", "注ぎ方", "回数", "濃さの開きの平均", "平均の幅（±）", "作り直しの最小", "作り直しの最大", "ぶれなしの開き（式）"], rows)
    # 20万回：並ぶ所の前後だけ
    big = np.random.default_rng([NO, 2]); acc = {}
    for _ in range(10):
        y = draw(big)
        for (name, k), ns in zip(SHAPE_OPT, ((2, 3, 4, 8, 9, 10), (4, 5), (3, 4))):
            t = turn2(y, **k); acc.setdefault((name, "折り返し2回"), []).append(t)
            for n in ns:
                r = rep(y, n, **k); acc.setdefault((name, "くり返し%d回" % n), []).append(r); acc.setdefault((name, "くり返し%d回−折り返し2回" % n), []).append(r - t)
    for (name, w), v in acc.items(): out["runs200k"].setdefault(name, {})[w] = stat(np.concatenate(v))
    # 決まりを変える
    done = {n.replace("まっすぐな形", "まっすぐな形（主）"): v for n, v in out["by_shape"].items()}
    sets = [("まっすぐな形（主）", {}), ("終わりほど急な形", SHAPE_OPT[1][1]), ("始めが急な形", SHAPE_OPT[2][1]), ("出始め0.8〜出終わり1.2", dict(low=.8, high=1.2)), ("出始め0.4〜出終わり1.6", dict(low=.4, high=1.6)),
            ("最後も見込みの量で止める", dict(end="stop")), ("残りを見て分ける", dict(end="watch")), ("ぶれ2割", dict(err=.2)), ("ぶれ5%", dict(err=.05)),
            ("終わりほど急・残りを見て分ける", dict(shape="late", end="watch")), ("始めが急・残りを見て分ける", dict(shape="early", end="watch")),
            ("終わりほど急・ぶれ5%", dict(shape="late", err=.05)), ("始めが急・ぶれ5%", dict(shape="early", err=.05))]
    vr = []
    for name, k in sets:
        m = [b["match"], *b["match_remake"]] if (b := done.get(name)) else [match(y, **k) for y in [z] + zs]; vr.append([name, float(turn2(z, **k).mean())] + ["16回でも並ばない" if v is None else v for v in m])
    write_csv(RES / "match_by_setting.csv", ["置き方", "折り返し2回の開き", "並ぶ回数・主"] + ["並ぶ回数・作り直し%d" % i for i in range(1, 6)], vr)
    # ぶれ5%：40回まで伸ばす（1回に200個の乱数を引く、別の種）
    far = np.random.default_rng([NO, 3]).standard_normal((RUNS, 200)); t = float(turn2(far, err=.05).mean()); fr = [[n, float(rep(far, n, err=.05).mean())] for n in list(range(16, 24)) + [30, 40]]
    out["err5_to_40"] = {"turn2": t, "match": next((n for n, v in fr if v <= t), None), "gap": {n: v for n, v in fr}}
    # 1回の量のぶれが、量の割合でなく、決まった ml のとき
    fx = []
    for ml in (2., 4.):
        t = stat(turn2(z, err=ml / 40)); line = []
        for n in ROUNDS:
            per = 80 / n; o = repeat_order(n); a, c = pour(z, o, err=ml / per); e = edges(z, np.full(5 * n, 1 / (5 * n)), ml / per); ok = a.min(1) > 1e-9; g = gap(a[ok], c[ok]); s = stat(g)
            line.append(s["mean"]); fx.append([ml, n, per, s["mean"], s["half"], float((np.diff(e, axis=1)[:, -1] < 1e-12).mean() * 100), t["mean"]])
        out["fixed_ml_%d" % ml] = {"turn2": t, "gap": line, "match": next((n for n, v in zip(ROUNDS, line) if v <= t["mean"]), None), "smallest_round": int(np.argmin(line) + 1),
                                   "match_remake": [next((n for n in ROUNDS if rep(w, n, err=ml * n / 80).mean() <= turn2(w, err=ml / 40).mean()), None) for w in zs]}
    write_csv(RES / "fixed_ml.csv", ["1回のぶれ（ml）", "くり返し回数", "1回の見込みの量（ml）", "濃さの開きの平均", "平均の幅（±）", "最後の1回の前に空になった回（%）", "同じぶれの折り返し2回"], fx)
    write_csv(DATA / "gap_runs_1000.csv", ["回", "折り返し2回", "くり返し4回", "くり返し9回"], np.stack([np.arange(1, 1001), turn2(z)[:1000], rep(z, 4)[:1000], rep(z, 9)[:1000]], 1))
    out["runs_repeat9_wider_than_turn2_pct"] = float((rep(z, 9) > turn2(z)).mean() * 100)

    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.1), sharey=True)
    for a, (n, _) in zip(ax, SHAPE_OPT):
        g, t = cur[n]; m = out["by_shape"][n]["match"]; a.plot(ROUNDS, g, "-o", color=BLUE, ms=4.5, label="同じ順のくり返し"); a.axhline(t, color=ORANGE, lw=2, label="折り返し2回")
        a.text(16.3, t + .012, "%.2f倍" % round_half_up(t, 2), color=ORANGE, ha="right", fontsize=10); a.plot([m], [g[m - 1]], "o", mfc="none", mec=INK, ms=11); a.annotate("%d回で並ぶ" % m, (m, g[m - 1]), (m + .6, g[m - 1] + .2), arrowprops=dict(arrowstyle="-", color=INK, lw=.8), fontsize=10.5)
        a.set_title(n); a.set_xlabel("くり返しの回数"); a.set_xticks([1, 2, 4, 6, 8, 10, 12, 14, 16]); a.set_ylim(1, 2.05)
    ax[0].set_ylabel("濃さの開き（倍）"); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.05), fontsize=9.5)
    fig.tight_layout(); save(fig, "a4091_gap_by_rounds.png", SOURCE + "。5杯、ぶれ1割、空になるまで、20,000回の平均", y=-.07)

    fig, ax = plt.subplots(figsize=(8.5, 4.8)); show = vr[:9]
    for i, r in enumerate(show):
        v = [17.4 if isinstance(x, str) else x for x in r[2:]]; ax.plot(v[1:], np.full(5, i) + .36, "|", color=GRAY, ms=7, mew=1.6, label="作り直し5通り" if i == 0 else None)
        ax.plot(v[0], i, "o", color=GREEN if "見て" in r[0] else BLUE, ms=9); ax.text(v[0] + .45, i - .06, ("16回でも並ばない" if isinstance(r[2], str) else "%d回" % r[2]), va="center", fontsize=10)
    ax.set_yticks(range(9)); ax.set_yticklabels([r[0] for r in show]); ax.set_ylim(8.6, -.6); ax.set_xlim(0, 21.5); ax.set_xticks(range(0, 17, 2)); ax.set_xlabel("折り返し2回に並ぶ、くり返しの回数"); ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.set_title("並ぶ回数は、置き方で4回から14回、16回を超える所まで動く"); save(fig, "a4091_match_by_setting.png", SOURCE + "。書いてない所は、まっすぐな形・ぶれ1割・空になるまで")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(ROUNDS, cur["まっすぐな形"][0], "-o", color=BLUE, ms=4.5, label="ぶれが、1回の量の1割")
    for ml, ls in ((2, "--"), (4, ":")): ax.plot(ROUNDS, out["fixed_ml_%d" % ml]["gap"], ls, marker="s", ms=4, color=GRAY if ml == 2 else INK, label="ぶれが、いつも%dml" % ml)
    ax.axhline(cur["まっすぐな形"][1], color=ORANGE, lw=1.8, label="折り返し2回（1回40ml、ぶれ4ml）"); ax.set_ylim(1, 1.45); ax.set_xlim(1.5, 16.5); ax.set_xticks(range(2, 17, 2))
    ax.set_xlabel("くり返しの回数（多いほど1回の量は少ない）"); ax.set_ylabel("濃さの開き（倍）"); ax.legend(frameon=False, fontsize=9.5); ax.set_title("ぶれがいつも4mlなら、細かく分けても縮み方が鈍る")
    save(fig, "a4091_fixed_ml.png", SOURCE + "。まっすぐな形、20,000回の平均。1回だけの値（約1.94倍）は枠の外。ぶれ2mlの折り返し2回は%.2f倍" % round_half_up(out["fixed_ml_2"]["turn2"]["mean"], 2))
    finish(out, t0)


if __name__ == "__main__":
    main()
