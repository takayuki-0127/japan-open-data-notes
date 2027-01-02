"""記事4092：急須の最後の20mlが3倍濃いとき、最後の1杯へ注ぎ切る・5杯へ分ける・目分量で注ぐ、の3つを比べる"""
import csv, json, time
from common import *

NO = 4092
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


TAIL = 20 / 400
ALL5 = [0, 1, 2, 3, 4]
WAYS = [("印で止めて、最後の1杯へ", "last"), ("印で止めて、5杯へ4mlずつ", "share"), ("印なしの目分量", "eye")]


def cups(z, way, times=3., tail=TAIL, order=None, err=ERR, mark=None, **shape):
    """杯ごとの量・濃さ・注ぎ終わりごとの量の合計。tail は濃い分の割合、mark は印の場所（残りの割合）。印がずれても、注ぐ係は tail のつもりで見込みを立てる"""
    order = turn_order(4) if order is None else order; color = lambda v: flow_drip(v, times, tail, **shape); m = len(order)
    if way == "eye":
        e = edges(z, np.full(m, 1 / m), err); to = order
    else:
        tail_cups = [order[-1]] if way == "last" else ALL5; body = order[:-1] if way == "last" else order
        per = np.full(5, .2); per[tail_cups] -= tail / len(tail_cups); n = np.bincount(body, minlength=5)          # どの杯も合計80mlをねらう
        e = edges_mark(z, [per[x] / n[x] for x in body], [(mark or tail) / len(tail_cups)] * len(tail_cups), mark or tail, err); to = list(body) + tail_cups
    a, c = add_up(e, color(e), to)
    return a, c / a, e, to[-1]


def values(z, way, **k):
    """最後の1回を受ける杯÷ほかの杯の平均、濃さの開き、その杯の量（ml）、その杯がいちばん濃いか。
    最後の1回を受けるのは、折り返しなら杯1、5杯へ分けるとき・くり返しのときは杯5"""
    a, d, _, i = cups(z, way, **k)
    return np.stack([d[:, i] / np.delete(d, i, 1).mean(1), d.max(1) / d.min(1), a[:, i] * 400, (d.argmax(1) == i) * 100.], 1)


def main():
    t0 = time.time(); z = draw(gen()); zs = [draw(remake(j)) for j in range(1, 6)]; out = {"main": {}}
    for name, w in WAYS:
        x = values(z, w); s = np.array([values(y, w).mean(0) for y in zs]); f = values(NO_ERR, w, err=0.)[0]
        big = np.random.default_rng([NO, 2]); b = np.concatenate([values(draw(big), w)[:, :2] for _ in range(10)])
        out["main"][name] = {"ratio": stat(x[:, 0]), "gap": stat(x[:, 1]), "formula_ratio": f[0], "formula_gap": f[1], "remake_ratio_low": s[:, 0].min(), "remake_ratio_high": s[:, 0].max(), "remake_gap_low": s[:, 1].min(), "remake_gap_high": s[:, 1].max(),
                             "runs200k_ratio": stat(b[:, 0]), "runs200k_gap": stat(b[:, 1]), "ratio_q10_50_90": np.quantile(x[:, 0], (.1, .5, .9)), "last_cup_ml": float(x[:, 2].mean()), "last_cup_darkest_pct": float(x[:, 3].mean())}
    e = cups(z, "eye")[2]; early = 400 * np.maximum(e[:, -2] - (1 - TAIL), 0); left = 400 * (1 - e[:, -2])
    out["eye_dark20"] = {"dark_ml_into_earlier_cups_mean": float(early.mean()), "runs_with_some_dark_earlier_pct": float((early > 0).mean() * 100), "runs_all_dark_earlier_pct": float((early >= 20 - 1e-9).mean() * 100),
                         "last_pour_ml_mean": float(left.mean()), "last_pour_ml_sd": float(left.std(ddof=1)), "last_pour_q10_50_90": np.quantile(left, (.1, .5, .9))}
    sets = [("主な置き方", {})] + [(n, k) for n, k in SHAPE_OPT[1:]] + [("最後の20mlが%s倍" % ("%g" % t), dict(times=t)) for t in (1., 1.5, 2., 5.)] + [("濃いのが最後の10ml（印も10ml）", dict(tail=10 / 400)), ("濃いのが最後の40ml（印も40ml）", dict(tail=40 / 400))] + \
           [("ぶれなし", dict(err=0.)), ("ぶれ5%", dict(err=.05)), ("ぶれ2割", dict(err=.2)), ("くり返し4回", dict(order=repeat_order(4))), ("折り返し2回", dict(order=turn_order(2)))]
    rows = []
    for name, k in sets:
        for wn, w in WAYS:
            x = values(z, w, **k); rows.append([name, wn, x[:, 0].mean(), half_width(x[:, 0]), x[:, 1].mean(), half_width(x[:, 1]), x[:, 2].mean(), x[:, 3].mean()])
    write_csv(RES / "by_setting.csv", ["置き方", "注ぎ方", "その杯÷ほかの杯の平均", "その幅（±）", "濃さの開き", "開きの幅（±）", "その杯の量（ml）", "その杯がいちばん濃い回（%）"], rows)
    mk = []
    for ml in (5, 10, 15, 20, 25, 30, 40):
        for wn, w in WAYS[:2]:
            a, d, _, _ = cups(z, w, mark=ml / 400); x = values(z, w, mark=ml / 400); mk.append([ml, wn, x[:, 0].mean(), half_width(x[:, 0]), x[:, 1].mean(), half_width(x[:, 1]), a[:, 0].mean() * 400, a[:, 1].mean() * 400, a[:, 4].mean() * 400])
    write_csv(RES / "mark_moved.csv", ["印の場所（残りml）", "注ぎ方", "最後の1回を受ける杯÷ほかの杯の平均", "その幅（±）", "濃さの開き", "開きの幅（±）", "杯1の量（ml）", "杯2の量（ml）", "杯5の量（ml）"], mk)
    write_csv(DATA / "cups_no_error.csv", ["注ぎ方"] + ["杯%d" % i for i in range(1, 6)], [[n, *cups(NO_ERR, w, err=0.)[1][0]] for n, w in WAYS])

    C = {"last": PURPLE, "share": GREEN, "eye": GRAY}; pick = lambda s, w, j: [r[j] for r in rows if r[0] == s and r[1] == w][0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); names = ["主な置き方", "終わりほど急な形", "始めが急な形"]
    for a, j, t in ((ax[0], 2, "最後の1回を受ける杯÷ほかの4杯の平均"), (ax[1], 4, "濃さの開き（いちばん濃い杯÷薄い杯）")):
        for i, s in enumerate(names):
            for q, (wn, w) in enumerate(WAYS):
                y = pick(s, wn, j); a.plot(i + (q - 1) * .24, y, "o", color=C[w], ms=9, label=wn if i == 0 else None); a.text(i + (q - 1) * .24, y + (.018 if y > .995 else -.018), "%.2f" % round_half_up(y, 2), ha="center", va="bottom" if y > .995 else "top", fontsize=9.5)
        a.axhline(1, color=INK, lw=.8, ls=":"); a.set_xticks(range(3)); a.set_xticklabels(["まっすぐな形", "終わりほど急な形", "始めが急な形"]); a.set_ylim(.92, 1.52); a.set_ylabel("倍"); a.set_title(t, fontsize=12)
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.05), fontsize=9.5); fig.tight_layout()
    save(fig, "a4092_three_ways.png", SOURCE + "。折り返し4回、ぶれ1割、最後の20mlは3倍の濃さ、20,000回の平均", y=-.07)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); ts = [1, 1.5, 2, 3, 5]
    for wn, w in WAYS: ax[0].plot(ts, [values(z, w, times=float(t))[:, 0].mean() for t in ts], "-o", color=C[w], label=wn)
    ax[0].axhline(1, color=INK, lw=.8, ls=":"); ax[0].set_xlabel("最後の20mlの濃さ（始めの380mlの平均の何倍か）"); ax[0].set_ylabel("最後の1回を受ける杯÷ほかの4杯の平均（倍）"); ax[0].legend(frameon=False, fontsize=9.5); ax[0].set_xticks(ts); ax[0].set_title("最後の20mlの濃さを変える", fontsize=12)
    ms = [5, 10, 15, 20, 25, 30, 40]
    for wn, w in WAYS[:2]: ax[1].plot(ms, [r[4] for r in mk if r[1] == wn], "-o", color=C[w], label=wn)
    ax[1].axhline(1, color=INK, lw=.8, ls=":"); ax[1].axvline(20, ymax=.8, color=INK, lw=.8, ls="--"); ax[1].set_xticks(ms); ax[1].set_xlabel("印の場所（急須の残り、ml）"); ax[1].set_ylabel("濃さの開き（倍）"); ax[1].set_ylim(.97, 1.72); ax[1].legend(frameon=False, fontsize=9.5, loc="upper left"); ax[1].set_title("印だけがずれる（濃いのは最後の20mlのまま）", fontsize=12)
    fig.tight_layout(); save(fig, "a4092_strength_and_mark.png", SOURCE + "。まっすぐな形、折り返し4回、ぶれ1割、20,000回の平均")

    fig, ax = plt.subplots(figsize=(8, 4.2)); b = np.arange(.7, 1.56, .02)
    for wn, w in (WAYS[2], WAYS[0]):
        x = values(z, w)[:, 0]; ax.hist(x, bins=b, weights=np.full(len(x), 100 / len(x)), color=C[w], alpha=.9 if w == "eye" else .55, label=wn)
    ax.axvline(1, color=INK, lw=.8, ls=":"); ax.set_xlabel("杯1の濃さ÷ほかの4杯の平均（倍）"); ax.set_ylabel("回の割合（%）"); ax.legend(frameon=False, fontsize=9.5); ax.set_title("印がないと、倍率は回ごとに大きく散らばる")
    save(fig, "a4092_ratio_per_run.png", SOURCE + "。まっすぐな形、折り返し4回、ぶれ1割、20,000回")
    x = values(z, "eye")[:, 0]; out["eye_ratio_min_max"] = [float(x.min()), float(x.max())]; out["eye_ratio_under_1_pct"] = float((x < 1).mean() * 100)
    finish(out, t0)


if __name__ == "__main__":
    main()
