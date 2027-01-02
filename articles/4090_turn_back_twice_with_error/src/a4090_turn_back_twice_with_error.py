"""記事4090：折り返して2回ずつ注ぎ、1回の量のぶれで濃さの開きが何倍になるかを20,000回数える"""
import csv, json, time
from common import *

NO = 4090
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


ENDS = [("空になるまで", {}), ("最後も見込みの量で止める", dict(end="stop")), ("残りを見て分ける", dict(end="watch"))]


def three(z, order, **k):
    """回ごとの、濃さ・量・色の量の開きと、杯ごとの量・濃さ。お茶の入らない杯が出た回は除く"""
    a, c = pour(z, order, **k); ok = a.min(1) > 1e-9; a, c = a[ok], c[ok]; r = lambda x: x.max(1) / x.min(1)
    return gap(a, c), r(a), r(c), a, c / a


def main():
    t0 = time.time(); z = draw(gen()); zs = [draw(remake(j)) for j in range(1, 6)]; T, R = turn_order(2), repeat_order(2); out = {"main": {}}
    for e in (.1, .2):
        g, q, col, a, d = three(z, T, err=e); w = [[float(x.mean()) for x in three(y, T, err=e)[:3]] for y in zs]
        big = np.random.default_rng([NO, 2]); acc = [np.stack(three(draw(big), T, err=e)[:3], 1) for _ in range(10)]; acc = np.concatenate(acc)
        last = 400 - 400 * edges(z, np.full(10, .1), e)[:, -2]
        drop = lambda i: gap(np.ones((len(d), 4)), np.delete(d, i, 1))
        out["main"]["ぶれ%d%%" % (e * 100)] = {
            "gap": stat(g), "amount_gap": stat(q), "color_gap": stat(col), "remake_gap": [x[0] for x in w], "remake_low": np.min(w, 0), "remake_high": np.max(w, 0),
            "runs200k_gap": stat(acc[:, 0]), "runs200k_amount_gap": stat(acc[:, 1]), "runs200k_color_gap": stat(acc[:, 2]),
            "q10_50_90": np.quantile(g, (.1, .5, .9)), "ratio_of_means": float(d.max(1).mean() / d.min(1).mean()), "over_1p1_pct": float((g > 1.1).mean() * 100),
            "last_pour_ml_mean": float(last.mean()), "last_pour_ml_sd": float(last.std(ddof=1)), "other_pour_ml_sd": float((400 * np.diff(edges(z, np.full(10, .1), e), axis=1)[:, 0]).std(ddof=1)),
            "gap_without_cup": [float(drop(i).mean()) for i in range(5)], "last_pour_empty_runs": int((last < 1e-9).sum())}
    rows = []; who = []
    for sn, sk in SHAPE_OPT:
        for en, ek in ENDS:
            for e in (0., .05, .1, .15, .2, .3):
                g, q, col, a, d = three(z, T, err=e, **sk, **ek); s = stat(g); rows.append(["折り返し2回", sn, en, e * 100, s["mean"], s["half"], q.mean(), col.mean(), len(z) - len(g)])
                if e in (.1, .2): who.append([sn, en, e * 100] + [float((d.argmax(1) == i).mean() * 100) for i in range(5)] + [float((d.argmin(1) == i).mean() * 100) for i in range(5)])
        for e in (0., .05, .1, .15, .2, .3):
            g, q, col, a, d = three(z, R, err=e, **sk); s = stat(g); rows.append(["くり返し2回", sn, "空になるまで", e * 100, s["mean"], s["half"], q.mean(), col.mean(), len(z) - len(g)])
    for l in (.8, .4):
        for e in (0., .1, .2):
            g, q, col, a, d = three(z, T, err=e, low=l, high=2 - l); s = stat(g); rows.append(["折り返し2回", "まっすぐ・出始め%.1f〜出終わり%.1f" % (l, 2 - l), "空になるまで", e * 100, s["mean"], s["half"], q.mean(), col.mean(), len(z) - len(g)])
    write_csv(RES / "gap_by_setting.csv", ["注ぐ順", "形", "終わり方", "ぶれ（%）", "濃さの開きの平均", "平均の幅（±）", "量の開きの平均", "色の量の開きの平均", "お茶の入らない杯が出て除いた回"], rows)
    write_csv(RES / "which_cup.csv", ["形", "終わり方", "ぶれ（%）"] + ["いちばん濃いのが杯%d（%%）" % i for i in range(1, 6)] + ["いちばん薄いのが杯%d（%%）" % i for i in range(1, 6)], who)
    again = [[n] + [float(three(y, T, err=e, **k)[0].mean()) for y in zs] for e in (.1, .2) for n, k in [("%s・ぶれ%d%%" % (n, e * 100), k) for n, k in SHAPE_OPT[1:]] + [("まっすぐな形・残りを見て分ける・ぶれ%d%%" % (e * 100), dict(end="watch"))]]
    write_csv(RES / "remake_other.csv", ["置き方"] + ["作り直し%d" % i for i in range(1, 6)], again)
    g1, q1 = three(z, T)[:2]; write_csv(DATA / "first_1000_runs.csv", ["回", "濃さの開き・ぶれ1割", "量の開き・ぶれ1割", "濃さの開き・ぶれ2割"], [[i + 1, g1[i], q1[i], x] for i, x in enumerate(three(z, T, err=.2)[0][:1000])])

    get = lambda o, s, e: [r[4] for r in rows if r[:3] == [o, s, e]]; ex = [0, 5, 10, 15, 20, 30]
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.1), sharey=True)
    for a, (n, _) in zip(ax, SHAPE_OPT):
        a.plot(ex, get("くり返し2回", n, "空になるまで"), "-o", color=BLUE, label="くり返し2回"); a.plot(ex, get("折り返し2回", n, "空になるまで"), "-o", color=ORANGE, lw=2.2, label="折り返し2回")
        a.plot(ex, get("折り返し2回", n, "残りを見て分ける"), "--s", color=GREEN, ms=5, label="折り返し2回・残りを見て分ける"); a.axhline(1, color=INK, lw=.8, ls=":")
        for x, i in ((10, 2), (20, 4)): y = get("折り返し2回", n, "空になるまで")[i]; a.text(x - .6, y + .012, "%.2f" % round_half_up(y, 2), ha="right", color=ORANGE, fontsize=10)
        a.set_title(n); a.set_xlabel("1回の量のぶれ（%）"); a.set_xticks(ex); a.set_ylim(.98, 1.5)
    ax[0].set_ylabel("濃さの開き（いちばん濃い杯÷薄い杯、倍）"); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, -.05), fontsize=9.5)
    fig.tight_layout(); save(fig, "a4090_gap_by_error.png", SOURCE + "。5杯、20,000回の平均", y=-.07)

    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.9), sharey=True); xs = np.arange(5)
    for a, (n, _) in zip(ax, SHAPE_OPT):
        r = [w for w in who if w[:3] == [n, "空になるまで", 10.0]][0]
        a.bar(xs - .2, r[3:8], .38, color=ORANGE, label="いちばん濃い杯になった回"); a.bar(xs + .2, r[8:], .38, color=LIGHT, label="いちばん薄い杯になった回")
        a.set_xticks(xs); a.set_xticklabels(["杯%d" % i for i in range(1, 6)]); a.set_title(n); a.set_ylim(0, 100)
    ax[0].set_ylabel("回の割合（%）"); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.05), fontsize=9.5)
    fig.tight_layout(); save(fig, "a4090_which_cup.png", SOURCE + "。折り返し2回、ぶれ1割、空になるまで。杯1が最後の1回を受ける", y=-.07)

    fig, ax = plt.subplots(figsize=(8, 3.8)); y = 0; lab = []
    for e, c in ((.1, ORANGE), (.2, ORANGE)):
        for x, n in zip(three(z, T, err=e)[:3], ("濃さ", "量", "色の量")):
            p = np.quantile(x, (.1, .9)); ax.plot(p, [y, y], color=c, lw=3, alpha=.45, solid_capstyle="round"); ax.plot(x.mean(), y, "o", color=c, ms=8)
            ax.text(x.mean(), y - .22, "%.2f" % round_half_up(x.mean(), 2), ha="center", fontsize=9.5); lab.append("%sの開き・ぶれ%d割" % (n, round(e * 10))); y += 1
    ax.axvline(1, color=INK, lw=.8, ls=":"); ax.set_yticks(range(6)); ax.set_yticklabels(lab); ax.set_ylim(5.5, -.6); ax.set_xlabel("いちばん大きい杯÷いちばん小さい杯（倍）")
    ax.set_title("濃さが近くても、量と色の量は開いたまま"); save(fig, "a4090_dark_amount_color.png", SOURCE + "。折り返し2回、まっすぐな形、20,000回。丸は平均、帯は10%点〜90%点", y=-.05)
    finish(out, t0)


if __name__ == "__main__":
    main()
