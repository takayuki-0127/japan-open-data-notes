"""4094 2回目に入れたお茶（濃さは1回目の6割）を、1回目と逆の順に注ぐと、2回分を合わせた杯の濃さの開きは、同じ順に注ぐときの何倍から何倍に縮むのか？（注ぎ分けの濃さ）

1回目も2回目も400mlを、5杯へ順に1回ずつ注ぎ切る。2回目を同じ順に注ぐときと、逆の順に注ぐときの開きを、同じぶれで比べる。
"""
import csv, json
from common import *

NO = 4094
SRC = f"出典：作成者が置いた架空の急須（記事{NO}。乱数の種 {NO}）"
WEAK = 0.6
SAME, BACK = repeat_order(1), repeat_order(1)[::-1]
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


def two_pots(z, second, w=WEAK, first=SAME, k2=None, **k):
    """1回目を first、2回目を second の順に注ぎ、合わせた量と色を返す。2回目の濃さは1回目の w 倍"""
    a, c = pour(z[:, :40], first, **k); b, d = pour(z[:, 40:], second, **{**k, **(k2 or {})})
    return a + b, c + w * d


def pair(z, **k):
    """1回目だけ・2回とも同じ順・2回目を逆の順 の開き"""
    f = {a: b for a, b in k.items() if a not in ("w", "k2")}
    return np.stack([gap(*pour(z[:, :40], SAME, **f)), gap(*two_pots(z, SAME, **k)), gap(*two_pots(z, BACK, **k))], 1)


def drop_by_drop(z, second, w=WEAK, size=0.05):
    """照らし合わせ用の別の作り：0.05mlの滴を1滴ずつ杯に足す。滴の濃さは、出た量でまっすぐ上がる"""
    a = [0.0] * CUPS; c = [0.0] * CUPS; n = int(round(POT_ML / size))
    for pot, order, zz, dark_of in ((0, SAME, z[:40], 1.0), (1, second, z[40:], w)):
        j, got = 0, 0.0
        for i in range(n):
            while j < CUPS - 1 and got >= POT_ML / CUPS * (1 + ERR * zz[j]) - size / 2:
                j += 1; got = 0.0
            a[order[j]] += size; c[order[j]] += size * dark_of * (LOW + (HIGH - LOW) * (i + .5) / n); got += size
    x = [p / q for p, q in zip(c, a)]
    return max(x) / min(x)


def main():
    out = {"field_check": checked_field()}; z = draw(gen()); redo = [draw(gen(1, q)) for q in range(1, 6)]
    cols = ("first_only", "same", "back"); rows = []
    def study(name, again=False, **k):
        x = pair(z, **k); ok = ~np.isnan(x)   # 1回目の途中で空になり、杯5に1滴も入らなかった回は、濃さを決められないので外す
        d = {c: {"mean": float(x[ok[:, i], i].mean()), "half": float(half_width(x[ok[:, i], i])), "left_out_runs": int((~ok[:, i]).sum())} for i, c in enumerate(cols)}
        if again:
            r = np.array([pair(q, **k).mean(0) for q in redo])
            for i, c in enumerate(cols):
                d[c]["redo"] = [float(r[:, i].min()), float(r[:, i].max())]
        rows.append([name] + [v for c in cols for v in (d[c]["mean"], d[c]["half"])])
        return d
    # 1. 主な値（3つの形）と20万回
    rng = np.random.default_rng([NO, 2]); zs = [draw(rng) for _ in range(10)]
    out["shapes"] = {}
    for s in SHAPES:
        d = study(LABEL[s], True, shape=s); x = np.concatenate([pair(q, shape=s) for q in zs])
        for i, c in enumerate(cols):
            d[c]["runs_200000"] = [float(x[:, i].mean()), float(half_width(x[:, i]))]
        d["no_error"] = dict(zip(cols, (float(v) for v in pair(NO_ERR, shape=s, err=0.0)[0]))); out["shapes"][s] = d
    x = pair(z); out["line_quantiles_10_50_90"] = {c: [float(v) for v in np.quantile(x[:, i], (.1, .5, .9))] for i, c in enumerate(cols)}
    out["back_smaller_runs_percent"] = float((x[:, 2] < x[:, 1]).mean() * 100)
    m = lambda o: (lambda d: float(d.max(1).mean() / d.min(1).mean()))((lambda p: p[1] / p[0])(two_pots(z, o)))
    out["ratio_of_means"] = {"same": m(SAME), "back": m(BACK)}
    out["formula_back"] = {str(w): (1 + w + .32 * abs(1 - w)) / (1 + w - .32 * abs(1 - w)) for w in (.2, .4, .6, .8, 1.0, 1.2)}
    # 2. 2回目の濃さ
    ws = [round(.1 * i, 1) for i in range(1, 16)]; sweep = {}
    for s in SHAPES:
        sweep[s] = np.array([pair(z, w=w, shape=s).mean(0)[1:] for w in ws])
    wcsv(DATA / "by_second_dark.csv", ["second_dark"] + [f"{s}_{c}" for s in SHAPES for c in ("same", "back")], [[w] + [v for s in SHAPES for v in sweep[s][i]] for i, w in enumerate(ws)])
    out["second_dark"] = {str(w): {f"{s}_{c}": sweep[s][i, j] for s in SHAPES for j, c in enumerate(("same", "back"))} for i, w in enumerate(ws)}
    out["second_dark_smallest_back"] = {s: ws[int(sweep[s][:, 1].argmin())] for s in SHAPES}
    # 3. 決まりを変える
    out["variants"] = {}
    for name, k in [("ぶれなし", dict(err=0.0)), ("ぶれ5%", dict(err=.05)), ("ぶれ2割", dict(err=.2)), ("終わりほど急・ぶれ2割", dict(err=.2, shape="late")), ("始めが急・ぶれ2割", dict(err=.2, shape="early")),
                    ("出始め0.8〜出終わり1.2", dict(low=.8, high=1.2)), ("出始め0.4〜出終わり1.6", dict(low=.4, high=1.6)), ("最後も見込みで止める", dict(end="stop")), ("残りを見て分ける", dict(end="watch")),
                    ("2回目だけ終わりほど急", dict(k2=dict(shape="late"))), ("2回目だけ始めが急", dict(k2=dict(shape="early"))), ("2回目だけ0.8〜1.2", dict(k2=dict(low=.8, high=1.2)))]:
        out["variants"][name] = study(name, **k)
    wcsv(RES / "gap_by_setting.csv", ["setting", "first_only", "first_only_half", "same", "same_half", "back", "back_half"], rows)
    # 4. ほかの注ぎ方
    ways = [("2回とも同じ順に1回", SAME, SAME), ("2回目を逆の順に1回", SAME, BACK), ("2回目だけ折り返し2回", SAME, turn_order(2)), ("2回目だけ、杯5からの折り返し2回", SAME, turn_order(2)[5:] + turn_order(2)[:5]), ("2回とも折り返し2回", turn_order(2), turn_order(2))]
    out["ways"] = {}
    for n, o1, o2 in ways:
        out["ways"][n] = {}
        for s in SHAPES:
            g = gap(*two_pots(z, o2, first=o1, shape=s)); out["ways"][n][s] = [float(g.mean()), float(half_width(g))]
    wcsv(RES / "other_ways.csv", ["way"] + [f"{s}{t}" for s in SHAPES for t in ("", "_half")], [[n] + [v for s in SHAPES for v in d[s]] for n, d in out["ways"].items()])
    # 5. どの杯がいちばん薄い・濃いか、杯ごとの濃さ
    out["which_cup"] = {}; out["no_error_cups"] = {}; rr = []
    for s in SHAPES:
        for n, o in (("same", SAME), ("back", BACK)):
            a, c = two_pots(z, o, shape=s); d = c / a
            thin = [float((d.argmin(1) == i).mean() * 100) for i in range(5)]; thick = [float((d.argmax(1) == i).mean() * 100) for i in range(5)]
            out["which_cup"][f"{s}_{n}"] = {"thinnest_percent": thin, "darkest_percent": thick}
            a, c = two_pots(NO_ERR, o, shape=s, err=0.0); p = (c / a)[0]; p = p / p.mean(); out["no_error_cups"][f"{s}_{n}"] = p
            rr += [[s, n, i + 1, p[i], thin[i], thick[i]] for i in range(5)]
    wcsv(RES / "cup_by_cup.csv", ["shape", "second_order", "cup", "dark_no_error", "thinnest_percent", "darkest_percent"], rr)
    # 6. 1滴ずつの作りとの照らし合わせ
    out["drop_check_max"] = {n: max(abs(drop_by_drop(z[r], o) - float(gap(*two_pots(z[r:r + 1], o))[0])) for r in range(6)) for n, o in (("same", SAME), ("back", BACK))}
    wcsv(DATA / "first_1000_runs.csv", ["run", "first_only", "same", "back"], [[i + 1] + list(v) for i, v in enumerate(x[:1000])])
    (RES / "a4094_main.json").write_text(json.dumps(tidy(out), ensure_ascii=False, indent=1))

    # 図1：ぶれなしの杯ごとの濃さ
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.3), sharey=True)
    for a, s in zip(ax, SHAPES):
        for n, col, mk, t in (("same", BLUE, "o", "2回とも同じ順"), ("back", ORANGE, "s", "2回目を逆の順")):
            p = out["no_error_cups"][f"{s}_{n}"]; a.plot(range(1, 6), p, mk + "-", color=col, lw=2, ms=7, label=f"{t}（開き{round_half_up(p.max() / p.min(), 2):.2f}倍）")
        a.axhline(1, color=INK, lw=.8, ls=":"); a.set_title(SHAPE_NAMES[s]); a.set_xticks(range(1, 6), [f"杯{i}" for i in range(1, 6)]); a.set_ylim(.6, 1.65); a.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax[0].set_ylabel("2回分を合わせた濃さ（5杯の平均を1）")
    fig.suptitle("逆の順にすると開きは縮むが、1倍の線には乗らない（ぶれなし、2回目の濃さ0.6）", y=1.0, fontsize=13); fig.tight_layout(); save(fig, "a4094_cups_no_error.png", SRC)
    # 図2：2回目の濃さ
    fig, a = plt.subplots(figsize=(8.8, 4.9))
    for j, (col, t) in enumerate(((BLUE, "同じ順"), (ORANGE, "逆の順"))):
        for s, ls in zip(SHAPES, ("-", "--", ":")):
            a.plot(ws, sweep[s][:, j], ls, color=col, lw=2.2, label=f"{t}・{SHAPE_NAMES[s]}")
    a.axvline(WEAK, color=INK, lw=.8, ls=":"); a.text(.61, 2.06, "0.6（主な値）", fontsize=9.5); a.axhline(1, color=INK, lw=.8, ls=":")
    a.set_xlabel("2回目のお茶の濃さ（1回目を1とする）"); a.set_ylabel("濃さの開き（倍、20,000回の平均）"); a.set_ylim(.95, 2.12); a.set_xlim(.1, 1.5)
    a.legend(frameon=False, fontsize=9.5, loc="center left", bbox_to_anchor=(1.0, .5)); a.set_title("2回目が1回目の濃さに近いほど、逆の順で開きが縮む")
    save(fig, "a4094_by_second_dark.png", SRC)
    # 図3：いちばん薄い杯・濃い杯（逆の順）
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.2), sharey=True)
    for a, s in zip(ax, SHAPES):
        w = out["which_cup"][f"{s}_back"]
        for j, (key, t, al) in enumerate((("thinnest_percent", "いちばん薄い杯になった回", .45), ("darkest_percent", "いちばん濃い杯になった回", 1.0))):
            b = a.bar(np.arange(5) + (j - .5) * .4, w[key], .38, color=ORANGE, alpha=al, label=t)
            for i, v in enumerate(w[key]):
                a.text(i + (j - .5) * .4, v + 1.2, f"{round_half_up(v, 0):.0f}", ha="center", fontsize=8.5)
        a.set_title(SHAPE_NAMES[s]); a.set_xticks(range(5), [f"杯{i + 1}" for i in range(5)]); a.set_ylim(0, 108)
    ax[0].set_ylabel("回の割合（%）"); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, .95), fontsize=10)
    fig.suptitle("2回目を逆の順にしたとき、いちばん薄い杯・濃い杯はどれか（ぶれ1割、20,000回）", y=1.0, fontsize=13); fig.tight_layout(rect=(0, 0, 1, .95)); save(fig, "a4094_which_cup.png", SRC)


if __name__ == "__main__":
    main()
