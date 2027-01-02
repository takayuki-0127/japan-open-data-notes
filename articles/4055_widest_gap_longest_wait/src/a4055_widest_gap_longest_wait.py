"""4055 となりの線との間がいちばん広い所は、付いた時刻の間もいちばん長い所なのか？
潮が止まった浜と1時間に25cm下がる浜で、合うのは何%ずつなのか？（波の跡の線）

共通の場（場の種4053）の波を2時間（900波）見て、線が4本以上残った回で、高さの間がいちばん広い所と、
付いた時刻の間がいちばん長い所が同じかを数える。でたらめに1か所選んだときの見込みと並べる。
"""
import csv, json, time
from common import *

NO = 4055
SRC = "出典：作成者が置いた架空の砂の浜（記事4055。乱数の種 4055）"
COLS = ["same_pct", "random_pct", "same_minus_random_pt", "widest_is_top_pct", "longest_is_top_pct", "enough_lines_pct", "same_if_ties_count_pct", "longest_tied_pct",
        "wait_order_of_widest", "gaps", "width_of_longest_wait_over_widest_pct"] + [f"widest_at_{i}" for i in (1, 2, 3, 4, "5plus")] + [f"longest_at_{i}" for i in (1, 2, 3, 4, "5plus")] + [f"widest_wait_order_{i}" for i in (1, 2, 3, "4plus")]


SHAPE_LABEL = [("long", "右に長い形"), ("sym", "左右対称の形"), ("longer", "とくに右に長い形")]


def gen(seed=None, sub=1):
    """乱数。主な値は [記事番号, 1]、作り直しは [記事番号×100＋1〜5, 1]"""
    return np.random.default_rng([NO if seed is None else NO * 100 + seed, sub])


def split(runs, size=1000):
    return [size] * (runs // size) + ([runs % size] if runs % size else [])


def tidy(v, nd=4):
    """書き出す前に、小数4桁に四捨五入する"""
    if isinstance(v, dict):
        return {k: tidy(x, nd) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [tidy(x, nd) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round_half_up(v, nd)
    return v


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        for r in rows:
            w.writerow(tidy(list(r)))


def one_by_one(z):
    """照らし合わせ用の別の作り：波を1つずつ来させ、届いた線を一覧から消す。残った波の番号（0から）と、波ごとの線の数"""
    left, count = [], []
    for i, h in enumerate(z):
        while left and z[left[-1]] <= h:
            left.pop()
        left.append(i); count.append(len(left))
    return left, count


def cross_check(falls, runs=300):
    """別の作りと、残る波の番号が食い違った回の数（形3つ×潮）"""
    e = base_waves(gen(None, 9), runs, 900); bad = 0
    for s in SHAPES:
        for v in falls:
            z = reached(e, v, s); K = remains(z)
            bad += sum(one_by_one(z[i].tolist())[0] != np.flatnonzero(K[i]).tolist() for i in range(runs))
    return {"cases": len(SHAPES) * len(falls) * runs, "mismatch": bad}


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(tidy(out), f, ensure_ascii=False, indent=1)


def run(fn, waves, runs=RUNS, seed=None, sub=1, keep=0.0, **kw):
    """回ごとの値の表。決まりを変えても、同じ種の始めから引き直す"""
    r = gen(seed, sub)
    return np.concatenate([fn(base_waves(r, m, waves, keep), **kw) for m in split(runs)])


def summary(a):
    ok = [a[~np.isnan(a[:, j]), j] for j in range(a.shape[1])]
    return {"mean": [x.mean() for x in ok], "half_width": [half_width(x) for x in ok]}


def remake(fn, waves, **kw):
    s = np.array([summary(run(fn, waves, seed=q, **kw))["mean"] for q in range(1, 6)])
    return {"low": s.min(0), "high": s.max(0)}


def match(e, least=4, **k):
    """回ごとの値。線が least 本に足りない回は、足りた印のほかを空にする"""
    z = reached(e, **k); K = remains(z); r = np.full((len(z), len(COLS)), np.nan)
    for i in range(len(z)):
        j = np.flatnonzero(K[i]); r[i, 5] = 100.0 * (len(j) >= least)
        if len(j) < least:
            continue
        a = -np.diff(z[i, j]); b = np.diff(j); p, q = int(a.argmax()), int(b.argmax()); n = len(a)
        order = int((b > b[p]).sum()) + 1
        r[i, :5] = [100.0 * (p == q), 100 / n, 100.0 * (p == q) - 100 / n, 100.0 * (p == 0), 100.0 * (q == 0)]
        r[i, 6:11] = [100.0 * (b[p] == b[q]), 100.0 * ((b == b[q]).sum() > 1), order, n, 100 * a[q] / a[p]]
        r[i, 11:16] = [100.0 * (min(p, 4) == s) for s in range(5)]; r[i, 16:21] = [100.0 * (min(q, 4) == s) for s in range(5)]
        r[i, 21:25] = [100.0 * (min(order, 4) == s) for s in (1, 2, 3, 4)]
    return r


def named(s):
    return {k: dict(zip(COLS, v)) for k, v in s.items()}


def main():
    t0 = time.time(); out = {"field_check": check_field()}
    TIDE = [("still", 0.0, "止まった潮", BLUE), ("fall25", 25.0, "25cm下がる潮", ORANGE)]
    for key, v, *_ in TIDE:
        out[key] = {s: {**named(summary(run(match, 900, fall=v, shape=s))), "remake": named(remake(match, 900, fall=v, shape=s))} for s in SHAPES}
    V = [("止まった潮 かたまって来る波（0.9）", dict(keep=.9)), ("25cm下がる潮 かたまって来る波（0.9）", dict(keep=.9, fall=25.)), ("50cm下がる潮", dict(fall=50.)),
         ("止まった潮 線3本以上", dict(least=3)), ("25cm下がる潮 線3本以上", dict(least=3, fall=25.)), ("止まった潮 1時間", dict(waves=450)), ("25cm下がる潮 1時間", dict(waves=450, fall=25.)),
         ("止まった潮 4時間", dict(waves=1800)), ("25cm下がる潮 4時間", dict(waves=1800, fall=25.)),
         ("50cm下がる潮 とくに右に長い形", dict(fall=50., shape="longer")), ("止まった潮 かたまり0.9・とくに右に長い形", dict(keep=.9, shape="longer")), ("25cm下がる潮 かたまり0.9・とくに右に長い形", dict(keep=.9, fall=25., shape="longer"))]
    out["variants"] = {}
    for name, kw in V:
        kw = dict(kw); w = kw.pop("waves", 900); out["variants"][name] = named(summary(run(match, w, **kw)))
    # とくに右に長い形の向きは、別の種の4万回でも見る
    out["longer_40000"] = {n: named(summary(run(match, 900, runs=40000, sub=2, shape="longer", **kw))) for n, kw in [("止まった潮", {}), ("25cm下がる潮", dict(fall=25.)), ("50cm下がる潮", dict(fall=50.)),
        ("止まった潮 かたまって来る波（0.9）", dict(keep=.9)), ("25cm下がる潮 かたまって来る波（0.9）", dict(keep=.9, fall=25.))]}
    out["cross_check"] = cross_check((0.0, 25.0))

    # 1回の浜：いちばん長い時刻の間が上から1番目と2番目の間で、いちばん広い間が別の所にある最初の回（止まった潮）
    e = base_waves(gen(), 1000, 900); z = reached(e); K = remains(z)
    for i in range(1000):
        j = np.flatnonzero(K[i])
        if len(j) == 7:
            a, b = -np.diff(z[i, j]), np.diff(j)
            if b.argmax() == 0 and a.argmax() not in (0, 5):
                break
    p, q = int(a.argmax()), int(b.argmax())
    out["one_run"] = {"run": i + 1, "lines": len(j), "widest_between": [p + 1, p + 2], "widest_cm": a[p], "widest_wait_min": b[p] * 8 / 60, "longest_between": [q + 1, q + 2], "longest_cm": a[q], "longest_wait_min": b[q] * 8 / 60}
    dump(out)

    rows = []
    for key, v, name, _ in TIDE:
        for s in SHAPES:
            x = out[key][s]; m, h, lo, hi = x["mean"], x["half_width"], x["remake"]["low"], x["remake"]["high"]
            rows.append([name + " " + SHAPE_NAMES[s], m["same_pct"], h["same_pct"], lo["same_pct"], hi["same_pct"], m["random_pct"], m["same_minus_random_pt"], h["same_minus_random_pt"], lo["same_minus_random_pt"], hi["same_minus_random_pt"], m["enough_lines_pct"]])
    for name, x in out["variants"].items():
        m, h = x["mean"], x["half_width"]; rows.append([name, m["same_pct"], h["same_pct"], None, None, m["random_pct"], m["same_minus_random_pt"], h["same_minus_random_pt"], None, None, m["enough_lines_pct"]])
    wcsv(RES / "same_place.csv", ["置き方", "合う_%", "合う_±", "合う_作り直し小", "合う_作り直し大", "でたらめ_%", "合うーでたらめ_ポイント", "差_±", "差_作り直し小", "差_作り直し大", "線が足りる回_%"], rows)
    wcsv(RES / "longer_shape_40000.csv", ["置き方（とくに右に長い形、4万回）", "合う_%", "でたらめ_%", "合うーでたらめ_ポイント", "差_±"],
         [[n, x["mean"]["same_pct"], x["mean"]["random_pct"], x["mean"]["same_minus_random_pt"], x["half_width"]["same_minus_random_pt"]] for n, x in out["longer_40000"].items()])
    rows = []
    for key, v, name, _ in TIDE:
        for s in SHAPES:
            m = out[key][s]["mean"]
            for w, lab in (("widest", "高さの間がいちばん広い所"), ("longest", "時刻の間がいちばん長い所")):
                rows.append([name, SHAPE_NAMES[s], lab] + [m[f"{w}_at_{i}"] for i in (1, 2, 3, 4, "5plus")])
    wcsv(RES / "where_from_top.csv", ["潮", "波の形", "何の所か", "上から1番目_%", "2番目_%", "3番目_%", "4番目_%", "5番目から下_%"], rows)
    wcsv(DATA / "one_run_lines.csv", ["上から何本目", "波の番号", "付いた時刻_分", "高さ_cm", "すぐ下の線との高さの間_cm", "すぐ下の線との時刻の間_分"],
         [[n + 1, int(j[n]) + 1, (j[n] + 1) * 8 / 60, z[i, j[n]]] + ([a[n], b[n] * 8 / 60] if n < len(a) else [None, None]) for n in range(len(j))])

    t = np.arange(1, 901) * 8 / 60
    fig, ax = plt.subplots(figsize=(9, 4.8)); ax.plot(t, z[i], ".", color=LIGHT, ms=3)
    for n in j:
        ax.plot([t[n], 124], [z[i, n]] * 2, color=BLUE, lw=1.6)
    ax.annotate("", (127, z[i, j[p]]), (127, z[i, j[p + 1]]), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.4, shrinkA=0, shrinkB=0))
    ax.text(129, (z[i, j[p]] + z[i, j[p + 1]]) / 2, f"いちばん広い間\n{a[p]:.0f}cm・{b[p] * 8}秒", va="center", fontsize=10)
    y = z[i, j[0]] + 5
    ax.annotate("", (t[j[0]], y), (t[j[1]], y), arrowprops=dict(arrowstyle="<->", color=INK, lw=1.4, shrinkA=0, shrinkB=0))
    ax.text((t[j[0]] + t[j[1]]) / 2, y + 2, f"いちばん長い待ち {b[q] * 8 / 60:.0f}分（高さの間は{a[q]:.0f}cm）", ha="center", va="bottom", fontsize=10)
    ax.set_xlim(0, 160); ax.set_xticks(range(0, 121, 20)); ax.set_ylim(0, y + 14); ax.set_xlabel("見始めてからの時刻（分）"); ax.set_ylabel("高さ（cm、見始めの水面が0）")
    ax.set_title("いちばん広い間と、いちばん長く待った間は別の所（止まった潮の1回）")
    save(fig, "a4055_one_run_map.png", SRC + f"。点＝波の先、横線＝残る線。線が7本で、長い待ちが上の2本の間にあり、広い間が途中にある最初の回（{i + 1}回目）")

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for c, (key, v, name, col) in enumerate(TIDE):
        for n, s in enumerate(SHAPES):
            x = n + (c - .5) * .36; m, h = out[key][s]["mean"], out[key][s]["half_width"]
            ax.bar(x, m["same_pct"], .32, color=col, yerr=h["same_pct"], ecolor=INK, capsize=3, label=name if n == 0 else None)
            ax.plot([x - .17, x + .17], [m["random_pct"]] * 2, color=GRAY, lw=3, label="でたらめに1か所選ぶとき" if n + c == 0 else None)
            ax.text(x, m["same_pct"] + h["same_pct"] + .4 if abs(m["same_pct"] + h["same_pct"] + 1 - m["random_pct"]) > 1.2 else m["random_pct"] + .5, f"{round_half_up(m['same_pct'], 1)}%", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in SHAPE_LABEL]); ax.set_ylim(0, 27); ax.set_ylabel("いちばん広い所＝いちばん長く待った所（%）")
    ax.set_title("でたらめより低いか高いかは、波の高さの形で変わる"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    save(fig, "a4055_same_place_by_shape.png", SRC + "。2時間後に線が4本以上残った回。縦の線は±1.96×標準誤差")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, (key, v, name, col) in zip(axes, TIDE):
        m = out[key]["long"]["mean"]; ks = (1, 2, 3, 4, "5plus")
        ax.bar(np.arange(5) - .2, [m[f"longest_at_{k}"] for k in ks], .38, color=col, label="時刻の間がいちばん長い所"); ax.bar(np.arange(5) + .2, [m[f"widest_at_{k}"] for k in ks], .38, color=col, alpha=.4, label="高さの間がいちばん広い所")
        for n, k in enumerate(ks):
            for d, w in ((-.2, "longest"), (.2, "widest")):
                ax.text(n + d, m[f"{w}_at_{k}"] + 1, f"{m[f'{w}_at_{k}']:.0f}", ha="center", fontsize=9)
        ax.set_xticks(range(5)); ax.set_xticklabels(["1番目", "2番目", "3番目", "4番目", "5番目\nから下"]); ax.set_xlabel("上から何番目の間か（1番目＝上の2本の間）"); ax.set_title(name, fontsize=12); ax.set_ylim(0, 75); ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("回の割合（%）"); fig.suptitle("長く待った間は上に寄り、広い間は散らばる（右に長い形）", y=1.0)
    save(fig, "a4055_where_from_top.png", SRC + "。線が4本以上残った回", y=-0.05)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
