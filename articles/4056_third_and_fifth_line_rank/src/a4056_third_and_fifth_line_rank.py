"""4056 上から3番目・5番目の線は、2時間に来た900の波の中で、本当は何番目に高くのぼった波なのか？
潮が止まった浜と、1時間に25cm・50cm下がる浜ではどうか？（波の跡の線）

共通の場（場の種4053）の波を2時間（900波）見る。線を付けた波が、波の先の高さで900のうち何番目かを数える。
止まった潮は「高い方から k 番目の波が残る割合は 1/k で、互いに関係なく決まる」式でも出す。
"""
import csv, json, time
from common import *

NO = 4056
SRC = "出典：作成者が置いた架空の砂の浜（記事4056。乱数の種 4056）"
BIG = 40000                    # 主な値の回数（種 [4056, 2]）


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


def ranks(e, **k):
    """上から2・3・4・5番目の線を付けた波の、本当の順（足りなければ空）。続けて、高い方から5つの波のうち残る数"""
    z = reached(e, **k); K = remains(z); R = np.full((len(z), 5), np.nan)
    for i in range(len(z)):
        j = np.flatnonzero(K[i])
        for c, q in enumerate((2, 3, 4, 5)):
            if len(j) >= q:
                R[i, c] = (z[i] > z[i, j[q - 1]]).sum() + 1
        R[i, 4] = (z[i, j] >= np.partition(z[i], -5)[-5]).sum()
    return R


def q_at(x, q):
    return float(np.quantile(x[~np.isnan(x)], q, method="inverted_cdf"))


def describe(R):
    five = R[~np.isnan(R[:, 3]), 3]; three = R[~np.isnan(R[:, 1]), 1]
    return {"median_2_3_4_5": [q_at(R[:, c], .5) for c in range(4)], "third_q10_q90": [q_at(R[:, 1], .1), q_at(R[:, 1], .9)], "fifth_q10_q90": [q_at(R[:, 3], .1), q_at(R[:, 3], .9)],
            "third_is_3rd_pct": 100 * (three == 3).mean(), "fifth_is_5th_pct": 100 * (five == 5).mean(), "fifth_within_10_pct": 100 * (five <= 10).mean(), "fifth_after_100_pct": 100 * (five > 100).mean(),
            "top5_waves_left": R[:, 4].mean(), "five_lines_pct": 100 * (~np.isnan(R[:, 3])).mean()}


def by_formula(waves=900):
    """止まった潮：高い方から k 番目の波は、ほかと関係なく 1/k で残る。q 番目の線が k 番目の波である確率を足し上げる"""
    have = np.zeros(6); have[0] = 1.0; hit = np.zeros((6, waves + 1))      # have[m]＝ここまでに m 本残っている確率
    for k in range(1, waves + 1):
        for q in range(1, 6):
            hit[q, k] = have[q - 1] / k
        have[1:5] = have[1:5] * (1 - 1 / k) + have[:4] / k; have[0] *= 1 - 1 / k
    r = {}
    for q in (2, 3, 4, 5):
        c = np.cumsum(hit[q]); tot = c[-1]
        r[str(q)] = {"median": int(np.searchsorted(c, tot * .5)), "q10": int(np.searchsorted(c, tot * .1)), "q90": int(np.searchsorted(c, tot * .9)), "have_line_pct": 100 * tot, "within_10_pct": 100 * c[10] / tot}
    return r, hit


def main():
    t0 = time.time(); out = {"field_check": check_field()}
    f, hit = by_formula(); out["formula_still"] = f; out["formula_still_by_waves"] = {str(w): by_formula(w)[0] for w in (450, 1800)}
    out["formula_top5_waves_left"] = line_count_by_formula(5)
    TIDE = [("still", 0.0, "止まった潮"), ("fall25", 25.0, "25cm下がる潮"), ("fall50", 50.0, "50cm下がる潮")]
    big = {}
    for key, v, _ in TIDE:
        R = run(ranks, 900, runs=BIG, sub=2, fall=v); big[key] = R
        rm = [describe(run(ranks, 900, seed=q, fall=v)) for q in range(1, 6)]
        out[key] = {"runs_40000": describe(R), "runs_4000": describe(run(ranks, 900, fall=v)), "remake": {k: [np.min([np.atleast_1d(x[k]) for x in rm], 0), np.max([np.atleast_1d(x[k]) for x in rm], 0)] for k in rm[0]}}
        out[key]["shapes_40000"] = {s: describe(run(ranks, 900, runs=BIG, sub=2, fall=v, shape=s)) for s in ("sym", "longer")}
        out[key]["clump09_40000"] = describe(run(ranks, 900, runs=BIG, sub=2, fall=v, keep=.9))
    out["variants_4000"] = {n: describe(run(ranks, w, **kw)) for n, w, kw in [
        ("止まった潮 似る強さ0.7", 900, dict(keep=.7)), ("止まった潮 似る強さ0.9", 900, dict(keep=.9)), ("25cm下がる潮 左右対称の形", 900, dict(fall=25., shape="sym")),
        ("25cm下がる潮 とくに右に長い形", 900, dict(fall=25., shape="longer")), ("止まった潮 1時間", 450, {}), ("止まった潮 4時間", 1800, {}), ("25cm下がる潮 1時間", 450, dict(fall=25.)), ("25cm下がる潮 4時間", 1800, dict(fall=25.))]}
    # とくに右に長い形で、潮が下がると5番目の線の順がどちらへ動くかを、別の種10通り（4,000回ずつ）でも見る
    t = np.array([[q_at(run(ranks, 900, seed=q, fall=v, shape="longer")[:, 3], .5) for v in (0.0, 25.0, 50.0)] for q in range(1, 11)])
    out["longer_ten_seeds"] = {"fifth_median_low": t.min(0), "fifth_median_high": t.max(0), "fifth_median_mean": t.mean(0), "seeds_25_above_still": int((t[:, 1] > t[:, 0]).sum()), "seeds_50_above_still": int((t[:, 2] > t[:, 0]).sum())}
    wcsv(RES / "longer_shape_ten_seeds.csv", ["種の番号", "止まった潮_5番目の線_真ん中", "25cm下がる潮_5番目の線_真ん中", "50cm下がる潮_5番目の線_真ん中"], [[405600 + q + 1] + list(t[q]) for q in range(10)])
    out["cross_check"] = cross_check((0.0, 25.0, 50.0))

    # 1回の浜：25cm下がる潮で、3番目の線が6番目・5番目の線が33番目あたり（4万回の真ん中の値のそば）の最初の回
    e = base_waves(gen(None, 2), 1000, 900); z = reached(e, 25.0); K = remains(z); R = big["fall25"]
    m3, m5 = out["fall25"]["runs_40000"]["median_2_3_4_5"][1], out["fall25"]["runs_40000"]["median_2_3_4_5"][3]
    i = int(np.flatnonzero((R[:1000, 1] == m3) & (np.abs(R[:1000, 3] - m5) <= 3))[0]); j = np.flatnonzero(K[i]); place = [int((z[i] > z[i, n]).sum()) + 1 for n in j]
    out["one_run"] = {"run": i + 1, "lines": len(j), "real_order_of_lines": place}
    dump(out)

    rows = []
    for key, v, name in TIDE:
        for lab, d in [("右に長い形", out[key]["runs_40000"]), ("左右対称の形", out[key]["shapes_40000"]["sym"]), ("とくに右に長い形", out[key]["shapes_40000"]["longer"]), ("かたまって来る波（右に長い形）", out[key]["clump09_40000"])]:
            rows.append([name, lab] + d["median_2_3_4_5"] + d["third_q10_q90"] + d["fifth_q10_q90"] + [d["fifth_within_10_pct"], d["fifth_after_100_pct"], d["top5_waves_left"], d["five_lines_pct"]])
    wcsv(RES / "real_order_40000.csv", ["潮", "波の形"] + [f"上から{q}番目の線_真ん中" for q in (2, 3, 4, 5)] + ["3番目_10%点", "3番目_90%点", "5番目_10%点", "5番目_90%点", "5番目が10番目までの波_%", "5番目が101番目から後の波_%", "高い方から5つの波のうち残る数", "線が5本以上の回_%"], rows)
    X = np.arange(1, 901); cum = {}
    for key, v, name in TIDE:
        for c, q in ((1, 3), (3, 5)):
            x = big[key][:, c]; x = x[~np.isnan(x)]; cum[key, q] = np.array([(x <= k).mean() * 100 for k in X])
    fm = {q: 100 * np.cumsum(hit[q])[1:] / hit[q].sum() for q in (3, 5)}
    wcsv(DATA / "order_cumulative.csv", ["本当の順"] + [f"{n}_{q}番目の線_%" for _, _, n in TIDE for q in (3, 5)] + ["式_止まった潮_3番目の線_%", "式_止まった潮_5番目の線_%"],
         [[int(k)] + [cum[key, q][k - 1] for key, _, _ in TIDE for q in (3, 5)] + [fm[3][k - 1], fm[5][k - 1]] for k in X])
    wcsv(DATA / "one_run_lines.csv", ["上から何本目", "波の番号", "付いた時刻_分", "高さ_cm", "本当の順"], [[n + 1, int(w) + 1, (w + 1) * 8 / 60, z[i, w], place[n]] for n, w in enumerate(j)])

    t = np.arange(1, 901) * 8 / 60
    fig, ax = plt.subplots(figsize=(9, 5.2)); ax.plot(t, z[i], ".", color=LIGHT, ms=3); up = z[i] > z[i, j[4]]
    ax.plot(t[up & ~K[i]], z[i, up & ~K[i]], "o", color=LIGHT, ms=5, mec=INK, mew=.5, label="5本目の線より高くのぼったのに、線が残っていない波"); ax.plot([0, 120], [0, -50], color=INK, lw=1.2, label="水面")
    low = z[i, j[0]] + 100
    for n, w in enumerate(j[:5]):
        ax.plot([t[w], 124], [z[i, w]] * 2, color=ORANGE, lw=2 if n in (2, 4) else 1.2); y = min(z[i, w], low - 6.5); low = y
        ax.text(126, y, f"{n + 1}本目＝本当は{place[n]}番目", va="center", fontsize=9.5, fontweight="bold" if n in (2, 4) else None)
    for w in j[5:]:
        ax.plot([t[w], 124], [z[i, w]] * 2, color=ORANGE, lw=.7)
    ax.set_xlim(0, 160); ax.set_xticks(range(0, 121, 20)); ax.set_xlabel("見始めてからの時刻（分）"); ax.set_ylabel("高さ（cm、見始めの水面が0）"); ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.45, -.12), ncol=2)
    ax.set_title("上から3・5本目の線は、3・5番目に高くのぼった波ではない（25cm下がる潮の1回）", fontsize=12)
    save(fig, "a4056_one_run_map.png", SRC + f"。4万回の真ん中の値に近い最初の回（{i + 1}回目）", y=-0.06)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    for ax, q in zip(axes, (3, 5)):
        for (key, v, name), col, ls in zip(TIDE, (BLUE, ORANGE, ORANGE), ("-", "-", "--")):
            ax.plot(X, cum[key, q], ls, color=col, lw=1.8, label=name)
        ax.plot(X, fm[q], ":", color=INK, lw=1.3, label="式（止まった潮）"); ax.axhline(50, color=GRAY, lw=.8); ax.axvline(q, color=GRAY, lw=.8)
        ax.set_xscale("log"); ax.set_xlim(1, 900); ax.set_xticks([1, 3, 5, 10, 30, 100, 300, 900]); ax.set_xticklabels(["1", "3", "5", "10", "30", "100", "300", "900"]); ax.minorticks_off(); ax.set_ylim(0, 100)
        ax.set_xlabel("本当は何番目に高くのぼった波か"); ax.set_title(f"上から{q}番目の線", fontsize=12)
    axes[0].set_ylabel("その順までに入る回の割合（%）"); axes[1].legend(frameon=False, fontsize=9, loc="upper left"); fig.suptitle("線の順と、本当の順のずれの散らばり（右に長い形、4万回）", y=1.0)
    save(fig, "a4056_order_distribution.png", SRC + "。縦の細い線は、ずれがないときの順")

    fig, ax = plt.subplots(figsize=(9, 4.6))
    for n, (s, name) in enumerate(SHAPE_LABEL):
        for c, ((key, v, tn), col, mk) in enumerate(zip(TIDE, (BLUE, ORANGE, ORANGE), ("o", "o", "s"))):
            d = out[key]["runs_40000"] if s == "long" else out[key]["shapes_40000"][s]; x = n + (c - 1) * .25; m = d["median_2_3_4_5"][3]; a, b = d["fifth_q10_q90"]
            ax.plot([x, x], [a, b], color=col, lw=2, ls="-" if c < 2 else "--"); ax.plot(x, m, mk, color=col, ms=8, mfc=col if c < 2 else "white", mew=1.6, label=tn if n == 0 else None); ax.text(x + .04, m, f"{int(m)}", va="center", fontsize=10)
    ax.set_yscale("log"); ax.set_yticks([5, 10, 30, 100, 300, 900]); ax.set_yticklabels(["5", "10", "30", "100", "300", "900"]); ax.minorticks_off(); ax.set_ylim(4, 1000); ax.axhline(5, color=GRAY, lw=.8)
    ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in SHAPE_LABEL]); ax.set_xlim(-.5, 2.6); ax.set_ylabel("本当の順（目盛りは10倍ごとに同じ幅）"); ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=3)
    ax.set_title("上から5番目の線は、本当は何番目の波か（4万回）")
    save(fig, "a4056_fifth_line_by_shape.png", SRC + "。印＝真ん中の値、縦の線＝10%点〜90%点、横の細い線＝5番目", y=-0.07)
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
