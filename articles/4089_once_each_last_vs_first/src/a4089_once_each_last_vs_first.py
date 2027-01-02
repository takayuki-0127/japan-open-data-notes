"""記事4089：5つの杯へ順に1回ずつ注ぎ切り、最後の杯が最初の杯の何倍の濃さになるかを、式と20,000回の数えで出す"""
import csv, json, time
from common import *

NO = 4089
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


def last_first(z, n=CUPS, **k):
    """回ごとの、最後の杯÷最初の杯と、量の開き。お茶の入らない杯がある回は除く（除いた数も返す）"""
    a, c = pour(z, repeat_order(1, n), n, **k); ok = a.min(1) > 1e-9; a, c = a[ok], c[ok]; d = c / a
    return d[:, -1] / d[:, 0], a.max(1) / a.min(1), gap(a, c), int((~ok).sum())


def exact(n=CUPS, **k):
    d = plain(repeat_order(1, n), n, **k); return float(d[-1] / d[0])


def main():
    t0 = time.time(); z = draw(gen()); out = {"by_shape": {}}; rows = []; vrows = []
    zs = [draw(remake(j)) for j in range(1, 6)]
    for name, k in SHAPE_OPT:
        x, q, g, no = last_first(z, **k); again = [float(last_first(w, **k)[0].mean()) for w in zs]
        out["by_shape"][name] = {"formula": exact(**k), "cups_formula": plain(repeat_order(1), **k), "counted": stat(x), "gap": stat(g),
                                 "remake": again, "remake_low": min(again), "remake_high": max(again),
                                 "q10_50_90": np.quantile(x, (.1, .5, .9)), "amount_gap": stat(q), "empty_runs": no}
        rows += [[name, n, exact(n, **k)] for n in (2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 40, 80)]
    write_csv(RES / "by_cups.csv", ["形", "杯の数", "最後÷最初（式）"], rows)
    write_csv(DATA / "cups.csv", ["形"] + ["杯%d" % i for i in range(1, 6)], [[n, *out["by_shape"][n]["cups_formula"]] for n, _ in SHAPE_OPT])
    pot = [[l, 2 - l] + [exact(low=l, high=2 - l, **k) for _, k in SHAPE_OPT] for l in (.9, .8, .6, .4)]
    write_csv(RES / "by_start_end.csv", ["出始め", "出終わり"] + [n for n, _ in SHAPE_OPT], pot)
    bend = [[n, b, exact(bend=b, **k)] for n, k in SHAPE_OPT[1:] for b in (1.1, 2.2, 4.4)]
    write_csv(RES / "by_bend.csv", ["形", "曲がりの強さ", "最後÷最初（式）"], bend)
    for sn, sk in SHAPE_OPT:
        for en, ek in (("ぶれ5%", dict(err=.05)), ("ぶれ1割", {}), ("ぶれ2割", dict(err=.2)), ("ぶれ3割", dict(err=.3)), ("最後も見込みの量で止める", dict(end="stop")), ("残りを見て分ける", dict(end="watch"))):
            x, q, g, no = last_first(z, **sk, **ek); s = stat(x); p = np.quantile(x, (.1, .9))
            vrows.append([sn, en, s["mean"], s["half"], *p, q.mean(), no])
    write_csv(RES / "variants.csv", ["形", "変えた決まり", "最後÷最初の平均", "平均の幅（±）", "10%点", "90%点", "量の開きの平均", "お茶の入らない杯が出て除いた回"], vrows)

    v = np.linspace(0, 1, 201); fig, ax = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for a, (n, k) in zip(ax, SHAPE_OPT):
        d = plain(repeat_order(1), **k)
        a.bar(np.arange(5) * 80 + 40, d, width=74, color=BLUE, label="杯にたまった濃さ"); a.plot(v * 400, dark(v, **k), color=BROWN, lw=2.4, label="急須から出る瞬間の濃さ")
        for i, y in enumerate(d): a.text(i * 80 + 40, .06, "%.2f" % round_half_up(y, 2), ha="center", color="white", fontsize=10)
        a.set_title("%s\n最後の杯は最初の杯の%.2f倍" % (n, round_half_up(d[-1] / d[0], 2)), fontsize=11.5)
        a.set_xticks(np.arange(5) * 80 + 40); a.set_xticklabels(["杯%d" % i for i in range(1, 6)]); a.set_xlabel("注いだ順（1杯80ml）"); a.set_ylim(0, 1.75)
    ax[0].set_ylabel("濃さ（全部の平均を1とする）"); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.05))
    fig.tight_layout(); save(fig, "a4089_cups_and_flow.png", SOURCE + "。ぶれなし（式の値）", y=-.07)

    fig, ax = plt.subplots(figsize=(8, 4.3)); ns = np.arange(2, 81)
    for (n, k), ls in zip(SHAPE_OPT, ("-", "--", ":")):
        y = [exact(int(m), **k) for m in ns]; ax.plot(ns, y, ls, color=BLUE, lw=2, label=n); ax.plot([5], [exact(**k)], "o", color=BLUE)
    ax.axhline(HIGH / LOW, color=INK, ls=(0, (1, 2)), lw=1.2); ax.text(80, HIGH / LOW + .015, "急須の出終わり÷出始め 2.33倍", ha="right", fontsize=9.5)
    ax.set_ylim(1, 2.45); ax.set_xlim(0, 82); ax.set_xlabel("杯の数（400mlを等分）"); ax.set_ylabel("最後の杯の濃さ÷最初の杯の濃さ（倍）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("杯を増やすほど、急須の出始めと出終わりの比に近づく"); save(fig, "a4089_by_cups.png", SOURCE + "。ぶれなし（式の値）。丸は5杯")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4)); x, q, _, _ = last_first(z)
    b = np.arange(1, 2.6, .02)
    for a, y, t in ((ax[0], x, "最後の杯の濃さ÷最初の杯の濃さ"), (ax[1], q, "量のいちばん多い杯÷少ない杯")):
        a.hist(y, bins=b, color=BLUE, weights=np.full(len(y), 100 / len(y))); a.axvline(y.mean(), color=INK, lw=1.2, ls="--")
        a.set_title("%s\n平均%.2f倍（点線）" % (t, round_half_up(y.mean(), 2)), fontsize=11.5); a.set_xlabel("倍"); a.set_ylabel("回の割合（%）")
    fig.tight_layout(); out["amount_gap_over_drawn_pct"] = float((q >= b[-1]).mean() * 100)
    save(fig, "a4089_dark_vs_amount.png", SOURCE + "。まっすぐな形、ぶれ1割、20,000回。右の図で%.2f倍以上の%.2f%%の回は描いていない" % (b[-1], round_half_up((q >= b[-1]).mean() * 100, 2)))
    finish(out, t0)


if __name__ == "__main__":
    main()
