"""4100 お茶が見込みより1割少ないとき、2回くり返して注ぐのと4回くり返して注ぐのとでは、いちばん少ない杯は平均の何割ずつの量なのか？（注ぎ分けの濃さ）

400mlあると思って1回の量を決めたが、本当は360ml。足りないことに気づかず、空になったら終わる。
"""
import csv, json
from common import *

NO = 4100
SRC = "出典：作成者が置いた架空のデータ（記事4100）。見込みの量400ml、杯5つ、1杯80mlをねらう"
R, T = repeat_order, turn_order


def least(z, order, short=.1, **kw):
    """いちばん少ない杯の量÷5杯の平均（回ごと）"""
    a, _ = pour(z, order, tea=1 - short, **kw)
    return a.min(1) / a.mean(1)


def one_by_one(rng, k, runs, tea=360.0):
    """別の作り：別の乱数で、1回ずつ急須の残りを ml で見ながら注ぐ"""
    s = 0.0; plan = 400.0 / (5 * k)
    for _ in range(runs):
        pot = tea; amt = [0.0] * 5
        for j in range(5 * k):
            q = pot if j == 5 * k - 1 else min(pot, plan * max(1 + ERR * rng.standard_normal(), 0))
            amt[j % 5] += q; pot -= q
        s += min(amt) / (sum(amt) / 5)
    return s / runs


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    z = draw(np.random.default_rng([NO, 1])); again = [draw(np.random.default_rng([NO * 100 + q, 1])) for q in range(1, 6)]
    big = {}
    for name, o in (("くり返し2回", R(2)), ("くり返し4回", R(4))):
        rng = np.random.default_rng([NO, 2]); big[name] = float(np.mean([least(draw(rng), o).mean() for _ in range(10)]))
    rows = []
    for name, o in [("くり返し%d回" % k, R(k)) for k in (1, 2, 4, 8)] + [("折り返し2回", T(2)), ("折り返し4回", T(4))]:
        v = least(z, o); rem = [float(least(q, o).mean()) for q in again]; w = least(z, o, end="watch"); f = least(z, o, short=0.)
        rows.append({"way": name, "least_over_mean": float(v.mean()), "half_width": float(half_width(v)), "remake_low": min(rem), "remake_high": max(rem), "runs200k": big.get(name, ""),
                     "plain": float(least(NO_ERR, o, err=0.)[0]), "run_q10": float(np.quantile(v, .1)), "run_q90": float(np.quantile(v, .9)), "least_ml": float(v.mean() * 72),
                     "as_expected_tea": float(f.mean()), "watch": float(w.mean()), "watch_half_width": float(half_width(w))})
    out["main"] = rows
    # 杯ごとの量と濃さ、どの杯がいちばん少ないか
    cups = []
    for name, o in (("くり返し2回", R(2)), ("くり返し4回", R(4)), ("折り返し2回", T(2)), ("折り返し4回", T(4))):
        a, c = pour(z, o, tea=.9); a0, c0 = pour(NO_ERR, o, tea=.9, err=0.); d = c / a; af, cf = pour(z, o); df = cf / af
        cups.append({"way": name, "mean_ml": [float(v) for v in a.mean(0) * 400], "plain_ml": [float(v) for v in a0[0] * 400], "least_cup_pct": [float((a.argmin(1) == i).mean() * 100) for i in range(5)],
                     "dark_mean": [float(v) for v in d.mean(0)], "dark_last_over_first": float((d[:, 4] / d[:, 0]).mean()), "dark_last_over_first_as_expected": float((df[:, 4] / df[:, 0]).mean()),
                     "color_least_over_mean": float((c.min(1) / c.mean(1)).mean())})
    out["cups"] = cups
    # 3つの形：量は変わらず、濃さと色の量だけが変わる
    out["by_shape"] = []
    for s in SHAPES:
        for name, o in (("くり返し2回", R(2)), ("くり返し4回", R(4))):
            a, c = pour(z, o, tea=.9, shape=s); d = c / a; af, cf = pour(z, o, shape=s); df = cf / af
            out["by_shape"].append({"shape": SHAPE_NAMES[s], "way": name, "least_over_mean": float((a.min(1) / a.mean(1)).mean()), "color_least_over_mean": float((c.min(1) / c.mean(1)).mean()),
                                    "dark_last_over_first": float((d[:, 4] / d[:, 0]).mean()), "dark_last_over_first_as_expected": float((df[:, 4] / df[:, 0]).mean())})
    # 足りない量を1%ずつ（0〜30%）
    fine = []
    for q in range(31):
        r = {"short_pct": q}
        for k in (2, 4):
            v = least(z, R(k), q / 100); r["repeat%d" % k] = float(v.mean()); r["repeat%d_plain" % k] = float(least(NO_ERR, R(k), q / 100, err=0.)[0]); r["repeat%d_watch" % k] = float(least(z, R(k), q / 100, end="watch").mean())
            r["repeat%d_remake_low" % k] = float(min(least(w, R(k), q / 100).mean() for w in again)); r["repeat%d_remake_high" % k] = float(max(least(w, R(k), q / 100).mean() for w in again))
        fine.append(r)
    out["by_short"] = fine
    for k in (2, 4):
        v = [r["repeat%d" % k] for r in fine]
        out["turning_points_repeat%d" % k] = [{"short_pct": i, "kind": "谷" if v[i] < v[i - 1] else "山", "value": v[i]} for i in range(1, 30) if (v[i] - v[i - 1]) * (v[i + 1] - v[i]) < 0]
    out["repeat2_over_repeat4_short_pct"] = [r["short_pct"] for r in fine if r["repeat2"] > r["repeat4"]]
    out["robust"] = [{"variant": n, **{"repeat%d" % k: float(least(NO_ERR if kw.get("err") == 0. else z, R(k), **kw).mean()) for k in (1, 2, 4, 8)}} for n, kw in
                     [("主な場（1割少ない・ぶれ1割）", {}), ("ぶれなし（計算）", dict(err=0.)), ("ぶれ5%", dict(err=.05)), ("ぶれ2割", dict(err=.2)), ("見込みどおり", dict(short=0.)), ("5%少ない", dict(short=.05)), ("15%少ない", dict(short=.15)),
                      ("2割少ない", dict(short=.2)), ("2割5分少ない", dict(short=.25)), ("3割少ない", dict(short=.3)), ("1割多い", dict(short=-.1)), ("1割少ないが、残りを見て分ける", dict(end="watch"))]]
    g = np.random.default_rng([NO, 3]); out["one_by_one_check"] = [{"way": "くり返し%d回" % k, "runs": 20000, "least_over_mean": one_by_one(g, k, 20000)} for k in (2, 4)]
    (RES / "a4100_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    h = list(rows[0]); write_csv(RES / "least_cup.csv", h, [[r[c] for c in h] for r in rows]); h = list(fine[0]); write_csv(RES / "by_short.csv", h, [[r[c] for c in h] for r in fine])
    write_csv(DATA / "cup_ml.csv", ["way", "cup", "mean_ml", "plain_ml", "least_cup_pct", "dark_mean"], [[r["way"], i + 1, r["mean_ml"][i], r["plain_ml"][i], r["least_cup_pct"][i], r["dark_mean"][i]] for r in cups for i in range(5)])

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
    for i, r in enumerate(cups[:2]):
        ax[i].bar(range(5), r["mean_ml"], .62, color=[BLUE] * 4 + [PURPLE]); ax[i].plot(range(5), r["plain_ml"], "_", color=INK, ms=30, mew=1.6, label="ぶれなし（計算）"); ax[i].axhline(72, color=INK, ls=":", lw=1, label="5杯の平均72ml")
        for j, v in enumerate(r["mean_ml"]): ax[i].text(j, 4, "%.1f" % round_half_up(v, 1), ha="center", color="white", fontsize=10.5)
        ax[i].set_xticks(range(5)); ax[i].set_xticklabels(["杯%d" % (j + 1) for j in range(5)]); ax[i].set_title(r["way"], fontsize=12); ax[i].set_ylim(0, 98)
    ax[0].set_ylabel("杯の量（ml、20,000回の平均）"); ax[1].legend(frameon=False, loc="upper right", ncol=2, fontsize=9.5); fig.suptitle("お茶が1割少ないと、足りない分は終わりの回の杯に集まる", fontsize=13); fig.tight_layout(); save(fig, "a4100_cup_ml.png", SRC)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True); xs = range(31)
    for i, k in enumerate((2, 4)):
        ax[i].plot(xs, [r["repeat%d" % k] for r in fine], color=BLUE, lw=2.4, label="ぶれ1割（数えた値）"); ax[i].plot(xs, [r["repeat%d_plain" % k] for r in fine], ":", color=INK, lw=1.6, label="ぶれなし（計算）")
        ax[i].plot(xs, [r["repeat%d_watch" % k] for r in fine], color=GREEN, lw=2, label="残りを見て分ける"); ax[i].plot(10, fine[10]["repeat%d" % k], "o", color=PURPLE, ms=9); ax[i].text(10.5, fine[10]["repeat%d" % k] + (.02 if k == 2 else -.045), "%.2f" % round_half_up(fine[10]["repeat%d" % k], 2), fontsize=11)
        ax[i].set_title("くり返し%d回" % k, fontsize=12); ax[i].set_xlabel("見込みより少ない量（%）"); ax[i].set_ylim(.4, 1.04)
    ax[0].set_ylabel("いちばん少ない杯の量÷平均"); ax[1].legend(frameon=False, loc="lower left", fontsize=9.5); fig.suptitle("足りない量が増えても、いちばん少ない杯は減り続けない（丸：1割少ない所）", fontsize=13); fig.tight_layout(); save(fig, "a4100_by_short.png", SRC)
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); k = np.arange(4); r4 = rows[:4]
    for off, key, col, lab in ((-.27, "least_over_mean", BLUE, "1割少ない（気づかず注ぐ）"), (0, "watch", GREEN, "1割少ない（残りを見て分ける）"), (.27, "as_expected_tea", GRAY, "見込みどおりの量がある")):
        v = [r[key] for r in r4]; ax.bar(k + off, v, .25, color=col, label=lab)
        for i, u in enumerate(v): ax.text(i + off, u + .012, "%.2f" % round_half_up(u, 2), ha="center", fontsize=9.5)
    ax.set_xticks(k); ax.set_xticklabels([r["way"] for r in r4]); ax.set_ylim(0, 1.2); ax.set_ylabel("いちばん少ない杯の量÷平均"); ax.legend(frameon=False, loc="upper center", ncol=3, fontsize=9); ax.set_title("分ける回数を増やすか、残りを見て分けると、少ない杯は平均に近づく", fontsize=12.5); fig.tight_layout(); save(fig, "a4100_ways.png", SRC)


if __name__ == "__main__":
    main()
