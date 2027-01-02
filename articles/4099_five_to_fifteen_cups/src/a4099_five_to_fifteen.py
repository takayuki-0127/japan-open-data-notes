"""4099 杯を5つから10・15に増やすと、折り返し2回と、くり返し3回の濃さの開きは、それぞれ何倍から何倍に広がるのか？（注ぎ分けの濃さ）

急須は400mlのまま、1杯を80・40・27mlにする。ぶれは1回の量の1割。
"""
import csv, json
from common import *

NO = 4099
SRC = "出典：作成者が置いた架空のデータ（記事4099）。急須400ml、出終わりの濃さは出始めの2.33倍"
R, T = repeat_order, turn_order
WAYS = (("折り返し2回", lambda n: T(2, n), 2), ("くり返し3回", lambda n: R(3, n), 3))
CUPSET = (3, 5, 8, 10, 15)


def g(z, way, n, **kw):
    return gap(*pour(z, WAYS[way][1](n), n, **kw))


def plain_repeat3(n):
    """まっすぐな形・ぶれなし・くり返し3回の式"""
    x = .4 * (n - 1) / (n * 3)
    return (1 + x) / (1 - x)


def inside(z, n, way, **kw):
    """最後の1回の量（1回の見込みを1とする）と、最後の1回を受ける杯を除いた開き"""
    o = WAYS[way][1](n); m = len(o); e = edges(z, np.full(m, 1 / m)); last = (e[:, -1] - e[:, -2]) * m
    a, c = pour(z, o, n, **kw); d = np.delete(c / a, o[-1], 1); f = c / a
    return {"last_pour_sd_pct": float(last.std(ddof=1) * 100), "last_pour_zero_pct": float((last <= 1e-12).mean() * 100),
            "gap": float((f.max(1) / f.min(1)).mean()), "gap_without_last_cup": float((d.max(1) / d.min(1)).mean()),
            "last_cup_is_extreme_pct": float(((f.argmax(1) == o[-1]) | (f.argmin(1) == o[-1])).mean() * 100)}


def one_by_one(rng, n, way, runs, shape="line"):
    """別の作り：別の乱数で、1回ずつ急須の残りを見ながら注ぐ"""
    s = 0.0; o = WAYS[way][1](n)
    for _ in range(runs):
        pot = 400.0; amt = [0.0] * n; col = [0.0] * n; plan = 400.0 / len(o)
        for j, cup in enumerate(o):
            q = pot if j == len(o) - 1 else min(pot, plan * max(1 + ERR * rng.standard_normal(), 0))
            v = 1 - pot / 400; w = v + q / 400; amt[cup] += q
            col[cup] += 400 * (.6 * (w - v) + .4 * (w * w - v * v)); pot -= q
        d = [c / a for a, c in zip(amt, col)]; s += max(d) / min(d)
    return s / runs


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    z = draw(np.random.default_rng([NO, 1])); again = [draw(np.random.default_rng([NO * 100 + q, 1])) for q in range(1, 6)]
    big = {(w, n): 0.0 for w in (0, 1) for n in CUPSET}; big_early = {(w, n): 0.0 for w in (0, 1) for n in range(10, 17)}
    rng = np.random.default_rng([NO, 2])
    for _ in range(10):
        b = draw(rng)
        for k in big: big[k] += float(g(b, *k).mean()) / 10
        for k in big_early: big_early[k] += float(g(b, *k, shape="early").mean()) / 10
    rows = []
    for w in (0, 1):
        for s in SHAPES:
            for n in CUPSET:
                v = g(z, w, n, shape=s); rem = [float(g(q, w, n, shape=s).mean()) for q in again]
                rows.append({"way": WAYS[w][0], "shape": SHAPE_NAMES[s], "cups": n, "gap": float(v.mean()), "half_width": float(half_width(v)), "remake_low": min(rem), "remake_high": max(rem),
                             "outside_remake": bool(v.mean() < min(rem) or v.mean() > max(rem)), "runs200k": big[w, n] if s == "line" else "", "plain": float(g(NO_ERR, w, n, shape=s, err=0.)[0]),
                             "run_q10": float(np.quantile(v, .1)), "run_q90": float(np.quantile(v, .9))})
    out["main"] = rows; out["formula_repeat3_line"] = {str(n): plain_repeat3(n) for n in CUPSET}; out["formula_repeat3_limit"] = (1 + .4 / 3) / (1 - .4 / 3)
    out["times_gap_minus1_5_to_15"] = [{"way": WAYS[w][0], "shape": SHAPE_NAMES[s], "times": (next(r["gap"] for r in rows if r["way"] == WAYS[w][0] and r["shape"] == SHAPE_NAMES[s] and r["cups"] == 15) - 1) /
                                        (next(r["gap"] for r in rows if r["way"] == WAYS[w][0] and r["shape"] == SHAPE_NAMES[s] and r["cups"] == 5) - 1)} for w in (0, 1) for s in SHAPES]
    # 杯の数を1つずつ増やして、折り返し2回の方が開く境を探す
    curve = {(w, s): [float(g(z, w, n, shape=s).mean()) for n in range(3, 27)] for w in (0, 1) for s in SHAPES}
    cross = []
    for s, kw in [(s, dict(shape=s)) for s in SHAPES] + [("early_1.1", dict(shape="early", bend=1.1)), ("early_3.0", dict(shape="early", bend=3.0)), ("early_4.4", dict(shape="early", bend=4.4)), ("early_err5", dict(shape="early", err=.05)), ("early_err20", dict(shape="early", err=.2)), ("early_watch", dict(shape="early", end="watch"))]:
        first = lambda q, lo=3: next((n for n in range(lo, 27) if g(q, 0, n, **kw).mean() > g(q, 1, n, **kw).mean()), None)
        hit = next((n for n in range(3, 27) if curve[0, s][n - 3] > curve[1, s][n - 3]), None) if s in SHAPES else first(z)
        cross.append({"case": s, "first_cups_turn2_wider": hit, "remakes": [first(q, max(hit - 3, 3)) for q in again] if hit else []})
    out["crossing"] = cross
    out["early_10_to_16"] = [{"cups": n, "turn2": curve[0, "early"][n - 3], "repeat3": curve[1, "early"][n - 3], "turn2_200k": big_early[0, n], "repeat3_200k": big_early[1, n]} for n in range(10, 17)]
    rob = []
    for name, kw in [("主な場", {}), ("ぶれなし（式）", dict(err=0.)), ("ぶれ5%", dict(err=.05)), ("ぶれ2割", dict(err=.2)), ("出始め0.8・出終わり1.2", dict(low=.8, high=1.2)), ("出始め0.4・出終わり1.6", dict(low=.4, high=1.6)),
                     ("終わりを見込みの量で止める", dict(end="stop")), ("残りを見て分ける", dict(end="watch"))]:
        rob.append({"variant": name, **{"%s_%d" % (k, n): float(g(NO_ERR if kw.get("err") == 0. else z, w, n, **kw).mean()) for w, k in ((0, "turn2"), (1, "repeat3")) for n in (5, 10, 15)}})
    for name, ml in (("ぶれが1回2ml", 2.0), ("ぶれが1回4ml", 4.0)):
        r = {"variant": name}
        for w, k in ((0, "turn2"), (1, "repeat3")):
            for n in (5, 10, 15):
                a, c = pour(z, WAYS[w][1](n), n, err=ml * WAYS[w][2] * n / 400); dry = bool((a <= 1e-12).any())
                r["%s_%d" % (k, n)] = "" if dry else float(gap(a, c).mean())
        rob.append(r)
    out["robust"] = rob
    out["inside_turn2"] = [{"shape": SHAPE_NAMES[s], "cups": n, **inside(z, n, 0, shape=s)} for s in ("line", "early") for n in (5, 10, 15)]
    q = np.random.default_rng([NO, 3]); out["one_by_one_check"] = [{"way": WAYS[w][0], "cups": n, "runs": 6000, "gap": one_by_one(q, n, w, 6000)} for w in (0, 1) for n in (5, 15)]
    (RES / "a4099_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    h = list(rows[0]); write_csv(RES / "gap_by_cups.csv", h, [[r[c] for c in h] for r in rows]); h = list(rob[0]); write_csv(RES / "robust.csv", h, [[r[c] for c in h] for r in rob])
    write_csv(DATA / "gap_curve.csv", ["cups"] + ["%s_%s" % (a, s) for a in ("turn2", "repeat3") for s in SHAPES], [[n] + [curve[w, s][n - 3] for w in (0, 1) for s in SHAPES] for n in range(3, 27)])

    f2 = lambda v: "%.2f" % round_half_up(v, 2)
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for w, col in ((0, ORANGE), (1, BLUE)):
        r = [x for x in rows if x["way"] == WAYS[w][0] and x["shape"] == SHAPE_NAMES["line"]]; ax.fill_between([x["cups"] for x in r], [x["run_q10"] for x in r], [x["run_q90"] for x in r], color=col, alpha=.15, lw=0)
        ax.plot([x["cups"] for x in r], [x["gap"] for x in r], "-o", color=col, lw=2.2, label=WAYS[w][0])
        for x in r: ax.annotate(f2(x["gap"]), (x["cups"], x["gap"]), (0, 9), textcoords="offset points", ha="center", fontsize=10)
    ax.plot(CUPSET, [plain_repeat3(n) for n in CUPSET], ":", color=INK, lw=1.4, label="くり返し3回・ぶれなし（式）"); ax.set_xticks(CUPSET); ax.set_ylim(1, 1.42); ax.set_xlabel("杯の数"); ax.set_ylabel("濃さの開き（倍）")
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=9.5); ax.set_title("杯を増やすと、どちらの注ぎ方でも開きは広がる（まっすぐな形・ぶれ1割）\n帯は回ごとの10%点〜90%点", fontsize=12); fig.tight_layout(); save(fig, "a4099_line.png", SRC)
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.3), sharey=True)
    for i, s in enumerate(SHAPES):
        for w, col in ((0, ORANGE), (1, BLUE)): ax[i].plot(range(3, 27), curve[w, s], color=col, lw=2.2, label=WAYS[w][0])
        c = next(x["first_cups_turn2_wider"] for x in cross if x["case"] == s)
        if c: ax[i].axvline(c, color=GRAY, ls=":", lw=1.4); ax[i].text(c + .4, 1.04, "%d杯から逆" % c, fontsize=10)
        ax[i].set_title(SHAPE_NAMES[s], fontsize=12); ax[i].set_xticks((5, 10, 15, 20, 25)); ax[i].set_xlabel("杯の数"); ax[i].set_ylim(1, 1.42)
    ax[0].set_ylabel("濃さの開き（倍）"); ax[0].legend(frameon=False, loc="lower right", fontsize=10); fig.suptitle("始めが急な形では、杯を増やすと折り返し2回の方が大きく開く（ぶれ1割）", fontsize=13); fig.tight_layout(); save(fig, "a4099_shapes.png", SRC)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.5), sharey=True)
    for i, k in enumerate(("turn2", "repeat3")):
        for name, col, mk, ls in (("主な場", (ORANGE, BLUE)[i], "o", "-"), ("残りを見て分ける", GREEN, "s", "-"), ("ぶれ2割", GRAY, "^", "-"), ("ぶれが1回2ml", GRAY, "D", "--")):
            r = next(x for x in rob if x["variant"] == name); ax[i].plot((5, 10, 15), [r["%s_%d" % (k, n)] for n in (5, 10, 15)], ls, marker=mk, color=col, lw=2, label="1回の量のぶれ1割" if name == "主な場" else name)
        ax[i].set_title(WAYS[i][0], fontsize=12); ax[i].set_xticks((5, 10, 15)); ax[i].set_xlabel("杯の数"); ax[i].set_ylim(1, 1.42)
    ax[0].set_ylabel("濃さの開き（倍）"); ax[0].legend(frameon=False, loc="upper left", fontsize=9.5); ax[1].legend(frameon=False, loc="lower right", fontsize=9.5)
    fig.suptitle("ぶれの置き方と終わりの注ぎ方で、折り返し2回の広がり方は変わる（まっすぐな形）", fontsize=13); fig.tight_layout(); save(fig, "a4099_error_kind.png", SRC)


if __name__ == "__main__":
    main()
