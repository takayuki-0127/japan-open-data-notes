"""4024 1年に生まれる数が2倍の原と、広がる速さが2倍の原を、元の原と比べる（線の長さの合計・残る輪の数）"""
import csv, json, time
from common import *

T0 = time.time()
BORN, LEFT, PIECE, WHOLE, LENGTH = range(5)
DOUBLES = {"生まれる数2倍": dict(rate=2.0), "速さ2倍": dict(speed=0.4)}
CURVE_FIELDS = 400


def ratio(x, y):
    """平均どうしの比と幅（同じ番号の原を組にして出す）"""
    q = x.mean() / y.mean()
    return float(q), float(1.96 * (x - q * y).std(ddof=1) / np.sqrt(len(x)) / y.mean())


def formula_ratio(year, kw):
    return float(line_by_formula(year, kw.get("rate", RATE), kw.get("speed", SPEED)) / line_by_formula(year))


def years_later(kw):
    """線の残り方が同じになる、元の原の年の倍率（生まれる数×速さの2乗×年の3乗 が同じ年）"""
    return ((kw.get("rate", RATE) / RATE) * (kw.get("speed", SPEED) / SPEED) ** 2) ** (1 / 3)


def cross_year(kw):
    """線の長さが元の原と並ぶ年（式）"""
    lo, hi = 1.0, 90.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if formula_ratio(mid, kw) > 1 else (lo, mid)
    return lo


got = rounded(field_check())
out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
base = {t: look_many(t) for t in (30, 60)}
out["main"], rows = {}, []
for name, kw in DOUBLES.items():
    for t in (30, 60):
        x, y = look_many(t, **kw), base[t]
        d = {"length": x[:, LENGTH].mean(), "rings_left": x[:, LEFT].mean(), "born": x[:, BORN].mean(), "left_of_born_pct": 100 * x[:, LEFT].sum() / x[:, BORN].sum()}
        for key, c in (("length_ratio", LENGTH), ("rings_ratio", LEFT), ("pieces_ratio", PIECE), ("born_ratio", BORN)):
            d[key], d[key + "_width"] = ratio(x[:, c], y[:, c])
        d["length_formula_ratio"] = formula_ratio(t, kw)
        d["fields_with_longer_line_pct"] = 100 * float((x[:, LENGTH] > y[:, LENGTH]).mean())
        out["main"][f"{name} {t}年目"] = d
out["base"] = {str(t): {"length": base[t][:, LENGTH].mean(), "rings_left": base[t][:, LEFT].mean(), "left_of_born_pct": 100 * base[t][:, LEFT].sum() / base[t][:, BORN].sum()} for t in base}

rem = {}
for s in range(402401, 402406):
    y = {t: look_many(t, seed=s, fields=500).mean(0) for t in (30, 60)}
    rem[str(s)] = {f"{name} {t}年目": (look_many(t, seed=s, fields=500, **kw).mean(0) / y[t])[[LENGTH, LEFT]].tolist() for name, kw in DOUBLES.items() for t in (30, 60)}
out["remake_range"] = {key: {lab: [min(v[key][i] for v in rem.values()), max(v[key][i] for v in rem.values())] for i, lab in enumerate(("length", "rings"))} for key in out["main"]}
out["remake_mean_2500_fields"] = {key: np.mean([v[key] for v in rem.values()], 0).tolist() for key in out["main"]}

# 読みかえ：2倍の原の残る輪の割合は、元の原の何年目と並ぶか
out["same_as_later_year"] = {}
for name, kw in DOUBLES.items():
    for t in (30, 60):
        later = t * years_later(kw)
        z = look_many(later, seed=FIELD_SEED, fields=1000) if later <= LAST else np.array([look(*make_field(4024, k, last=100), later) for k in range(1000)])
        out["same_as_later_year"][f"{name} {t}年目"] = {"base_year": later, "base_left_of_born_pct": 100 * z[:, LEFT].sum() / z[:, BORN].sum(), "doubled_left_of_born_pct": out["main"][f"{name} {t}年目"]["left_of_born_pct"]}

# 倍を変える
out["other_times"] = []
for lab, kw in (("生まれる数0.5倍", dict(rate=0.5)), ("生まれる数1.5倍", dict(rate=1.5)), ("生まれる数3倍", dict(rate=3.0)), ("速さ0.5倍", dict(speed=0.1)), ("速さ1.5倍", dict(speed=0.3)), ("速さ3倍", dict(speed=0.6))):
    for t in (30, 60):
        x = look_many(t, fields=1000, **kw); y = base[t][:1000]
        out["other_times"].append({"name": lab, "year": t, "length_ratio": ratio(x[:, LENGTH], y[:, LENGTH])[0], "length_formula_ratio": formula_ratio(t, kw), "rings_ratio": ratio(x[:, LEFT], y[:, LEFT])[0]})

# 年を追う
years = list(range(10, 91, 5))
curve = {t: {"もと": look_many(t, fields=CURVE_FIELDS), **{n: look_many(t, fields=CURVE_FIELDS, **kw) for n, kw in DOUBLES.items()}} for t in years}
table = []
for t in years:
    y = curve[t]["もと"]
    row = [t, y[:, LENGTH].mean(), y[:, LEFT].mean()]
    for n, kw in DOUBLES.items():
        x = curve[t][n]
        row += [*ratio(x[:, LENGTH], y[:, LENGTH]), formula_ratio(t, kw), *ratio(x[:, LEFT], y[:, LEFT])]
    table.append(row)
head = ["年", "元の線の長さ(m)", "元の残る輪"] + [f"{n}_{c}" for n in DOUBLES for c in ("長さの比", "長さの比の幅±", "長さの比_式", "残る輪の比", "残る輪の比の幅±")]
with open(DATA / "ratio_by_year.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(head); w.writerows([[r[0]] + [round_half_up(v, 4) for v in r[1:]] for r in table])
tab = np.array(table)
# もとと並ぶ年を1年おきに数える
out["even_year"] = {}
for (n, kw), at in zip(DOUBLES.items(), (3, 8)):
    for lab, col, c in (("length", at, LENGTH), ("rings", at + 3, LEFT)):
        below = [t for t, v in zip(years, tab[:, col]) if v < 1]
        d = {"formula": cross_year(kw)} if lab == "length" else {}
        if below and below[0] > years[0]:
            for t in range(below[0] - 4, below[0] + 1):
                q = ratio(look_many(t, fields=CURVE_FIELDS, **kw)[:, c], look_many(t, fields=CURVE_FIELDS)[:, c])
                d[f"{t}年目"] = list(q)
            d["first_year_below_1"] = next(t for t in range(below[0] - 4, below[0] + 1) if d[f"{t}年目"][0] < 1)
        else:
            d["first_year_below_1"] = f"見始めの{years[0]}年目から下" if below else "90年目まで下がらない"
        out["even_year"][f"{n} {lab}"] = d

with open(RES / "main.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["原と年", "長さの比", "長さの比の幅±", "長さの比_式", "残る輪の比", "残る輪の比の幅±", "切れはしの比", "生まれた輪のうち残る割合(%)"])
    w.writerows([[k] + [round_half_up(d[c], 4) for c in ("length_ratio", "length_ratio_width", "length_formula_ratio", "rings_ratio", "rings_ratio_width", "pieces_ratio", "left_of_born_pct")] for k, d in out["main"].items()])
with open(RES / "other_times.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["変えた所", "年", "長さの比", "長さの比_式", "残る輪の比"])
    w.writerows([[d["name"], d["year"]] + [round_half_up(d[c], 4) for c in ("length_ratio", "length_formula_ratio", "rings_ratio")] for d in out["other_times"]])

SRC = "出典：作成者が置いた架空のデータ（記事4024）。架空の原（乱数の種 4017。丸は2,000の原、線は400の原）"
fine = np.arange(10, 90.5, 0.5)
for lab, start, key, title, fname in (("線の長さの合計", 3, "length_ratio", "線の長さは、どちらの2倍でも途中から元の原を下回る", "a4024_length_ratio.png"),
                                      ("残る輪の数", 6, "rings_ratio", "残る輪は、生まれる数2倍なら60年目でも多く、速さ2倍なら少ない", "a4024_rings_ratio.png")):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for (n, kw), at, col in zip(DOUBLES.items(), (0, 5), (ORANGE, PURPLE)):
        ax.plot(tab[:, 0], tab[:, start + at], color=col, lw=2.4, label=n)
        if key == "length_ratio":
            ax.plot(fine, [formula_ratio(t, kw) for t in fine], color=INK, ls=":", lw=1.1, label="式" if at else None)
        for t in (30, 60):
            v = out["main"][f"{n} {t}年目"][key]; ax.plot(t, v, "o", color=col)
            below = n == "速さ2倍" and not (key == "length_ratio" and t == 60)
            ax.annotate(f"{round_half_up(v, 2)}倍", (t, v), (-6, -15) if below else (6, 7), textcoords="offset points", ha="right" if below else "left", color=col)
    ax.axhline(1, color=INK, lw=0.9); ax.text(90, 1.03, "元の原＝1倍", ha="right", fontsize=9.5)
    ax.set_ylim(0, 2.3); ax.set_xlim(8, 92); ax.set_xlabel("見る年（年目）"); ax.set_ylabel(f"{lab}（元の原の何倍か）"); ax.legend(frameon=False, loc="lower left"); ax.set_title(title, fontsize=12.5)
    save(fig, fname, SRC)

# 地図：3つとも平均と同じ向きになる始めの原
ok = [k for k in range(200) if (lambda a, b, c: b[LEFT] > a[LEFT] > c[LEFT] and a[LENGTH] > b[LENGTH] > c[LENGTH] and abs(b[LEFT] / a[LEFT] - out["main"]["生まれる数2倍 60年目"]["rings_ratio"]) < 0.1 and abs(b[LENGTH] / a[LENGTH] - out["main"]["生まれる数2倍 60年目"]["length_ratio"]) < 0.1)(
    base[60][k], look(*make_field(FIELD_SEED, k, 2.0), 60), look(*make_field(FIELD_SEED, k), 60, 0.4))]
k = ok[0]
fig, axs = plt.subplots(1, 3, figsize=(12, 4.5))
out["map"] = {"field": k + 1}
for ax, (n, kw), col in zip(axs, [("元の原", {}), *DOUBLES.items()], (BLUE, ORANGE, PURPLE)):
    f = make_field(FIELD_SEED, k, kw.get("rate", RATE)); sp = kw.get("speed", SPEED); v = look(*f, 60, sp)
    draw_field(ax, *f, 60, color=col, speed=sp)
    ax.set_title(f"{n}\n残る輪{v[LEFT]}・線{round_half_up(v[LENGTH], 0):,.0f}m", fontsize=12); ax.set_xlabel("m")
    out["map"][n] = {"rings_left": v[LEFT], "length": v[LENGTH]}
fig.tight_layout()
save(fig, "a4024_three_maps.png", f"出典：作成者が置いた架空のデータ（記事4024）。架空の原の{k + 1}番目、60年目（乱数の種 4017）。生まれる数2倍の輪の数と長さの比が、2,000の原の平均から0.1以内に入る始めの原。薄い線は消えた所")
json.dump(rounded(out), open(RES / "a4024_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(rounded({k: v for k, v in out.items() if k != "field_check"}), ensure_ascii=False)); print(out["field_check"]["all_equal"], time.time() - T0, time.process_time())
