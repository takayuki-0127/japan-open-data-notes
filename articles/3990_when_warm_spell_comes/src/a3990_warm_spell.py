"""3990：ふだんより5度高い10日間が、冬の終わり・春の初め・咲く少し前のどこに来ると、咲く日がいちばん早まるか"""
import csv, json
import common
from common import *

NO, S, NAME = 3990, (45, 70, 100), ("冬の終わり", "春の初め", "咲く少し前")
ADD, LONG = 5., 10
GRID = list(range(0, 126, 5))
SOURCE = "作成者が置いた架空のデータ（記事3990）"
R = lambda v: round_half_up(v, 4)


def mean_ci(x):
    return float(np.mean(x)), 1.96 * float(np.std(x, ddof=1)) / sqrt(len(x))


def pct(b):
    return 100 * float(np.mean(b))


def part(total, need=T_NEED):
    """1日の中は同じ速さで足すと見て、合計に届いた時刻を日より細かく出す"""
    d = bloom_day(total, need); i = np.arange(len(d)); now = total[i, d]; before = np.where(d > 0, total[i, d - 1], 0)
    return d + (need - before) / (now - before)


def spell(T, st, add=ADD, long=LONG):
    """st 日目から long 日間だけ add 度高くする"""
    U = T.copy(); U[:, st:st + long] += add
    return U


def go(rng, years, starts=S, base=T_BASE, need=T_NEED, add=ADD, long=LONG, **k):
    """返り値：始まりの日ごとの早まる日数（始まり, 年）、咲く日（年）"""
    T = weather(rng, years, **k); a = bloom_day(warm_sum(T, base), need)
    return np.array([a - bloom_day(warm_sum(spell(T, st, add, long), base), need) for st in starts]), a


def table(name, head, rows):
    with open(name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def top(v, starts):
    """早まる日数の平均がいちばん大きい始まりの日"""
    return int(starts[int(np.argmax(v))])


raw = field_check(); got = rounded(raw)
out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
assert got == FIELD_EXPECTED

# ---- 主な値：2万年 ----
T = weather(np.random.default_rng(NO), 20000); C = warm_sum(T); a = bloom_day(C); i = np.arange(len(a))
out["bloom"] = {"mean": R(a.mean()), "sd": R(a.std())}
v = {}
for nm, st in zip(NAME, S):
    U = spell(T, st); CU = warm_sum(U); b = bloom_day(CU); d = a - b
    put = CU[i, a] - C[i, a]                     # もとの咲く日までに、余分に合計へ入った分（度の合計。全部入れば50）
    late = a < st + LONG                         # 10日間が終わる前に、もとのままでも咲く年
    m, c = mean_ci(d)
    v[nm] = {"start": st, "earlier_days": R(m), "ci": R(c), "zero_pct": R(pct(d == 0)), "p5": int(np.quantile(d, .05, method="inverted_cdf")), "p95": int(np.quantile(d, .95, method="inverted_cdf")),
             "normal_temp_first": R(season()[st]), "normal_temp_last": R(season()[st + LONG - 1]),
             "added_sum": R(put.mean()), "blooms_before_end_pct": R(pct(late)), "earlier_days_if_after_end": R(d[~late].mean()),
             "earlier_days_if_before_end": R(d[late].mean()) if late.any() else None, "added_sum_if_after_end": R(put[~late].mean())}
out["main"] = v
D = np.array([a - bloom_day(warm_sum(spell(T, st))) for st in S])
best = D == D.max(0)
out["years_best"] = {nm: {"only_best_pct": R(pct(best[j] & (best.sum(0) == 1))), "best_or_tied_pct": R(pct(best[j]))} for j, nm in enumerate(NAME)}
out["years_best"]["tied_pct"] = R(pct(best.sum(0) > 1))
ok = a >= S[2] + LONG                            # 咲く少し前の10日間が終わってから咲く年だけで、3つを同じ年で比べる
out["same_years_after_spell"] = {"share_pct": R(pct(ok)), **{nm: R(D[j, ok].mean()) for j, nm in enumerate(NAME)}}
near = np.array([np.maximum(T[y, a[y] - 9:a[y] + 1] - T_BASE, 0).mean() for y in range(len(a))])
out["sum_per_day_last10"] = R(near.mean())       # 咲く前10日の、1日に足す分の平均

# ---- 作り直し5通り（4,000年） ----
re = np.array([go(np.random.default_rng([NO * 100 + q, 1]), 4000)[0].mean(1) for q in range(1, 6)])
out["remake"] = {nm: {"low": R(re[:, j].min()), "high": R(re[:, j].max())} for j, nm in enumerate(NAME)}
out["remake_order_same"] = bool(((re[:, 1] > re[:, 2]) & (re[:, 2] > re[:, 0])).all())

# ---- 4万年。始まりを1日ずつ、日の単位と、日の中も分けた値 ----
T4 = weather(np.random.default_rng([399001, 9]), 40000); C4 = warm_sum(T4); a4 = bloom_day(C4); p4 = part(C4); fine = {}
for st in [*S, *range(76, 96)]:
    cu = warm_sum(spell(T4, st)); x = a4 - bloom_day(cu); y = p4 - part(cu); fine[st] = (*mean_ci(x), *mean_ci(y))
out["forty_thousand"] = {nm: {"earlier_days": R(fine[st][0]), "ci": R(fine[st][1]), "within_day": R(fine[st][2]), "within_day_ci": R(fine[st][3])} for nm, st in zip(NAME, S)}
one = list(range(76, 96))
out["one_day_steps"] = {"top_start": top([fine[s][0] for s in one], one), "top_days": R(max(fine[s][0] for s in one)), "top_start_within_day": top([fine[s][2] for s in one], one),
                        "within_0.1_day_of_top": [s for s in one if fine[s][0] >= max(fine[q][0] for q in one) - .1]}
table(RES / "one_day_steps.csv", ["始まりの日", "早まる日数", "幅_日", "日の中も分けた早まる日数", "同じ幅_日"], [[s, *(R(z) for z in fine[s])] for s in one])
del T4, C4

# ---- 5日ずつずらした曲線（2,000年）と、決まりを変えた曲線 ----
curve = {}
V = (("もと", {}), ("線0度・合計600", dict(base=0., need=600.)), ("線8度・合計150", dict(base=8., need=150.)), ("日々のゆれ2度", dict(day_sd=2.)), ("日々のゆれ5度", dict(day_sd=5.)),
     ("3度高い", dict(add=3.)), ("8度高い", dict(add=8.)), ("5日間", dict(long=5)), ("20日間", dict(long=20)))
for nm, k in V:
    d, b = go(np.random.default_rng([NO, 2]), 2000, GRID, **k); curve[nm] = (d.mean(1), b.mean())
keep = common.T_MEAN, common.T_SWING, common.T_COLD   # 季節の波を変える（4,000年）
WAVES = (("波：平均5度・振れ9度・底が12月1日ごろ", (5., 9., -31)), ("波：振れ8度", (14., 8., 25)), ("波：平均12度", (12., 11., 25)), ("波：平均16度", (16., 11., 25)))
for nm, w in WAVES:
    common.T_MEAN, common.T_SWING, common.T_COLD = w
    d, b = go(np.random.default_rng([3987, 6]), 4000, GRID); curve[nm] = (d.mean(1), b.mean())
common.T_MEAN, common.T_SWING, common.T_COLD = keep
out["curves"] = {nm: {"bloom_mean": R(b), "top_start": top(d, GRID), "top_days": R(d.max()), "top_before_bloom": R(b - top(d, GRID)),
                      **{n2: R(d[GRID.index(st)]) for n2, st in zip(NAME, S)}} for nm, (d, b) in curve.items()}
table(RES / "curves.csv", ["始まりの日", *curve], [[g, *(R(curve[nm][0][j]) for nm in curve)] for j, g in enumerate(GRID)])
again = [go(np.random.default_rng([NO * 100 + q, 2]), 2000, GRID)[0].mean(1) for q in range(1, 6)]
out["curve_remake"] = {"top_starts": [top(d, GRID) for d in again], "top_days": [R(d.max()) for d in again], "lowest_starts": [top(-d[:12], GRID) for d in again]}

# ---- 別の作り：1日ずつ足して、届いたら止める（500年） ----
bad = 0
for y in range(500):
    for st, dd in ((None, None), *zip(S, D)):
        s = 0.; day = 0
        while True:
            s += max(T[y, day] + (ADD if st is not None and st <= day < st + LONG else 0.) - T_BASE, 0.)
            if s >= T_NEED: break
            day += 1
        bad += day != (a[y] if st is None else a[y] - dd[y])
out["day_by_day_check"] = {"years": 500, "mismatch": int(bad)}

table(DATA / "first_300_years.csv", ["年", "咲く日", *[f"早まる日数_{n}" for n in NAME]], [[y + 1, int(a[y]), *(int(D[j, y]) for j in range(3))] for y in range(300)])

# ---- 図1：曲線 ----
MARK = ("^", "o", "s")
fig, ax = plt.subplots(figsize=(8.4, 4.7))
for q, d in enumerate(again): ax.plot(GRID, d, color=GRAY, lw=.9, label="作り直し5通り" if q == 0 else None)
ax.plot(GRID, curve["もと"][0], color=BLUE, lw=2.4, label="5度高い10日間（2,000年の平均）")
for nm, st, mk, xy in zip(NAME, S, MARK, ((-6, 14), (-30, 14), (-12, -20))):
    y = v[nm]["earlier_days"]; ax.plot(st, y, mk, color=BLUE, ms=9, mec="white")
    ax.annotate(f"{nm}\n{y:.2f}日", (st, y), xytext=xy, textcoords="offset points", ha="right" if st == 100 else "center", fontsize=10, color=INK)
ax.axvline(a.mean(), color=INK, ls="--", lw=1); ax.text(a.mean() + 1, 6.55, f"咲く日の平均\n{a.mean():.1f}日目", fontsize=9.5, va="top")
ax.set(xlim=(0, 133), ylim=(0, 7), xlabel="暖かい10日間が始まる日（1月1日を0日目とする）", ylabel="咲く日が早まる日数（平均）", title="この場では、咲く日の1か月ほど前に始まるとき、いちばん早まる")
ax.legend(frameon=False, fontsize=9.5, loc="lower left"); save(fig, "a3990_start_day_curve.png", SOURCE)

# ---- 図2：決まりを変えた曲線 ----
PICK = ("線0度・合計600", "線8度・合計150", "日々のゆれ5度", "20日間", "波：振れ8度", "波：平均12度")
fig, axs = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True)
for ax, nm in zip(axs.ravel(), PICK):
    d, b = curve[nm]; ax.plot(GRID, curve["もと"][0], color=LIGHT, lw=1.8, label="もとの場"); ax.plot(GRID, d, color=GRAY, lw=2.2, label="決まりを変えた場")
    for n2, st, mk in zip(NAME, S, MARK): ax.plot(st, d[GRID.index(st)], mk, color=INK, ms=7, ls="none", label=n2)
    ax.axvline(b, color=INK, ls="--", lw=.9, label="変えた場の咲く日の平均"); ax.set_title(nm.replace("波：", "季節の波："), fontsize=11.5); ax.set_ylim(0, 12.5 if nm == "20日間" else 8.5); ax.set_xlim(0, 130)
for ax in axs[1]: ax.set_xlabel("始まる日（日目）")
for ax in axs[:, 0]: ax.set_ylabel("早まる日数（平均）")
h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=6, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, .955))
fig.suptitle("決まりを変えると、3つの時期の順が入れかわる（20日間だけ縦の軸が違う）", fontsize=13, y=1.0); fig.tight_layout(rect=(0, 0, 1, .93)); save(fig, "a3990_changed_rules.png", SOURCE)

# ---- 図3：1つの年の合計の進み ----
want = np.round([v[n]["earlier_days"] for n in NAME]); y = int(np.flatnonzero((D.T == want).all(1) & (abs(a - a.mean()) < 2))[0])
out["example_year"] = {"year": y + 1, "bloom": int(a[y]), "earlier": [int(z) for z in D[:, y]]}
fig, axs = plt.subplots(1, 3, figsize=(11, 4), sharey=True); x = np.arange(DAYS)
for ax, nm, st, e in zip(axs, NAME, S, D[:, y]):
    ax.axvspan(st - .5, st + LONG - .5, color=ORANGE, alpha=.18, lw=0, label="5度高い10日間")
    ax.plot(x, C[y], color=BLUE, lw=2, label="もとの合計"); ax.plot(x, warm_sum(spell(T[[y]], st))[0], color=ORANGE, lw=2, label="足した合計"); ax.axhline(T_NEED, color=INK, ls=":", lw=1.2, label="咲く線（300）")
    ax.set(xlim=(35, 128), ylim=(0, 400), xlabel="1月1日からの日数", title=f"{nm}：{e}日早い")
axs[0].set_ylabel("5度を超えた分の合計"); axs[2].legend(frameon=False, fontsize=9.5, loc="upper left")
fig.suptitle(f"1つの年の例（{y + 1}年目。3つの早まる日数が平均を丸めた値と同じになる、始めの年）", fontsize=12); fig.tight_layout(); save(fig, "a3990_one_year.png", SOURCE)
(RES / "a3990_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("済み")
