"""記事4183：帳面の数（300）と違うときだけ数え直し、300が出たら止める。本当は299個の箱に何と書くか"""
import csv, json
from common import *

NO = 4183
SOURCE = "出典：作成者が置いた架空のデータ（記事4183）。見落としも二重も300個の平均で0.3%"
OUT = {}


def rng_of(k=0):
    """k=0 は主な値、1〜5 は作り直し"""
    return np.random.default_rng([NO, 1] if k == 0 else [NO * 100 + k, 1])


def nice(x, nd=4):
    if isinstance(x, dict): return {str(k): nice(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)): return [nice(v, nd) for v in x]
    if isinstance(x, (bool, np.bool_)): return bool(x)
    if isinstance(x, (int, np.integer)): return int(x)
    if isinstance(x, (float, np.floating)): return round_half_up(x, nd)
    return x


def write_csv(path, rows):
    """辞書の並びを書く。書いたあと読み直して、全行の列の数が同じか確かめる"""
    head = list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([[nice(r[k]) for k in head] for r in rows])
    with open(path, encoding="utf-8") as f:
        assert len(set(head)) == len(head) and all(len(r) == len(head) for r in csv.reader(f))


def r1(x, nd=1):
    return f"{round_half_up(x, nd):.{nd}f}"


def remake_range(f, n=5):
    """作り直し n 通りの、値ごとの最小と最大"""
    v = [f(rng_of(k)) for k in range(1, n + 1)]
    return {k: {"low": min(x[k] for x in v), "high": max(x[k] for x in v)} for k in v[0]}


check = rounded(field_check())
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}
assert OUT["field_check"]["all_equal"]

BOOK, TRUE, TRIES, CAP = 300, 299, 3, 60       # 帳面の数、本当の数、数える回数の上限、2回続くまでの打ち切り
ONE, UPTO, TWICE, MID = "1回だけ", "300と違えば3回まで", "同じ数が2回続くまで", "帳面を見ずに3回の真ん中"


def count(rng, true, runs, fixed=None, **kw):
    """1回数えた数。fixed（見落としやすい物の数, 二重にしやすい物の数, その分, まちがえる割合）を渡すと、
    まちがいのその分が、箱ごとに決まった物でくり返し起きる"""
    if fixed is None: return true + count_error(rng, runs, true, **kw)
    a, b, share, p = fixed; r = rate(true) * (1 - share); m, d = slips(rng, runs, r, r)
    return true + d - m + rng.binomial(b, p) - rng.binomial(a, p)


def write_down(rng, true=TRUE, runs=RUNS, tries=TRIES, share=0., p=.5, **kw):
    """決まりごとの（書いた数, 数えた回数）と、2回続かないまま打ち切った回の数"""
    fixed = None
    if share: q = rate(true).mean() * share / p; fixed = (rng.binomial(true, q, runs), rng.binomial(true, q, runs), share, p)
    part = lambda z: None if fixed is None else (fixed[0][z], fixed[1][z], share, p)
    first = count(rng, true, runs, fixed, **kw); w = first.copy(); t = np.ones(runs, int)
    for _ in range(tries - 1):
        z = np.flatnonzero(w != BOOK); w[z] = count(rng, true, len(z), part(z), **kw); t[z] += 1
    last = count(rng, true, runs, fixed, **kw); fin = last.copy(); u = np.ones(runs, int); live = np.arange(runs)
    while len(live) and u.max() < CAP:
        x = count(rng, true, len(live), part(live), **kw); u[live] += 1; same = x == last[live]; fin[live] = x; last[live] = x; live = live[~same]
    return {ONE: (first, np.ones(runs)), UPTO: (w, t), TWICE: (fin, u)}, len(live)


def look(w, t, true=TRUE):
    return {"true_pct": (w == true).mean() * 100, "true_range": half_width(w == true) * 100, "book_pct": (w == BOOK).mean() * 100, "book_range": half_width(w == BOOK) * 100,
            "mean_off": np.abs(w - true).mean(), "mean_off_range": half_width(np.abs(w - true)), "lean": (w - true).mean(), "counts_mean": np.mean(t)}


def table(true=TRUE, tries=TRIES, miss_x=1., double_x=1., half=60):
    """乱数を使わない表。1回の割合 p から、3つの決まりで書く数の割合を式で出す"""
    r = rate(true); p = error_table(r * miss_x, r * double_x, half); x = true + np.arange(-half, half + 1); k = x == BOOK; q = 1 - p[k][0]
    up = p * q ** (tries - 1); up[k] = 1 - q ** tries          # 300が出ないまま最後に来たら、最後の数
    two = p * p / (1 + p); two /= two.sum()                    # 同じ数が続いて止まる割合は p²÷(1+p) に比例する
    return {n: {"true_pct": v[x == true][0] * 100, "book_pct": v[k][0] * 100, "mean_off": (np.abs(x - true) * v).sum()} for n, v in ((ONE, p), (UPTO, up), (TWICE, two))}


main, left = write_down(rng_of()); OUT["main"] = {k: look(*v) for k, v in main.items()}; OUT["cut_at_60"] = left; OUT["table"] = table()
g = rng_of(6); c3 = np.stack([count(g, TRUE, RUNS) for _ in range(3)], 1); OUT["main"][MID] = look(np.median(c3, 1), 3.)


def key(g):
    o = {k: look(*v) for k, v in write_down(g)[0].items()}
    return {f"{k} {nm}": v[c] for k, v in o.items() for nm, c in (("299と書く", "true_pct"), ("300と書く", "book_pct"), ("外れ", "mean_off"))}


OUT["remakes"] = remake_range(key)
by_true = []
for true in (295, 296, 297, 298, 299, 300, 301, 302):
    o = main if true == TRUE else write_down(rng_of(), true)[0]; a, b = look(*o[ONE], true), look(*o[UPTO], true); t = table(true)
    by_true.append({"true": true, "once_true_pct": a["true_pct"], "upto3_true_pct": b["true_pct"], "once_book_pct": a["book_pct"], "upto3_book_pct": b["book_pct"], "once_mean_off": a["mean_off"], "upto3_mean_off": b["mean_off"], "table_upto3_true_pct": t[UPTO]["true_pct"], "table_upto3_book_pct": t[UPTO]["book_pct"]})
write_csv(RES / "by_true_number.csv", by_true); OUT["by_true_number"] = by_true
by_tries = []
for n in (1, 2, 3, 5, 10):
    q = look(*write_down(rng_of(), tries=n)[0][UPTO]); t = table(tries=n)[UPTO]
    by_tries.append({"tries": n, "true_pct": q["true_pct"], "book_pct": q["book_pct"], "mean_off": q["mean_off"], "lean": q["lean"], "counts_mean": q["counts_mean"], "table_true_pct": t["true_pct"], "table_book_pct": t["book_pct"], "table_mean_off": t["mean_off"]})
write_csv(RES / "by_tries.csv", by_tries); OUT["by_tries"] = by_tries
rows = []
for nm, kw in (("主な場", {}), ("平均0.1%", dict(miss_x=1/3, double_x=1/3)), ("平均0.5%", dict(miss_x=5/3, double_x=5/3)), ("見落とし0.5%・二重0.1%", dict(miss_x=5/3, double_x=1/3)), ("二重0.5%・見落とし0.1%", dict(miss_x=1/3, double_x=5/3)),
               ("まちがいの半分が決まった物（5割ずつ）", dict(share=.5)), ("まちがいの半分が決まった物（毎回）", dict(share=.5, p=1.))):
    o = {k: look(*v) for k, v in write_down(rng_of(), runs=100000, **kw)[0].items()}
    rows.append({"setting": nm, **{f"{c}_{f}": o[k][f] for k, c in ((ONE, "once"), (UPTO, "upto3"), (TWICE, "twice")) for f in ("true_pct", "book_pct", "mean_off")}})
write_csv(RES / "by_setting.csv", rows); OUT["by_setting"] = rows
# 300と書いた箱が本当に300個か：本当は299個の箱が混ざる割合ごと（表の値から）
p300, p299 = table(300), table(299)
mix = [{"share_299_pct": s, **{f"{c}_book_right_pct": 100 * (100 - s) * p300[k]["book_pct"] / ((100 - s) * p300[k]["book_pct"] + s * p299[k]["book_pct"]) for k, c in ((ONE, "once"), (UPTO, "upto3"), (TWICE, "twice"))}} for s in (10, 30, 50)]
write_csv(RES / "book_number_right.csv", mix); OUT["book_number_right"] = mix

x = np.arange(294, 305); d = [{"written": int(v), **{c: (main[k][0] == v).mean() * 100 for k, c in ((ONE, "once_pct"), (UPTO, "upto3_pct"), (TWICE, "twice_pct"))}} for v in x]
write_csv(DATA / "written_numbers.csv", d)
(RES / f"a{NO}_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

# 図1
fig, axs = plt.subplots(3, 1, figsize=(8.6, 6.6), sharex=True, sharey=True)
for ax, k, c, col in zip(axs, (ONE, UPTO, TWICE), ("once_pct", "upto3_pct", "twice_pct"), (BLUE, ORANGE, GREEN)):
    ax.bar(x, [r[c] for r in d], color=col, width=.7)
    for r in d:
        if r[c] >= .5: ax.text(r["written"], r[c] + 1.3, r1(r[c]), ha="center", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=.8))
    ax.axvline(299, color=INK, lw=1, zorder=0); ax.axvline(300, color=INK, lw=1, ls=":", zorder=0); ax.set_ylim(0, 64); ax.set_ylabel("回の割合（%）"); ax.text(294, 50, f"{k}\n外れの平均 {r1(OUT['main'][k]['mean_off'], 2)}個", fontsize=10.5, va="center")
axs[0].text(298.9, 58, "本当の数", ha="right", fontsize=9.5); axs[0].text(300.1, 58, "帳面の数", fontsize=9.5)
axs[2].set_xticks(x); axs[2].set_xlabel("書いた数（個）"); fig.suptitle("本当は299個の箱：外れの平均はほぼ同じで、書いた数は帳面の300へ寄る", fontsize=12.5); fig.tight_layout()
save(fig, f"a{NO}_written_numbers.png", SOURCE + "。本当は299個の箱を20万回")
# 図2
fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.3)); xs = [r["true"] for r in by_true]
for ax, f, lab in ((axs[0], "true_pct", "本当の数を書いた回（%）"), (axs[1], "book_pct", "300と書いた回（%）")):
    ax.plot(xs, [r["once_" + f] for r in by_true], "o-", color=BLUE, label=ONE); ax.plot(xs, [r["upto3_" + f] for r in by_true], "o-", color=ORANGE, label=UPTO)
    ax.axvline(300, color=INK, lw=1, ls=":"); ax.set_ylim(0, 80); ax.set_xticks(xs); ax.set_xlabel("箱の本当の数（個。点線は帳面の数）"); ax.set_ylabel(lab)
axs[0].legend(frameon=False, loc="upper left"); axs[0].set_title("合う回が増えるのは、帳面が正しい箱だけ", fontsize=12); axs[1].set_title("帳面に近い箱ほど、300と書く回が増える", fontsize=12); fig.tight_layout()
save(fig, f"a{NO}_by_true_number.png", SOURCE + "。20万回ずつ")
# 図3
fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.3)); xs = np.arange(len(by_tries)); ax = axs[0]
ax.plot(xs, [r["book_pct"] for r in by_tries], "o:", color=ORANGE, label="300（帳面の数）と書く"); ax.plot(xs, [r["true_pct"] for r in by_tries], "o-", color=ORANGE, label="299（本当の数）と書く")
for i, r in enumerate(by_tries): ax.text(i, r["book_pct"] + (3 if i else -7), r1(r["book_pct"]), ha="center", fontsize=9.5); ax.text(i, r["true_pct"] + (3 if i < 1 else -7), r1(r["true_pct"]), ha="center", fontsize=9.5)
ax.set_ylim(-6, 105); ax.set_ylabel("回の割合（%）"); ax.legend(frameon=False, loc="upper left"); ax.set_title("数え直すほど、300と書く回が増える", fontsize=12)
ax = axs[1]; ax.bar(xs, [r["mean_off"] for r in by_tries], color=ORANGE, width=.6)
for i, r in enumerate(by_tries): ax.text(i, r["mean_off"] + .02, r1(r["mean_off"], 2), ha="center", fontsize=9.5)
ax.set_ylim(0, 1.2); ax.set_ylabel("外れの平均（個）"); ax.set_title("外れの平均は、主な場ではほぼ1個のまま", fontsize=12)
for ax in axs: ax.set_xticks(xs, [f"{r['tries']}回" for r in by_tries]); ax.set_xlabel("数える回数の上限")
fig.tight_layout(); save(fig, f"a{NO}_by_tries.png", SOURCE + "。本当は299個の箱を20万回ずつ")
print(json.dumps(nice(OUT), ensure_ascii=False, indent=0)[1200:])
