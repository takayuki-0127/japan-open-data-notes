"""記事4173：300個を数えてぴったり合った回のうち、見落としと二重が打ち消し合って合った回の割合。
まちがいがばらばらに起きる数え方と、気のそれた所にかたまる数え方で比べる"""
import csv, json
from common import *

NO = 4173
SOURCE = "出典：作成者が置いた架空のデータ（記事4173）。見落としも二重も、置いた割合は300個の平均で0.3%"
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


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows([nice(r) for r in rows])
    with open(path, encoding="utf-8") as f:
        assert all(len(r) == len(head) for r in csv.reader(f))


def r1(x, nd=1):
    return f"{round_half_up(x, nd):.{nd}f}"


def split_rates(r, share, frac):
    """1個ごとの割合 r を、気のそれた間の割合と、ほかの所の割合に分ける。全体の平均は r のまま"""
    return share * r / frac, (1 - share) * r / (1 - frac)


def lapse(rng, runs=RUNS, n=ITEMS, share=.8, frac=.02, length=10, one_kind=False, scale=1., miss=1., dbl=1.):
    """かたまる数え方。気のそれた間は全体の個数の frac を占め、1回に平均 length 個続く。
    まちがいの share がその間に起きる。one_kind なら、1つの間には見落としか二重の片方だけ"""
    r = rate(n) * scale; stay = 1 - 1 / length; start = frac / (1 - frac) / length
    m = np.zeros(runs, int); d = np.zeros(runs, int)
    on = rng.random(runs) < frac; kind = rng.random(runs) < .5
    for j in range(n):
        inn, out = split_rates(r[j], share, frac); u = rng.random(runs)
        if one_kind:
            pm = np.where(on, np.where(kind, 2 * inn, 0), out); pd = np.where(on, np.where(kind, 0, 2 * inn), out)
        else:
            pm = pd = np.where(on, inn, out)
        m += u < pm * miss; d += (u >= pm * miss) & (u < pm * miss + pd * dbl)
        v = rng.random(runs); new = np.where(on, v < stay, v < start)
        if one_kind: kind = np.where(new & ~on, rng.random(runs) < .5, kind)
        on = new
    return m, d


def exact(n=ITEMS, share=0., frac=.02, length=10, one_kind=False, scale=1., miss=1., dbl=1., half=60):
    """乱数を使わない表。「気のそれた間にいるか」と外れの大きさの組の割合を、1個ずつ進める。
    share=0 はばらばら。返す値は（ぴったり%, 合った回のうち打ち消し%, まちがいなし%, 外れの平均）"""
    r = rate(n) * scale
    if share == 0: states, start_p, move = [(1, 1)], [1.], np.array([[1.]])
    else:
        stay, start = 1 - 1 / length, frac / (1 - frac) / length
        inn, out = split_rates(1., share, frac)
        if one_kind:
            states = [(out, out), (2 * inn, 0), (0, 2 * inn)]; start_p = [1 - frac, frac / 2, frac / 2]
            move = np.array([[1 - start, start / 2, start / 2], [1 - stay, stay, 0], [1 - stay, 0, stay]])
        else:
            states = [(out, out), (inn, inn)]; start_p = [1 - frac, frac]; move = np.array([[1 - start, start], [1 - stay, stay]])
    s = np.array(states, float); p = np.zeros((len(s), 2 * half + 1)); p[:, half] = start_p; q = np.array(start_p, float)
    for x in r:
        a, b = s[:, :1] * x * miss, s[:, 1:] * x * dbl
        t = p * (1 - a - b); t[:, :-1] += a * p[:, 1:]; t[:, 1:] += b * p[:, :-1]
        p = move.T @ t; q = move.T @ (q * (1 - a - b)[:, 0])
    e = p.sum(0); z = q.sum()
    return e[half] * 100, (1 - z / e[half]) * 100, z * 100, (np.abs(np.arange(-half, half + 1)) * e).sum()


def look(m, d):
    z = m == d; c = m[z] > 0
    return {"right_pct": z.mean() * 100, "right_range": half_width(z) * 100, "cancel_in_right_pct": c.mean() * 100,
            "cancel_range": half_width(c) * 100, "no_slip_pct": (m + d == 0).mean() * 100, "right_by_cancel_pct": (z & (m > 0)).mean() * 100, "not_right_pct": (~z).mean() * 100, "slips_mean": (m + d).mean(),
            "off_mean": np.abs(m - d).mean()}


def scattered(rng, runs=RUNS, n=ITEMS, scale=1., miss=1., dbl=1.):
    r = rate(n) * scale
    return slips(rng, runs, r * miss, r * dbl)


check = rounded(field_check())
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": check, "all_equal": check == FIELD_EXPECTED}
assert OUT["field_check"]["all_equal"]

# 主な値と作り直し
A, B = "ばらばら", "かたまる"
SAY = {A: "ばらばらに起きる", B: "かたまって起きる"}
main = {A: scattered(rng_of()), B: lapse(rng_of())}
OUT["main"] = {k: look(*v) for k, v in main.items()}
OUT["table"] = {A: exact(), B: exact(share=.8)}
again = {A: [look(*scattered(rng_of(k))) for k in range(1, 6)], B: []}
for k in range(1, 6):
    g = rng_of(k); scattered(g); again[B].append(look(*lapse(g)))   # ばらばらの続きから引く
OUT["remake"] = {k: {c: [min(x[c] for x in v), max(x[c] for x in v)] for c in ("right_pct", "cancel_in_right_pct")} for k, v in again.items()}

# 決まりを変える
rows = []
def both(name, n=ITEMS, runs=RUNS, frac=.02, **k):
    a, b = look(*scattered(rng_of(), runs, n, **k)), look(*lapse(rng_of(), runs, n, frac=frac, **k))
    ta, tb = exact(n, **k), exact(n, share=.8, frac=frac, **k)
    rows.append([name, a["right_pct"], a["cancel_in_right_pct"], ta[1], b["right_pct"], b["cancel_in_right_pct"], tb[1]])
both("平均0.1%", scale=1 / 3)
rows.append(["平均0.3%（主な場）", *[OUT["main"][A][c] for c in ("right_pct", "cancel_in_right_pct")], OUT["table"][A][1],
             *[OUT["main"][B][c] for c in ("right_pct", "cancel_in_right_pct")], OUT["table"][B][1]])
both("平均0.5%", scale=5 / 3)
both("平均1.0%（気のそれた間は5%）", scale=10 / 3, frac=.05)
both("見落とし0.5%・二重0.1%", miss=5 / 3, dbl=1 / 3)
both("100個", 100, RUNS // 2); both("1,000個", 1000, RUNS // 2)
write_csv(RES / "by_rule.csv", ["rule", "scattered_right_pct", "scattered_cancel_pct", "scattered_cancel_table_pct", "lapse_right_pct", "lapse_cancel_pct", "lapse_cancel_table_pct"], rows)
OUT["by_rule"] = {r[0]: r[1:] for r in rows}

shape = [["まちがいの8割・全体の2%・1回10個（主な場）", *[OUT["main"][B][c] for c in ("right_pct", "cancel_in_right_pct", "off_mean")], OUT["table"][B][1]]]
for name, k in (("まちがいの5割がその間", dict(share=.5)), ("まちがいの9割5分がその間", dict(share=.95)), ("1回に平均3個", dict(length=3)),
                ("1回に平均30個", dict(length=30)), ("その間が全体の5%", dict(frac=.05)), ("1つの間に見落としか二重の片方だけ", dict(one_kind=True))):
    v = look(*lapse(rng_of(), **k)); shape.append([name, v["right_pct"], v["cancel_in_right_pct"], v["off_mean"], exact(**{"share": .8, **k})[1]])
write_csv(RES / "by_lapse_shape.csv", ["rule", "right_pct", "cancel_pct", "off_mean", "cancel_table_pct"], shape)
OUT["by_lapse_shape"] = {r[0]: r[1:] for r in shape}

# 個数を変えた表と、打ち消しが半分を超える個数
ns = list(range(50, 1001, 50)); line = [[n, *exact(n)[:2], *exact(n, share=.8)[:2]] for n in ns]
write_csv(DATA / "by_items_table.csv", ["items", "scattered_right_pct", "scattered_cancel_pct", "lapse_right_pct", "lapse_cancel_pct"], line)
def over_half(share):
    lo, hi = 50, 1000
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if exact(mid, share=share)[1] > 50: hi = mid
        else: lo = mid
    return hi
OUT["items_when_cancel_over_half"] = {A: over_half(0.), B: over_half(.8)}
a = look(*lapse(rng_of(), RUNS // 2, OUT["items_when_cancel_over_half"][B]))
OUT["counted_at_lapse_half_items"] = a

# 図1：合った回の内わけ
fig, ax = plt.subplots(figsize=(8, 3.9))
for y, (k, c) in zip((1, 0), ((A, BLUE), (B, BROWN))):
    v = OUT["main"][k]; can = v["right_pct"] - v["no_slip_pct"]
    ax.barh(y, can, color=c, edgecolor=c, height=.56); ax.barh(y, v["no_slip_pct"], left=can, color="white", edgecolor=c, lw=1.6, height=.56)
    ax.text(can / 2, y, f"{r1(can)}%", color="white", ha="center", va="center", fontsize=10.5)
    ax.text(can + v["no_slip_pct"] / 2, y, f"まちがいなし {r1(v['no_slip_pct'])}%", ha="center", va="center", fontsize=10.5)
    ax.text(v["right_pct"] + .8, y, f"ぴったり {r1(v['right_pct'])}%\nうち打ち消し 約{r1(v['cancel_in_right_pct'], 0)}%", va="center", fontsize=10.5)
ax.set_yticks([1, 0], ["ばらばらに\n起きる", "かたまって\n起きる"]); ax.set_xlim(0, 72); ax.set_xlabel("20万回のうちの割合（%）")
ax.set_title("ぴったり合った回の内わけ（塗った所が、打ち消し合って合った回）", fontsize=12.5)
save(fig, "a4173_right_split.png", SOURCE, y=-.03)

# 図2：まちがいの起きる所（1行が1回。合った回と打ち消しの回の数が、20万回の割合に近い25回の組を選ぶ）
def places(rng, runs, lump):
    r = rate(ITEMS); stay, start = .9, .02 / .98 / 10; on = rng.random(runs) < .02; o = np.zeros((runs, ITEMS), int)
    for j in range(ITEMS):
        inn, out = split_rates(r[j], .8, .02); p = np.where(on, inn, out) if lump else r[j]
        u = rng.random(runs); o[:, j] = np.where(u < p, -1, np.where(u < 2 * p, 1, 0)); v = rng.random(runs); on = np.where(on, v < stay, v < start)
    return o
fig, axs = plt.subplots(2, 1, figsize=(8.4, 7), sharex=True); rec = []
for ax, lump, k, c in zip(axs, (False, True), (A, B), (BLUE, BROWN)):
    v = OUT["main"][k]; want = [round(25 * v["right_pct"] / 100), round(25 * (v["right_pct"] - v["no_slip_pct"]) / 100)]
    for group in range(2, 500):
        o = places(np.random.default_rng([NO, group]), 25, lump); hit = o.sum(1) == 0
        if [int(hit.sum()), int((hit & (np.abs(o).sum(1) > 0)).sum())] == want: break
    else: raise SystemExit("近い組がない")
    OUT["drawn_25runs_" + k] = {"right": want[0], "cancel": want[1]}
    for i, row in enumerate(o):
        e, s = row.sum(), np.abs(row).sum(); hit = e == 0 and s > 0
        if hit: ax.axhspan(i - .45, i + .45, color="#dce9f9" if not lump else "#e9ddd1", zorder=0)
        for w, mk in ((-1, "x"), (1, "o")):
            x = np.flatnonzero(row == w) + 1; ax.scatter(x, np.full(len(x), i), marker=mk, s=26, color=c, lw=1.4, facecolor=None if w < 0 else "none", edgecolor=None if w < 0 else c)
            rec += [[k, i + 1, int(a), "見落とし" if w < 0 else "二重"] for a in x]
        ax.text(306, i, f"{300 + e}", va="center", fontsize=7.5, color=INK)
    ax.set_ylim(25, -1.2); ax.set_xlim(0, 318); ax.set_yticks([]); ax.set_ylabel("25回（1行が1回）")
    ax.set_title(f"{SAY[k]}：合ったのは{want[0]}回、うち打ち消しは{want[1]}回（色の帯）", fontsize=11)
axs[1].set_xlabel("何個目で起きたか（×は見落とし、○は二重、右の数字は数えた数。20万回の割合に近い25回の組を選んだ）", fontsize=10)
save(fig, "a4173_where_slips.png", SOURCE, y=.03)
write_csv(DATA / "places_25runs.csv", ["way", "run", "item", "slip"], rec)

# 図3：個数と打ち消し
fig, ax = plt.subplots(figsize=(8, 4.6)); t = np.array(line)
for col, k, c, n0 in ((2, A, BLUE, (100, 300, 1000)), (4, B, BROWN, (100, 300, 1000))):
    ax.plot(t[:, 0], t[:, col], color=c, lw=2, label=SAY[k])
    y = [OUT["by_rule"][x][1 if k == A else 4] for x in ("100個", "平均0.3%（主な場）", "1,000個")]; ax.scatter(n0, y, color=c, edgecolor=INK, s=46, zorder=3)
    ax.text(320, y[1] - 3.5, f"300個で約{r1(y[1], 0)}%", color=c, va="top")
ax.axhline(50, color=INK, ls=":", lw=1); ax.text(995, 47, "半分", ha="right", va="top", fontsize=9)
ax.set_xlim(0, 1030); ax.set_ylim(0, 104); ax.set_xlabel("箱の中の個数"); ax.set_ylabel("合った回のうち、打ち消し合って合った回（%）")
ax.set_title("個数が多いほど、合った回は打ち消しで合っている（線は表の値、点は数えた値）", fontsize=12); ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .08))
save(fig, "a4173_cancel_by_items.png", SOURCE)

(RES / "a4173_main.json").write_text(json.dumps(nice(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
