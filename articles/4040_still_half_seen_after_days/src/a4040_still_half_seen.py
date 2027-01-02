"""記事4040：半分以上見えていた葉のうち、何日かあとにも半分以上見えている葉の割合を、毎日40枚落ちる所と80枚落ちる所で数える"""
import csv, json, time
from common import *
NO, START, DAYS, OUT = 4040, 6, 10, {}
SHOW = (1, 2, 5, 10); PER = (40, 80)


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
    with open(path, encoding="utf-8") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def lay(rng, n, gather=False, **kw):
    leaves = drop(rng, n, **kw)
    if gather: leaves[:, :2] = (50 + rng.normal(0, 25, (n, 2))) % SIDE          # 真ん中に寄って落ちる（縦横の標準偏差25cm。端を出たら反対側へ）
    return leaves


def follow(rng, k, start=START, line=.5, grid=GRID, **kw):
    """始めの葉を積んだあと、葉を1枚ずつ足していく。選んだ葉ごとに [外れた日（残れば99）, 外れるまでに見える所を隠した葉の枚数, 始めの見える割合]"""
    m = k * start; cells = cells_of(lay(rng, k * (start + DAYS), **kw), grid); size = np.array([len(q) for q in cells]); top, _, seen = look_down(cells[:m], grid)
    left = np.bincount(top[top >= 0], minlength=len(cells)); pick = seen >= line; gone = np.full(m, 99); hid = np.zeros(m, int)
    for j in range(m, len(cells)):
        t = top[cells[j]]; u, c = np.unique(t[t >= 0], return_counts=True); left[u] -= c; top[cells[j]] = j; left[j] = size[j]
        u = u[u < m]; u = u[pick[u] & (gone[u] == 99)]; hid[u] += 1; out = u[left[u] < line * size[u] - 1e-9]; gone[out] = (j - m) // k + 1
    return np.column_stack([gone, hid, seen])[pick]


def count(k, grounds, remake=0, **kw):
    return [follow(ground_rng(NO, g, remake), k, **kw) for g in range(grounds)]


def kept(a):
    """始めに選んだ枚数の平均と、日ごとの「まだ選んだ線以上に見える割合」（%）。地面を全部合わせた割合、±は地面1枚を1つの単位にした1.96×標準誤差"""
    s = np.array([len(x) for x in a], float); s_all = {"grounds": len(a), "start_mean": s.mean(), "days": {}}
    for d in range(1, DAYS + 1):
        v = np.array([(x[:, 0] > d).sum() for x in a], float); q = v.sum() / s.sum(); s_all["days"][d] = {"pct": 100 * q, "pm": 196 * (v - q * s).std(ddof=1) / np.sqrt(len(a)) / s.mean(), "mean_of_grounds": 100 * (v / s).mean()}
    return s_all


def look_again(k, grounds):
    """別の作り：日ごとに、その日までの葉を全部積み直して上から見て、選んだ葉を数え直す。食い違った葉の数を返す"""
    bad = total = 0
    for g in range(grounds):
        cells = cells_of(drop(ground_rng(NO, g), k * (START + DAYS))); m = k * START; pick = look_down(cells[:m])[2] >= .5; f = follow(ground_rng(NO, g), k)
        for d in range(1, DAYS + 1): now = look_down(cells[:m + k * d])[2][:m][pick] >= .5; bad += int((now != (f[:, 0] > d)).sum()); total += len(now)
    return {"leaves_a_day": k, "grounds": grounds, "looked": total, "different": bad}


def uncovered_kept(k, grounds):
    """丸見えの葉（あとの葉のどれとも重ならない葉）が、丸見えのまま残る割合（%）と式"""
    m = k * START; v = np.zeros(5)
    for g in range(grounds):
        hit = np.triu(overlaps(drop(ground_rng(NO, g), k * (START + DAYS))), 1)[:m]; u = ~hit[:, :m].any(1); v += [u.sum()] + [(u & ~hit[:, :m + k * d].any(1)).sum() for d in SHOW]
    p = meet_share(3, 3, 3, 3); return {"start_mean": v[0] / grounds, "pct": {d: 100 * v[i + 1] / v[0] for i, d in enumerate(SHOW)}, "formula_pct": {d: 100 * (1 - p) ** (k * d) for d in SHOW}}


T0 = time.time()
got = rounded(field_check()); assert got == FIELD_EXPECTED
OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

# ---- 数える ----
OUT["main"], OUT["other_seed_1000"], raw = {}, {}, {}
for k in PER:
    a = raw[k] = count(k, 100); s = kept(a); z = [kept(count(k, 100, r)) for r in range(1, 6)]
    for d in SHOW: v = [x["days"][d]["pct"] for x in z]; s["days"][d]["remake"] = [min(v), max(v)]; s["days"][d]["remake_inside"] = min(v) <= s["days"][d]["pct"] <= max(v)
    OUT["main"][k] = s; b = count(k, 1000, 9); OUT["other_seed_1000"][k] = kept(b); every = np.concatenate(b)
    lost = every[every[:, 0] <= 5]; OUT.setdefault("hiders_until_lost_in_5_days", {})[k] = {"lost_leaves": len(lost), "pct_1_2_3_4_5more": [100 * (lost[:, 1] == q).mean() for q in (1, 2, 3, 4)] + [100 * (lost[:, 1] >= 5).mean()], "mean": lost[:, 1].mean()}
    OUT.setdefault("by_first_seen_share", {})[k] = {name: {"share_of_leaves_pct": 100 * w.mean(), **{f"day{d}": 100 * (every[w, 0] > d).mean() for d in SHOW}} for name, w in
        (("50_to_60pct", every[:, 2] < .6), ("60_to_80pct", (every[:, 2] >= .6) & (every[:, 2] < .8)), ("80_to_100pct", (every[:, 2] >= .8) & (every[:, 2] < 1)), ("100pct", every[:, 2] == 1))}
OUT["uncovered"] = {k: uncovered_kept(k, 100) for k in PER}
WAYS = [("始めに3日分", dict(start=3)), ("始めに12日分", dict(start=12)), ("4分の1以上見える線", dict(line=.25)), ("4分の3以上見える線", dict(line=.75)), ("葉の半径2cm", dict(radii=(2.,))), ("葉の半径4cm", dict(radii=(4.,))),
        ("縦横4対1の細長い葉", dict(kind="long")), ("半径2cmと4cmが半分ずつ", dict(kind="mixed")), ("真ん中に寄って落ちる", dict(gather=True))]
OUT["variants"] = [{"way": w, "leaves_a_day": k, **kept(count(k, 100, **kw))} for w, kw in WAYS for k in PER]
OUT["cell_size_40"] = {f"{1000 / g:g}mm": {k: {d: v["pct"] for d, v in kept(count(k, 40, grid=g))["days"].items() if d in SHOW} for k in PER} for g in (200, 400, 800)}
OUT["slow_check"] = [look_again(k, 20) for k in PER]
line = lambda w, k, s: [w, k, s["grounds"], s["start_mean"]] + [s["days"][d][q] for d in SHOW for q in ("pct", "pm")]
write_csv(RES / "kept_by_way.csv", ["way", "leaves_a_day", "grounds", "start_leaves"] + [f"day{d}_{q}" for d in SHOW for q in ("pct", "plus_minus")],
          [line("主な置き方", k, OUT["main"][k]) for k in PER] + [line("主な置き方・別の種", k, OUT["other_seed_1000"][k]) for k in PER] + [line(v["way"], v["leaves_a_day"], v) for v in OUT["variants"]])
write_csv(DATA / "kept_by_day.csv", ["day", "leaves40_pct", "leaves40_plus_minus", "leaves80_pct", "leaves80_plus_minus"], [[d] + [OUT["other_seed_1000"][k]["days"][d][q] for k in PER for q in ("pct", "pm")] for d in range(1, DAYS + 1)])
write_csv(DATA / "kept_by_ground.csv", ["leaves_a_day", "ground", "start"] + [f"day{d}" for d in SHOW], [[k, g, len(x)] + [int((x[:, 0] > d).sum()) for d in SHOW] for k in PER for g, x in enumerate(raw[k])])

# ---- 図1：日ごとの割合 ----
r0 = lambda v: f"{round_half_up(v, 0):.0f}%"
SOURCE = "作成者が置いた架空の地面（記事4040。乱数の種 4040、回数を増やした別の組。地面1,000枚）"
fig, ax = plt.subplots(figsize=(7.4, 4.4))
for k, c, dy in ((40, BLUE, 2.5), (80, PURPLE, -7)):
    v = [100] + [OUT["other_seed_1000"][k]["days"][d]["pct"] for d in range(1, DAYS + 1)]; ax.plot(range(DAYS + 1), v, "o-", color=c, label=f"毎日{k}枚落ちる所")
    for d in SHOW: ax.text(d + (.12 if k == 40 else -.1), v[d] + (dy if v[d] > 10 else 3), r0(v[d]), color=c, fontsize=11.5, fontweight="bold", ha="left" if k == 40 else "right")
ax.set_xlabel("葉を選んだ日からの日数"); ax.set_ylabel("まだ半分以上見えている葉（%）"); ax.set_ylim(0, 105); ax.set_xticks(range(DAYS + 1)); ax.legend(frameon=False)
ax.set_title("始めに半分以上見えていた葉のうち、あとの日も半分以上見える葉", fontsize=12.5)
save(fig, "a4040_kept_by_day.png", SOURCE)

# ---- 図2：同じ所を日ごとに見る ----
want = [OUT["main"][40]["days"][d]["pct"] for d in (2, 5)]; far = [abs(100 * (x[:, 0] > 2).mean() - want[0]) + abs(100 * (x[:, 0] > 5).mean() - want[1]) for x in raw[40]]; g = int(np.argmin(far)); OUT["example_ground"] = g
leaves = drop(ground_rng(NO, g), 640); cells = cells_of(leaves); pick = np.nonzero(look_down(cells[:240])[2] >= .5)[0]; NEWC = "#dedcd3"
fig, axes = plt.subplots(1, 3, figsize=(11, 4.5))
for ax, d in zip(axes, (0, 2, 5)):
    n = 240 + 40 * d; now = look_down(cells[:n])[2]; col = np.array([LIGHT] * n, object); col[240:] = NEWC; col[pick] = np.where(now[pick] >= .5, BLUE, BROWN)
    draw_ground(ax, leaves[:n], col, lw=.6); ax.set_xticks([]); ax.set_yticks([]); ax.set_title("選んだ日" if d == 0 else f"{d}日あと（{40 * d}枚増えた）", fontsize=12)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker="o", color=c, ls="", ms=11, label=t) for c, t in ((BLUE, "選んだ葉で、まだ半分以上見える"), (BROWN, "選んだ葉で、半分に届かなくなった"), (LIGHT, "始めから半分に届かない葉"), (NEWC, "あとから落ちた葉"))], loc="lower center", ncol=4, frameon=False, fontsize=10, bbox_to_anchor=(.5, .0))
save(fig, "a4040_same_ground.png", "作成者が置いた架空の地面（記事4040。乱数の種 4040）。毎日40枚の所で、2日・5日あとの割合が平均にいちばん近い地面（1m四方）", y=.0)

# ---- 図3：何枚に隠されて外れたか ----
fig, ax = plt.subplots(figsize=(7.4, 4.1)); at = np.arange(5)
for dx, k, c in ((-.2, 40, BLUE), (.2, 80, PURPLE)):
    v = OUT["hiders_until_lost_in_5_days"][k]["pct_1_2_3_4_5more"]; ax.bar(at + dx, v, .38, color=c, label=f"毎日{k}枚落ちる所")
    for i, q in enumerate(v): ax.text(i + dx, q + .8, r0(q), ha="center", fontsize=10.5)
ax.set_xticks(at, ["1枚", "2枚", "3枚", "4枚", "5枚以上"]); ax.set_xlabel("半分に届かなくなるまでに、見える所を隠した葉の枚数"); ax.set_ylabel("5日の間に外れた葉のうち（%）"); ax.legend(frameon=False); ax.set_ylim(0, None)
ax.set_title("1枚に乗られただけで外れた葉が、いちばん多い", fontsize=12.5)
save(fig, "a4040_how_many_hid.png", SOURCE)
(RES / f"a{NO}_main.json").write_text(json.dumps(tidy(OUT), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("秒", round(time.time() - T0))
