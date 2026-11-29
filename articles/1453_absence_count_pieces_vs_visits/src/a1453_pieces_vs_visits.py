"""1453 何個口かの荷物を個数で数えると、不在の数と再配達の数はどれだけ多く見え、実際に回った訪問の数とどれだけずれるか（架空の配送、seed 1453）"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, GREEN, LIGHT

T0 = time.time()
SEED = 1453
SRC = "出典：架空の配送の記録（作成者が置いた荷物の数・不在のしやすさからの乱数、seed 1453）"
rng = np.random.default_rng(SEED)

DAYS = 300
ADDR_MIN, ADDR_MAX = 100, 140          # 1日に1回目に回る届け先の数（この間で一様）
MAX_VISITS = 3                         # 1つの届け先に回るのは3回まで（そのあとは持ち帰って預かる）
SPREAD = 4.0                           # 届け先ごとの不在のしやすさの散らばり（山形の乱数の集まり具合）
# 1つの届け先に同じ日に届く送り状の数（1＋追加）
SHIP_EXTRA = {"home": ([0, 1, 2], [0.85, 0.12, 0.03]), "office": ([0, 1, 2, 3], [0.4, 0.3, 0.2, 0.1])}
# 1つの送り状の個数（何個口か）。1個のほかの割合を mult 倍する
PIECES = {"home": ([2, 3], [0.07, 0.03]), "office": ([2, 3, 4, 5], [0.2, 0.12, 0.08, 0.05])}
# 不在のしやすさの平均（家宛て・会社宛て）
ABSENCE = {"same": (0.17, 0.17), "base": (0.20, 0.04), "reverse": (0.15, 0.25)}
ABS_LABEL = {"same": "家宛てと会社宛てで同じ", "base": "会社宛てのほうが不在しにくい（基本）", "reverse": "会社宛てのほうが不在しやすい"}


def pick(vals, probs, n):
    return rng.choice(vals, size=n, p=probs)


def bshape(m, n):
    return rng.beta(m * SPREAD, (1 - m) * SPREAD, n)


def simulate(office_share=0.2, mult=1.0, absence="base", days=DAYS, keep=False):
    n_addr = rng.integers(ADDR_MIN, ADDR_MAX + 1, days)
    day = np.repeat(np.arange(days), n_addr)
    n = len(day)
    office = rng.random(n) < office_share
    ships = np.empty(n, int)
    pieces = np.zeros(n, int)
    for t, m in (("home", ~office), ("office", office)):
        k = int(m.sum())
        v, p = SHIP_EXTRA[t]
        ships[m] = 1 + pick(v, p, k)
        pv, pp = PIECES[t]
        pp = list(np.array(pp) * mult)
        probs = [1 - sum(pp)] + pp
        tot = np.zeros(k, int)
        for j in range(ships[m].max()):
            has = ships[m] > j
            tot += np.where(has, pick([1] + pv, probs, k), 0)
        pieces[m] = tot
    ah, ao = ABSENCE[absence]
    p_abs = np.where(office, bshape(ao, n), bshape(ah, n))
    # 1回目から3回目まで。不在なら次の日にもう一度回る
    absent = rng.random((n, MAX_VISITS)) < p_abs[:, None]
    reached = np.ones((n, MAX_VISITS), bool)
    for v in range(1, MAX_VISITS):
        reached[:, v] = reached[:, v - 1] & absent[:, v - 1]
    abs_v = absent & reached
    visits = reached.sum(1)
    absent_visits = abs_v.sum(1)
    re_visits = visits - 1
    out = dict(
        addresses=n, shipments=int(ships.sum()), pieces=int(pieces.sum()),
        visits=int(visits.sum()), first_visits=n, revisits=int(re_visits.sum()),
        absent_visits=int(absent_visits.sum()), absent_shipments=int((absent_visits * ships).sum()),
        absent_pieces=int((absent_visits * pieces).sum()),
        revisit_shipments=int((re_visits * ships).sum()), revisit_pieces=int((re_visits * pieces).sum()),
        attempt_shipments=int((visits * ships).sum()), attempt_pieces=int((visits * pieces).sum()),
        first_absent_visits=int(abs_v[:, 0].sum()), first_absent_pieces=int((abs_v[:, 0] * pieces).sum()),
        first_absent_shipments=int((abs_v[:, 0] * ships).sum()),
        never_delivered_addresses=int(abs_v[:, -1].sum()), never_delivered_pieces=int((abs_v[:, -1] * pieces).sum()),
    )
    out["first_absence_rate_visits"] = out["first_absent_visits"] / n
    out["first_absence_rate_shipments"] = out["first_absent_shipments"] / out["shipments"]
    out["first_absence_rate_pieces"] = out["first_absent_pieces"] / out["pieces"]
    out["absent_pieces_per_absent_visit"] = out["absent_pieces"] / out["absent_visits"]
    out["absent_shipments_per_absent_visit"] = out["absent_shipments"] / out["absent_visits"]
    out["revisit_pieces_per_revisit"] = out["revisit_pieces"] / out["revisits"]
    out["attempt_pieces_per_visit"] = out["attempt_pieces"] / out["visits"]
    out["pieces_per_address"] = out["pieces"] / n
    # 日ごと
    df = pd.DataFrame(dict(day=day, office=office, ships=ships, pieces=pieces, visits=visits,
                           absent_visits=absent_visits, abs_pieces=absent_visits * pieces,
                           first_abs=abs_v[:, 0], first_abs_pieces=abs_v[:, 0] * pieces))
    dd = df.groupby("day").agg(addresses=("visits", "size"), pieces=("pieces", "sum"), visits=("visits", "sum"),
                               absent_visits=("absent_visits", "sum"), absent_pieces=("abs_pieces", "sum"),
                               first_abs=("first_abs", "sum"), first_abs_pieces=("first_abs_pieces", "sum"))
    dd["absent_ratio"] = dd.absent_pieces / dd.absent_visits
    dd["rate_visits_pct"] = 100 * dd.first_abs / dd.addresses
    dd["rate_pieces_pct"] = 100 * dd.first_abs_pieces / dd.pieces
    out["daily_absent_ratio_p10_p90"] = [float(np.percentile(dd.absent_ratio, 10)), float(np.percentile(dd.absent_ratio, 90))]
    out["daily_rate_gap_pt_p10_p90"] = [float(np.percentile(dd.rate_pieces_pct - dd.rate_visits_pct, 10)),
                                        float(np.percentile(dd.rate_pieces_pct - dd.rate_visits_pct, 90))]
    out["share_days_pieces_rate_lower"] = float((dd.rate_pieces_pct < dd.rate_visits_pct).mean())
    if keep:
        return out, df, dd
    return out


main, df, dd = simulate(keep=True)
r = lambda x, k=3: round(float(x), k)
by_type = {}
for nm, m in (("home", ~df.office), ("office", df.office)):
    s = df[m]
    by_type[nm] = dict(share_of_addresses_pct=r(100 * m.mean(), 2), share_of_pieces_pct=r(100 * s.pieces.sum() / df.pieces.sum(), 2),
                       share_of_first_absent_visits_pct=r(100 * s.first_abs.sum() / df.first_abs.sum(), 2),
                       share_of_first_absent_pieces_pct=r(100 * s.first_abs_pieces.sum() / df.first_abs_pieces.sum(), 2),
                       pieces_per_address=r(s.pieces.mean()), first_absence_rate_pct=r(100 * s.first_abs.mean(), 2))

# 確かめ：27通り
rows = []
for os_ in (0.1, 0.2, 0.4):
    for mult in (0.5, 1.0, 2.0):
        for ab in ("same", "base", "reverse"):
            g = simulate(os_, mult, ab)
            rows.append(dict(office_share=os_, multi_piece_mult=mult, absence_setting=ab,
                             pieces_per_address=r(g["pieces_per_address"]),
                             first_absence_visits_pct=r(100 * g["first_absence_rate_visits"], 2),
                             first_absence_pieces_pct=r(100 * g["first_absence_rate_pieces"], 2),
                             absent_pieces_per_absent_visit=r(g["absent_pieces_per_absent_visit"]),
                             revisit_pieces_per_revisit=r(g["revisit_pieces_per_revisit"]),
                             attempt_pieces_per_visit=r(g["attempt_pieces_per_visit"])))
grid = pd.DataFrame(rows)
grid["rate_gap_pt"] = (grid.first_absence_pieces_pct - grid.first_absence_visits_pct).round(2)
grid.to_csv(RES / "grid.csv", index=False)

# データ：1日目の届け先
d1 = df[df.day == 0].copy()
d1.insert(0, "address_no", np.arange(1, len(d1) + 1))
d1["type"] = np.where(d1.office, "office", "home")
d1[["address_no", "type", "ships", "pieces", "visits", "absent_visits", "first_abs"]].rename(
    columns=dict(ships="shipments", first_abs="absent_first_visit")).assign(absent_first_visit=lambda x: x.absent_first_visit.astype(int)).to_csv(
    DATA / "day1_addresses.csv", index=False)
dd.reset_index().round(4).to_csv(RES / "by_day.csv", index=False)

res = dict(
    setting=dict(days=DAYS, addresses_per_day=[ADDR_MIN, ADDR_MAX], office_share=0.2, max_visits=MAX_VISITS,
                 shipments_extra=SHIP_EXTRA, pieces_other_than_one=PIECES, absence_mean=ABSENCE, spread=SPREAD),
    totals={k: main[k] for k in ("first_absent_visits", "first_absent_shipments", "first_absent_pieces", "addresses", "shipments", "pieces", "visits", "first_visits", "revisits", "absent_visits",
                                 "absent_shipments", "absent_pieces", "revisit_shipments", "revisit_pieces",
                                 "attempt_shipments", "attempt_pieces", "never_delivered_addresses", "never_delivered_pieces")},
    ratios=dict(first_absent_pieces_per_first_absent_visit=r(main["first_absent_pieces"] / main["first_absent_visits"]),
                first_absent_shipments_per_first_absent_visit=r(main["first_absent_shipments"] / main["first_absent_visits"]),
                absent_pieces_per_absent_visit=r(main["absent_pieces_per_absent_visit"]),
                absent_shipments_per_absent_visit=r(main["absent_shipments_per_absent_visit"]),
                revisit_pieces_per_revisit=r(main["revisit_pieces_per_revisit"]),
                revisit_shipments_per_revisit=r(main["revisit_shipments"] / main["revisits"]),
                attempt_shipments_per_visit=r(main["attempt_shipments"] / main["visits"]),
                attempt_pieces_per_visit=r(main["attempt_pieces_per_visit"]),
                pieces_per_address=r(main["pieces_per_address"]),
                pieces_per_shipment=r(main["pieces"] / main["shipments"])),
    first_absence_rate_pct=dict(visits=r(100 * main["first_absence_rate_visits"], 2),
                                shipments=r(100 * main["first_absence_rate_shipments"], 2),
                                pieces=r(100 * main["first_absence_rate_pieces"], 2)),
    attempt_pieces_minus_visits=main["attempt_pieces"] - main["visits"],
    attempt_pieces_over_visits_pct=r(100 * (main["attempt_pieces"] / main["visits"] - 1), 2),
    absent_pieces_over_visits_pct=r(100 * (main["absent_pieces"] / main["absent_visits"] - 1), 2),
    revisit_pieces_over_visits_pct=r(100 * (main["revisit_pieces"] / main["revisits"] - 1), 2),
    daily=dict(absent_ratio_p10_p90=[r(x) for x in main["daily_absent_ratio_p10_p90"]],
               rate_gap_pt_p10_p90=[r(x, 2) for x in main["daily_rate_gap_pt_p10_p90"]],
               share_days_pieces_rate_lower_pct=r(100 * main["share_days_pieces_rate_lower"], 2)),
    by_type=by_type,
    grid=dict(n=len(grid),
              absent_pieces_per_absent_visit_range=[float(grid.absent_pieces_per_absent_visit.min()), float(grid.absent_pieces_per_absent_visit.max())],
              revisit_pieces_per_revisit_range=[float(grid.revisit_pieces_per_revisit.min()), float(grid.revisit_pieces_per_revisit.max())],
              rate_gap_pt_range=[float(grid.rate_gap_pt.min()), float(grid.rate_gap_pt.max())]),
)
for ab in ABSENCE:
    s = grid[grid.absence_setting == ab]
    res["grid"][f"rate_gap_pt_range_{ab}"] = [float(s.rate_gap_pt.min()), float(s.rate_gap_pt.max())]
    res["grid"][f"absent_pieces_per_absent_visit_range_{ab}"] = [float(s.absent_pieces_per_absent_visit.min()), float(s.absent_pieces_per_absent_visit.max())]

# 図1：数える単位ごとの数（300日の合計）
fig, ax = plt.subplots(figsize=(7.6, 4.3))
cats = ["1回目の不在", "再配達", "回った数（1回目＋再配達）"]
unitv = {"訪問で数える": [main["first_absent_visits"], main["revisits"], main["visits"]],
         "送り状で数える": [main["first_absent_shipments"], main["revisit_shipments"], main["attempt_shipments"]],
         "個数で数える": [main["first_absent_pieces"], main["revisit_pieces"], main["attempt_pieces"]]}
x = np.arange(3); w = 0.26
for i, (lab, v) in enumerate(unitv.items()):
    vv = np.array(v) / np.array(unitv["訪問で数える"])
    bb = ax.bar(x + (i - 1) * w, vv, w, color=[BLUE, LIGHT, ORANGE][i], label=lab)
    for b_, a, c in zip(bb, vv, v):
        ax.text(b_.get_x() + b_.get_width() / 2, a + 0.02, f"{a:.3f}倍\n{c:,}", ha="center", fontsize=7.5)
ax.set_xticks(x, cats)
ax.set_ylim(0, 2.2)
ax.set_ylabel("訪問で数えた数に対する倍率")
ax.set_title("同じ300日の記録を、訪問・送り状・個数で数えた数（基本の置き方）")
ax.legend(frameon=False, fontsize=9, loc="upper left")
save(fig, "a1453_units.png", SRC)

# 図2：家宛て・会社宛ての割合
fig, ax = plt.subplots(figsize=(7.6, 4.0))
items = [("届け先の数", "share_of_addresses_pct"), ("個数", "share_of_pieces_pct"),
         ("1回目の不在（訪問）", "share_of_first_absent_visits_pct"), ("1回目の不在（個数）", "share_of_first_absent_pieces_pct")]
y = np.arange(len(items))[::-1]
h = [by_type["home"][k] for _, k in items]
o = [by_type["office"][k] for _, k in items]
ax.barh(y, h, color=BLUE, label="家宛て")
ax.barh(y, o, left=h, color=ORANGE, label="会社宛て")
for yy, a, b in zip(y, h, o):
    ax.text(a / 2, yy, f"{a:.2f}%", ha="center", va="center", color="white", fontsize=9)
    if b >= 8:
        ax.text(a + b / 2, yy, f"{b:.2f}%", ha="center", va="center", color="white", fontsize=9)
    else:
        ax.text(101, yy, f"{b:.2f}%", ha="left", va="center", color=ORANGE, fontsize=9)
ax.set_yticks(y, [a for a, _ in items])
ax.set_xlim(0, 100)
ax.set_xlabel("割合（%）")
ax.set_title("家宛てと会社宛ての割合（基本の置き方）", pad=26)
ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, 0.995), ncol=2)
save(fig, "a1453_home_office.png", SRC)

# 図3：27通りの、不在の率の差（個数−訪問）
fig, ax = plt.subplots(figsize=(7.6, 4.2))
cl = {"same": GRAY, "base": BLUE, "reverse": ORANGE}
for ab in ABSENCE:
    s = grid[grid.absence_setting == ab]
    ax.scatter(s.absent_pieces_per_absent_visit, s.rate_gap_pt, color=cl[ab], label=ABS_LABEL[ab], s=28)
ax.axhline(0, color=GRAY, lw=0.8)
ax.set_xlabel("不在だった訪問1回あたりの個数（個）")
ax.set_ylabel("1回目の不在率の差（ポイント）\n個数で数えた率 − 訪問で数えた率", linespacing=1.6)
ax.set_title("27通り：不在の数のふくらみと、不在率の差")
ax.legend(frameon=False, fontsize=8.5)
save(fig, "a1453_grid.png", SRC)

run_sec = round(time.time() - T0, 1)
(RES / "a1453_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))
print("sec", run_sec)
