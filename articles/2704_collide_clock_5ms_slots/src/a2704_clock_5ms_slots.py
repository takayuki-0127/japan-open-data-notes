"""2704 機器の時計が±5msずれると、枠の初めにそろえる決まりで届く割合はどれだけ下がるか（企画159 場面8）"""
import json, csv, time
import numpy as np
from common import *

T0 = time.time()
R = lambda x, nd=3: round_half_up(x, nd)
SRC = "出典：作成者が置いた架空のデータ（記事2704）"
F = make_field()
fc = field_check(F)
NT = sum(len(r["t"]) for r in F)
LAM = N_DEV * RATE_PER_MIN / 60000.0          # 1ms あたりの知らせの数（1/60）


def starts(r, W=MSG_MS, a=CLOCK_SLOT_MS, per_send_rng=None):
    """枠の幅 W の枠の初めにそろえ、時計のずれ（台ごとに共通の場の cslot を ±a に伸び縮み）を足した送り始め"""
    base = np.ceil(r["t"] / W) * W
    if a == 0:
        return base
    if per_send_rng is not None:
        return base + per_send_rng.uniform(-a, a, len(base))
    return base + (r["cslot"] / CLOCK_SLOT_MS * a)[r["dev"]]


def deliv(Fs, **kw):
    ok = n = 0
    for r in Fs:
        s = starts(r, **kw); ok += int((~collide(s)).sum()); n += len(s)
    return ok / n * 100


def formula(W, a):
    """目安：枠ごとの知らせの数 G＝W/60 がでたらめに起きる回数で、2つのずれの差 D（−2a〜2a の三角の形）が独立と置く。
    j 枠先の知らせと重なる見込み p_j＝P(|j×W＋D|＜10)。届く割合＝exp(−G×(p_0＋2×Σ p_j))"""
    G = LAM * W
    if a == 0:
        return np.exp(-G) * 100
    d = (np.arange(400000) + 0.5) / 400000 * 4 * a - 2 * a            # D の格子
    dens = (2 * a - np.abs(d)) / (4 * a * a)                           # 三角の形の密度
    step = 4 * a / 400000
    tot = 0.0
    for j in range(0, 10):
        pj = np.sum(dens[np.abs(j * W + d) < MSG_MS]) * step
        tot += pj if j == 0 else 2 * pj
    return np.exp(-G * tot) * 100


def breakdown(Fs, **kw):
    """消えた知らせを、重なった相手が同じ枠だけ・となりの枠だけ・両方に分ける"""
    same = nb = both = n = 0
    for r in Fs:
        W = kw.get("W", MSG_MS)
        s = starts(r, **kw); k = np.ceil(r["t"] / W).astype(np.int64)
        o = np.argsort(s, kind="stable"); s, k = s[o], k[o]
        hs = np.zeros(len(s), bool); hn = np.zeros(len(s), bool)
        lag = 1
        while True:
            m = (s[lag:] - s[:-lag]) < MSG_MS
            if not m.any(): break
            i = np.flatnonzero(m); sm = k[i] == k[i + lag]
            hs[i[sm]] = True; hs[i[sm] + lag] = True; hn[i[~sm]] = True; hn[i[~sm] + lag] = True
            lag += 1
        same += int((hs & ~hn).sum()); nb += int((hn & ~hs).sum()); both += int((hs & hn).sum()); n += len(s)
    return {"lost_same_only_pct": R(same / n * 100), "lost_neighbor_only_pct": R(nb / n * 100),
            "lost_both_pct": R(both / n * 100), "lost_pct": R((same + nb + both) / n * 100)}


rand_ok = 100 - sum(collide(r["t"]).sum() for r in F) / NT * 100
exact = deliv(F, a=0)
sk5 = deliv(F, a=5.0)
rng = np.random.default_rng(2704)
per_send5 = deliv(F, a=5.0, per_send_rng=rng)
main = {"slot_exact_pct": R(exact), "skew5_pct": R(sk5), "drop_pt": R(exact - sk5), "random_pct": R(rand_ok),
        "skew5_minus_random_pt": R(sk5 - rand_ok), "skew5_per_send_pct": R(per_send5),
        "formula_exact_pct": R(formula(10.0, 0)), "formula_skew_pct": R(formula(10.0, 5.0)),
        "formula_random_pct": R(np.exp(-2 * LAM * MSG_MS) * 100)}
# ±1・±2・±5ms で、消えた知らせの組がそっくり同じか
same_set = True
for r in F:
    h5 = collide(starts(r, a=5.0))
    for a in [1.0, 2.0]:
        same_set &= bool(np.array_equal(collide(starts(r, a=a)), h5))
main["same_lost_set_1_2_5"] = same_set
# 2つのずれの差が負になる割合（1時間目、全台の組。となりの枠と重なる見込み、式どおり1/2）
cs = F[0]["cslot"]; dd = np.subtract.outer(cs, cs)[np.triu_indices(N_DEV, 1)]
main["neg_diff_share_pct"] = R((dd < 0).mean() * 100)
br = {"枠10ms・ずれなし": breakdown(F, a=0), "枠10ms・±5ms": breakdown(F, a=5.0)}
main["breakdown"] = br
print("main", round(time.time() - T0, 1), flush=True)

# ---- 確かめ1：枠の幅（余白）×ずれの幅 ----
grid = []
for W in [10.0, 11.0, 12.0, 15.0, 20.0]:
    for a in [0.0, 1.0, 2.0, 5.0, 10.0]:
        grid.append({"slot_ms": W, "margin_ms": W - MSG_MS, "skew_half_ms": a, "deliv_pct": R(deliv(F, W=W, a=a)),
                     "formula_pct": R(formula(W, a))})
print("grid", round(time.time() - T0, 1), flush=True)
br["枠12ms・ずれなし"] = breakdown(F, W=12.0, a=0)
br["枠12ms・±5ms"] = breakdown(F, W=12.0, a=5.0)

# ---- 確かめ2：送るたびにずれが変わる（default_rng(2704) を続けて使う） ----
per_send = [{"skew_half_ms": 5.0, "slot_ms": 10.0, "deliv_pct": R(per_send5)}]
for W, a in [(10.0, 1.0), (12.0, 1.0), (12.0, 5.0)]:
    per_send.append({"skew_half_ms": a, "slot_ms": W, "deliv_pct": R(deliv(F, W=W, a=a, per_send_rng=rng))})

# ---- 確かめ3：場の作り直し（make_field(seed=2704×100＋k)、20時間） ----
refield = []
for k in range(1, 6):
    Fk = make_field(seed=2704 * 100 + k)
    nk = sum(len(r["t"]) for r in Fk)
    refield.append({"seed": 2704 * 100 + k, "slot_exact_pct": R(deliv(Fk, a=0)), "skew5_pct": R(deliv(Fk, a=5.0)),
                    "random_pct": R(100 - sum(collide(r["t"]).sum() for r in Fk) / nk * 100),
                    "slot12_skew5_pct": R(deliv(Fk, W=12.0, a=5.0))})
print("refield", round(time.time() - T0, 1), flush=True)

out = {"field_check": {"expected": FIELD_EXPECTED, "got": fc, "all_equal": fc == FIELD_EXPECTED},
       "setting": {"devices": N_DEV, "slot_ms": MSG_MS, "skew_half_ms": CLOCK_SLOT_MS, "hours": RUNS, "seed_scene": 2704},
       "main": main, "grid": grid, "per_send": per_send, "refield": refield}


def wcsv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


wcsv(RES / "grid.csv", grid); wcsv(RES / "per_send.csv", per_send); wcsv(RES / "refield.csv", refield)
wcsv(DATA / "breakdown.csv", [{"setting": k, **v} for k, v in br.items()])

# ---- 図 ----
# 図1：ずれの幅と届く割合（枠10ms＝余白なし、枠12ms＝余白2ms）
fig, ax = plt.subplots(figsize=(7.4, 4.4))
skews = [0.0, 1.0, 2.0, 5.0, 10.0]
for W, c, lab in [(10.0, ORANGE, "枠10ms（余白なし）"), (12.0, GREEN, "枠12ms（余白2ms）")]:
    g = [x for x in grid if x["slot_ms"] == W]
    ax.plot(skews, [x["deliv_pct"] for x in g], "o-", color=c, lw=2, label=f"{lab}：数えた値")
    ax.plot(skews, [x["formula_pct"] for x in g], ":", color=c, lw=1.2, label=f"{lab}：目安の式")
    for x in g:
        ax.annotate(f"{x['deliv_pct']:.3f}", (x["skew_half_ms"], x["deliv_pct"]), textcoords="offset points",
                    xytext=((0, -15) if (W == 10 and x["skew_half_ms"] == 1.0) else (0, 7 if W == 10 else -15)),
                    ha="center", fontsize=8, color=c)
ax.axhline(rand_ok, color=BLUE, lw=1.2, ls="--", label=f"好きな時に送る（{main['random_pct']:.3f}%）")
ax.set_xticks(skews); ax.set_xticklabels([f"±{s:g}" for s in skews])
ax.set_ylim(60, 90)
ax.set_xlabel("枠の時計のずれの幅（ms、台ごとに1時間変わらない）"); ax.set_ylabel("届く割合（%）")
ax.set_title("ずれの幅と届く割合（1,000台・20時間）")
ax.legend(fontsize=8.5, frameon=False, loc="upper right")
save(fig, "a2704_by_skew.png", SRC)

# 図2：枠の幅ごとの、ずれの幅と届く割合
fig, ax = plt.subplots(figsize=(7.4, 4.4))
cols = {10.0: ORANGE, 11.0: "#c9a227", 12.0: GREEN, 15.0: BLUE, 20.0: GRAY}
for W in [10.0, 11.0, 12.0, 15.0, 20.0]:
    g = [x for x in grid if x["slot_ms"] == W]
    ax.plot(skews, [x["deliv_pct"] for x in g], "o-", color=cols[W], lw=1.8, label=f"枠{W:g}ms（余白{W - 10:g}ms）")
ax.axhline(rand_ok, color=INK, lw=1, ls="--", label="好きな時に送る")
ax.set_xticks(skews); ax.set_xticklabels([f"±{s:g}" for s in skews]); ax.set_ylim(60, 90)
ax.set_xlabel("枠の時計のずれの幅（ms）"); ax.set_ylabel("届く割合（%）")
ax.set_title("余白を足すと、小さなずれは吸収されるが、ずれなしの値は下がる")
ax.legend(fontsize=8.5, frameon=False, loc="lower left", ncol=2)
save(fig, "a2704_margin_grid.png", SRC)

# 図3：消えた知らせの内わけ
fig, ax = plt.subplots(figsize=(7.4, 3.8))
keys = list(br.keys()); yy = np.arange(len(keys))[::-1]
a1 = np.array([br[k]["lost_same_only_pct"] for k in keys]); a2 = np.array([br[k]["lost_neighbor_only_pct"] for k in keys])
a3 = np.array([br[k]["lost_both_pct"] for k in keys])
ax.barh(yy, a1, color=BLUE, label="同じ枠の知らせとだけ重なった")
ax.barh(yy, a2, left=a1, color=ORANGE, label="となりの枠の知らせとだけ重なった")
ax.barh(yy, a3, left=a1 + a2, color=GRAY, label="両方と重なった")
for y, k in zip(yy, keys):
    ax.text(br[k]["lost_pct"] + 0.3, y, f"{br[k]['lost_pct']:.3f}%", va="center", fontsize=8.5)
ax.set_yticks(yy); ax.set_yticklabels(keys, fontsize=9); ax.set_xlim(0, 36)
ax.set_xlabel("知らせのうち消えた割合（%）"); ax.set_title("消えた知らせは、だれと重なったか")
ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2)
save(fig, "a2704_lost_breakdown.png", SRC, y=-0.2)

with open(RES / "a2704_main.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("done", round(time.time() - T0, 1))
