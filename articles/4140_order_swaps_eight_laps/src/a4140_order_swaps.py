"""4140 手のぶれが次の打に残るとき、8周のどこかで2人の打の前後が入れかわる割合と、掛け算の見込み"""
import csv, itertools, json, time
from common import *

NO = 4140
SRC = "出典：作成者が置いた架空の型（記事4140）。"
R4 = lambda x: round_half_up(x, 4)


def pct(x):
    """割合（%）"""
    return R4(float(np.mean(x)) * 100)


def pm(x, scale=1.0):
    """平均の幅（±1.96×標準誤差）"""
    return R4(half_width(x) * scale)


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def check_field():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}

RUNS = 40000
PAIRS = ((5, 7), (7, 8))


def swapped(seed, a, b, laps=8, keep=.9, shake=SHAKE, runs=RUNS):
    """2人の打の前後が、どこかで入れかわったか（回×周）。始めにそろう打どうしは、前後がないので数えない"""
    rng = np.random.default_rng(list(seed) + [a, b])
    ea, eb = (carried(rng, runs, m * laps, keep, shake) for m in (a, b))
    ta, tb = np.arange(a * laps) * LAP_SEC / a, np.arange(b * laps) * LAP_SEC / b
    out = np.zeros((runs, laps), bool)
    for i in range(a * laps):
        for j in range(b * laps):
            d = tb[j] - ta[i]
            if 1e-9 < abs(d) < 8 * shake:              # ぶれの8倍より遠い打どうしは比べない
                out[:, min(i // a, j // b)] |= (d + eb[:, j] - ea[:, i]) * np.sign(d) < 0
    return out


def end_then_start(seed, keep, runs=RUNS):
    """7対8で、周の終わりの近い打（7つめと8つめ）と、次の周の始めの近い打（2つめどうし）の入れかわり。1周おきの7か所で数える（%）"""
    a, b = 7, 8; rng = np.random.default_rng(list(seed) + [a, b]); ea, eb = (carried(rng, runs, m * 8, keep) for m in (a, b)); g = LAP_SEC / (a * b); k = np.arange(7)
    end = g + eb[:, k * b + 7] - ea[:, k * a + 6] < 0; start = g + ea[:, k * a + 8] - eb[:, k * b + 9] < 0
    return {"end": pct(end), "start": pct(start), "both": pct(end & start), "both_product": R4(end.mean() * start.mean() * 100)}


def product(q, laps):
    """1周の割合から掛け算で見込む、laps 周のどこかで起きる割合（%）"""
    return R4((1 - (1 - q.mean()) ** laps) * 100)


def formula_lap(a, b, shake=SHAKE):
    """1周の割合の式。近い打どうしの間（1周÷(a×b) の1・2倍、2か所ずつ）と、2人のぶれの差から"""
    p = [(1 + math.erf(-k * LAP_SEC / (a * b) / (shake * math.sqrt(2)) / math.sqrt(2))) / 2 for k in (1, 2)]
    return p, 1 - (1 - p[0]) ** 2 * (1 - p[1]) ** 2


def main():
    t0 = time.time()
    out = {"field_check": check_field()}
    again = [[NO * 100 + i, 1] for i in range(1, 6)]

    # ---- ぶれの残りごと ----
    rows, many = [], []
    for keep in (0., .5, .8, .9, .95, .99):
        for a, b in PAIRS:
            q = swapped([NO, 1], a, b, keep=keep); hit = q.any(1); v = [swapped(s, a, b, keep=keep) for s in again]
            re = [pct(z.any(1)) for z in v]; gap = [R4(pct(z.any(1)) - product(z, 8)) for z in v]
            rows.append({"keep": keep, "parts": f"{a}対{b}", "one_lap": pct(q), "eight_laps": pct(hit), "eight_laps_pm": pm(hit, 100), "product": product(q, 8),
                         "gap": R4(pct(hit) - product(q, 8)), "remake_min": min(re), "remake_max": max(re), "remake_product_min": min(product(z, 8) for z in v),
                         "remake_product_max": max(product(z, 8) for z in v), "remake_gap_min": min(gap), "remake_gap_max": max(gap),
                         "three_or_more_laps": pct(q.sum(1) >= 3), "laps_swapped_when_any": R4(q.sum(1)[hit].mean())})
            if keep in (0., .9):
                many += [{"keep": keep, "parts": f"{a}対{b}", "swapped_laps": k, "percent": pct(q.sum(1) == k)} for k in range(9)]
    out["by_keep"] = rows
    wcsv(RES / "by_keep.csv", rows); wcsv(DATA / "swapped_laps.csv", many)
    out["formula_one_lap"] = [{"parts": f"{a}対{b}", "near_gap_ms": R4(LAP_SEC / a / b * 1000), "second_gap_ms": R4(2 * LAP_SEC / a / b * 1000), "near": R4(p[0] * 100), "second": R4(p[1] * 100), "one_lap": R4(t * 100)}
                              for a, b in PAIRS for p, t in [formula_lap(a, b)]]

    # ---- 続ける周の数 ----
    laps = []
    for a, b in PAIRS:
        v = [swapped(s, a, b, laps=16) for s in [[NO, 2]] + again]
        for n in (1, 2, 4, 8, 12, 16):
            g = [R4(pct(z[:, :n].any(1)) - product(z, n)) for z in v]
            laps.append({"parts": f"{a}対{b}", "laps": n, "swapped": pct(v[0][:, :n].any(1)), "swapped_pm": pm(v[0][:, :n].any(1), 100), "product": product(v[0], n), "gap": g[0],
                         "remake_gap_min": min(g[1:]), "remake_gap_max": max(g[1:])})
    out["by_laps"] = laps
    wcsv(RES / "by_laps.csv", laps)

    # ---- ぶれの大きさと、ほかの分け方 ----
    shake = []
    for sh in (.01, .02, .03, .04):
        for a, b in PAIRS:
            q = swapped([NO, 1], a, b, shake=sh); shake.append({"shake_ms": int(round(sh * 1000)), "parts": f"{a}対{b}", "one_lap": pct(q), "eight_laps": pct(q.any(1)), "product": product(q, 8)})
    out["by_shake"] = shake
    wcsv(RES / "by_shake.csv", shake)
    q = swapped([NO, 1], 3, 4); out["three_four"] = {"runs": RUNS, "laps": 8, "swapped_runs": int(q.any(1).sum()), "near_gap_ms": R4(2000 / 12)}

    # ---- 7対8：周の終わりの入れかわりと、次の周の始めの入れかわりが続けて起きるか ----
    out["end_then_start_7_8"] = []
    for keep in (0., .5, .8, .9):
        r = end_then_start([NO, 1], keep); v = [end_then_start(s, keep)["both"] for s in again]
        out["end_then_start_7_8"].append({"keep": keep, **r, "remake_both_min": min(v), "remake_both_max": max(v)})

    # ---- 別の作り：1回ずつ、全部の組でもとの順と比べる ----
    rng = np.random.default_rng([NO, 9]); alone = []
    for a, b in PAIRS:
        c = 0
        for _ in range(4000):
            g = []
            for m in (a, b):
                e, w = rng.normal(0, .02), []
                for i in range(m * 8):
                    if i: e = .9 * e + math.sqrt(.19) * rng.normal(0, .02)
                    w.append((i * 2 / m, i * 2 / m + e))
                g.append(np.array(w))
            before = g[0][:, None, 0] - g[1][None, :, 0]; after = g[0][:, None, 1] - g[1][None, :, 1]
            c += bool(((before * after < 0) & (np.abs(before) > 1e-9)).any())
        alone.append({"parts": f"{a}対{b}", "runs": 4000, "eight_laps": R4(c / 40)})
    out["one_run_at_a_time"] = alone

    # ---- 図1：入れかわりが集まった1回 ----
    a, b = 5, 7; q = swapped([NO, 1], a, b); e = int(np.flatnonzero(q.sum(1) >= 3)[0]); rng = np.random.default_rng([NO, 1, a, b])
    ea, eb = (carried(rng, RUNS, m * 8, .9)[e] for m in (a, b)); out["example"] = {"run": e + 1, "swapped_laps": [int(k) + 1 for k in np.flatnonzero(q[e])]}
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for k in range(8):
        for m, er, col, dy in ((a, ea, BLUE, .13), (b, eb, ORANGE, -.13)):
            ax.plot(np.arange(m) * LAP_SEC / m + er[k * m:(k + 1) * m], [8 - k + dy] * m, "o", ms=6.5, color=col, label=None if k else f"{m}つに分ける人")
        for i in range(a):
            for j in range(b):
                d = LAP_SEC * (j / b - i / a); ti, tj = LAP_SEC * i / a + ea[k * a + i], LAP_SEC * j / b + eb[k * b + j]
                if abs(d) > 1e-9 and d * (tj - ti) < 0:
                    ax.add_patch(plt.matplotlib.patches.Ellipse(((ti + tj) / 2, 8 - k), .13, .78, fill=False, ec=INK, lw=1.3))
    ax.set_yticks(range(1, 9)); ax.set_yticklabels([f"{9 - k}周目" for k in range(1, 9)]); ax.set_ylim(.4, 8.6); ax.set_xlim(-.1, 2.0); ax.set_xlabel("1周の中の時刻（秒）")
    ax.tick_params(axis="y", length=0); ax.legend(frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(.5, -.27), ncol=2)
    ax.set_title(f"入れかわりが何周も集まった回の例（8周のうち{int(q[e].sum())}周、輪で囲んだ所）")
    save(fig, f"a{NO}_one_run.png", SRC + "5対7・残り9割で、3周以上が入れかわった回（100回に1〜2回）のうち、いちばん早く出たもの", y=-.12)

    # ---- 図2：ぶれの残りと、8周の割合 ----
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.4), sharex=True); ks = [0, .5, .8, .9, .95, .99]
    for ax, (a, b), top in zip(axes, PAIRS, (40, 105)):
        r = [z for z in rows if z["parts"] == f"{a}対{b}"]
        ax.plot(range(6), [z["product"] for z in r], ":", color=INK, lw=1.8, label="1周の割合からの掛け算")
        ax.plot(range(6), [z["eight_laps"] for z in r], "o-", color=BLUE, label="8周のどこかで入れかわる")
        for i, z in enumerate(r):
            ax.text(i, z["eight_laps"] - top * .055, f"{round_half_up(z['eight_laps'], 1):.1f}", ha="center", va="top", fontsize=9)
        ax.set_ylim(0, top); ax.set_ylabel("回の割合（%）"); ax.set_title(f"{a}対{b}", fontsize=11, loc="left")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left"); axes[1].set_xticks(range(6)); axes[1].set_xticklabels(["残らない", "5割", "8割", "9割", "9割5分", "9割9分"])
    axes[1].set_xlabel("前の打のぶれが、次の打に残る割合"); fig.suptitle("残りが9割のあたりから、掛け算との差が開く", fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_by_keep.png", SRC + "40,000回ずつ。ぶれの標準偏差はどれも20ミリ秒")

    # ---- 図3：続ける周の数 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.1))
    for ax, (a, b), top in zip(axes, PAIRS, (60, 105)):
        r = [z for z in laps if z["parts"] == f"{a}対{b}"]; x = [z["laps"] for z in r]
        ax.plot(x, [z["product"] for z in r], ":", color=INK, lw=1.8, label="1周の割合からの掛け算"); ax.plot(x, [z["swapped"] for z in r], "o-", color=BLUE, label="どこかで入れかわる")
        for z in r:
            if z["laps"] in (4, 8, 16): ax.text(z["laps"], z["swapped"] - top * .05, f"{round_half_up(z['swapped'], 1):.1f}", ha="center", va="top", fontsize=9)
        ax.set_ylim(0, top); ax.set_xticks(x); ax.set_xlabel("続ける周の数"); ax.set_title(f"{a}対{b}", fontsize=11, loc="left")
    axes[0].set_ylabel("回の割合（%）"); axes[0].legend(frameon=False, fontsize=9, loc="upper left"); fig.suptitle("続ける周と、掛け算との差（ぶれの残り9割）", fontsize=13); fig.tight_layout()
    save(fig, f"a{NO}_by_laps.png", SRC + "40,000回ずつ、16周続けた打を始めから区切って数えた")
    dump(out); print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
