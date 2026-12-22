"""3088 1人で始まって10代続いた名が次の10代で途絶える割合は、始まったばかりの名より何ポイント低いか（名の残り方）

答えは式で決まる。1人ずつで始まる500種の場を2,000回数えて照らし、10代目の人数ごとの割合と、始めの人数を増やしたときの向きも出す。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, gone_by, mean_band, boot_band, q_inv, round_half_up, field_check, rounded,
                    save, FIELD_EXPECTED, RUNS, NAMES, DATA, RES, BLUE, GRAY, INK)

NO = 3088
SRC = "出典：作成者が置いた架空のデータ（記事3088）。"
REMAKE = tuple(NO * 100 + k for k in range(1, 6))       # 場を作り直すときの種


def pct(x):
    """0か1かの値を、回ごとの割合（%）にする"""
    return 100.0 * np.asarray(x).mean(-1)


def num(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):,.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3081）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def spread(v, now):
    """作り直した場の、いちばん小さい値と大きい値。主の値がその中にあるか"""
    return {"low": min(v), "high": max(v), "main": now, "main_inside": bool(min(v) <= now <= max(v))}


def bands(ax, xs, bs):
    """95%の幅の細い縦線"""
    for x, b in zip(xs, bs):
        ax.plot([x, x], b[1:], color=INK, lw=1.2, zorder=6)


def next_gone(a, t, more=10, **kw):
    """式：a 人で始まり t 代続いた名が、次の more 代で途絶える割合（%）"""
    q = gone_by(t + more, **kw); return float(100 * (q[t + more] ** a - q[t] ** a) / (1 - q[t] ** a))


def pair(a, **kw):
    """式：（始めの10代で途絶える割合, 10代続いた名が次の10代で途絶える割合, 低い分）"""
    x, y = float(100 * gone_by(10, **kw)[-1] ** a), next_gone(a, 10, **kw); return {"new": x, "lasted": y, "lower": x - y}


def turn(**kw):
    """式：続いた名のほうが途絶えやすくなる、いちばん少ない始めの人数"""
    return next((a for a in range(1, 400) if pair(a, **kw)["lower"] < 0), None)


def counted(H):
    """数えた値：始めの10代で途絶えた割合、10代続いた名が次の10代で途絶えた割合、その差"""
    a = H[10] > 0; x, y, A = (a & (H[20] == 0)).sum(1), a.sum(1), 100 * (~a).mean(1)
    return {"new": mean_band(A), "lasted": boot_band(lambda u, v: 100 * u / v, x, y), "lower": boot_band(lambda p, u, v: p - 100 * u / v, A, x, y), "lasted_names": mean_band(y)}, A, x, y


def one_by_one(names, k):
    """別の作り：1人ずつ伝える数を引き、名の番号ごとに足す"""
    g = np.random.default_rng([NO, k]); n = np.ones(names, np.int64)
    for t in range(1, 21):
        who = np.repeat(np.arange(names), n); n = np.bincount(who, weights=g.poisson(1, len(who)), minlength=names).astype(np.int64)
        if t == 10: a = n > 0
    p, z = (~a).mean(), (n[a] == 0).mean(); h = lambda v, m: float(196 * np.sqrt(v * (1 - v) / m))
    return {"names": names, "new": float(100 * p), "new_half_width": h(p, names), "lasted": float(100 * z), "lasted_half_width": h(z, a.sum())}


def main():
    out = {"field_check": check_field()}; q = gone_by(60); H = make_field(NO, 0, start=1); C, A, x, y = counted(H); f = pair(1)
    out["main"] = {"formula": f, "counted": C}; n10, n20 = H[10][H[10] > 0], H[20][H[10] > 0]
    out["one_run"] = {k: [float(q_inv(v, p)) for p in (.1, .9)] for k, v in (("new", A), ("lasted", 100 * x / y), ("lower", A - 100 * x / y))}
    out["people_at_10"] = {"mean": float(n10.mean()), "mean_formula": float(1 / (1 - q[10])), "median": float(np.median(n10)), "one_pct": float(100 * (n10 == 1).mean()), "names": int(len(n10))}
    rows = []
    for a, b in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 10), (11, 20), (21, 999)):
        def cut(h): w = (h[10] >= a) & (h[10] <= b); return w.sum(1), (w & (h[20] == 0)).sum(1)
        u, v = cut(H); w = (n10 >= a) & (n10 <= b)
        rows.append({"people": str(a) if a == b else (f"{a}〜{b}" if b < 999 else "21人以上"), "names": int(w.sum()), "share_pct": float(100 * w.mean()), **flat("gone", boot_band(lambda s, t: 100 * s / t, v, u)), "formula": float(100 * q[10] ** a) if a == b else -1.0})
    out["by_people"] = rows; del H
    out["by_lasted"] = [{"lasted": t, "next10": next_gone(1, t) if t else float(100 * q[10])} for t in (0, 1, 2, 5, 10, 20, 30, 50)]
    out["by_start"] = [{"start": a, **pair(a)} for a in (1, 2, 3, 4, 5, 6, 7, 8, 10, 20)]
    out["by_start_counted"] = []
    for a, G in ((5, lambda: make_field()), (7, lambda: make_field(NO, 1, start=7)), (20, lambda: make_field(NO, 2, start=20))):
        G = G(); c = counted(G)[0]; w = G[10][G[10] > 0]; del G
        out["by_start_counted"].append({"start": a, **flat("new", c["new"]), **flat("lasted", c["lasted"]), **flat("lower", c["lower"]), "fewer_than_start_pct": float(100 * (w < a).mean())})
    out["other_rules"] = [{"rule": nm, **pair(1, **kw), "turn_start": turn(**kw), "stays_reversed_to_100": all(pair(a, **kw)["lower"] < 0 for a in range(turn(**kw), 101))} for nm, kw in (("平均1人・分散1（主な場）", {}), ("分散4", dict(var=4)), ("平均1.05人", dict(mean=1.05)), ("平均0.95人", dict(mean=.95)))]
    out["remake"] = []
    for sd in REMAKE:
        c = counted(make_field(sd, 0, start=1))[0]; out["remake"].append({"seed": sd, **flat("new", c["new"]), **flat("lasted", c["lasted"]), **flat("lower", c["lower"])})
    out["remake_range"] = {k: spread([r[k] for r in out["remake"]], C[k][0]) for k in ("new", "lasted", "lower")}
    out["other_way"] = one_by_one(200000, 90)
    (RES / "a3088_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_people.csv", rows); write_csv(RES / "by_start.csv", out["by_start"]); write_csv(RES / "by_start_counted.csv", out["by_start_counted"]); write_csv(RES / "by_lasted.csv", out["by_lasted"]); write_csv(RES / "remake.csv", out["remake"])
    write_csv(DATA / "by_run.csv", [{"run": i + 1, "gone_by_10_pct": float(A[i]), "lasted_10": int(y[i]), "gone_in_next_10": int(x[i])} for i in range(RUNS)])

    # ---- 図1：答え ----
    fig, ax = plt.subplots(figsize=(7.6, 4.6)); v = [C["new"], C["lasted"]]
    ax.bar(0, v[0][0], width=.5, fc="white", ec=BLUE, lw=2, label="途絶えた割合（数えた値）"); ax.bar(1, v[1][0], width=.5, fc="white", ec=BLUE, lw=2); bands(ax, (0, 1), v)
    ax.plot([.34, 1.34], [f["new"], f["lasted"]], "D", color=GRAY, ms=7, label="式の値")
    for i in (0, 1): ax.text(i, v[i][0] + 2, num(v[i][0], 1) + "%", ha="center", fontsize=11)
    ax.set_xticks((0, 1)); ax.set_xticklabels(["始まったばかりの名\n（1人）が始めの10代で", "1人で始まって10代続いた名が\n次の10代で"]); ax.set_xlim(-.5, 1.7); ax.set_ylim(0, 108); ax.set_ylabel("10代のあいだに途絶える割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("1人で始まる名では、10代続いた名のほうが途絶えにくい")
    save(fig, "a3088_new_vs_lasted.png", SRC + "500種を2,000回。細い縦線は95%の幅", y=-.04)

    # ---- 図2：10代目の人数 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); x = range(len(rows)); ax.bar(x, [r["gone"] for r in rows], width=.6, fc="white", ec=BLUE, lw=1.8, label="次の10代で途絶えた割合（10代続いた名）"); bands(ax, x, [[r["gone"], r["gone_lo"], r["gone_hi"]] for r in rows])
    ax.axhline(f["new"], color=GRAY, lw=1.8, label="始まったばかりの名（1人）が10代で途絶える割合（式）", zorder=0)
    for i, r in enumerate(rows): ax.text(i, r["gone"] + 1.8, num(r["gone"]) + "%", ha="center", fontsize=9.5, bbox=dict(fc="white", ec="none", pad=.8))
    ax.set_xticks(x); ax.set_xticklabels([r["people"] + ("" if "以上" in r["people"] else "人") + f"\n（{num(r['share_pct'])}%）" for r in rows], fontsize=9.5); ax.set_xlabel("10代目の人数（かっこは、10代続いた名に占める割合）"); ax.set_ylim(0, 112); ax.set_ylabel("途絶える割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("10代続いていても、1人だけの名は始まったばかりの名と同じ")
    save(fig, "a3088_by_people.png", SRC + "1人で始まる500種を2,000回。細い縦線は95%の幅", y=-.04)

    # ---- 図3：始めの人数 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); R = [r for r in out["by_start"] if r["start"] not in (4, 8)]; x = np.arange(len(R))
    ax.bar(x - .2, [r["new"] for r in R], width=.38, fc="white", ec=BLUE, lw=1.6, label="始まったばかりの名が始めの10代で"); ax.bar(x + .2, [r["lasted"] for r in R], width=.38, fc="white", ec=BLUE, lw=1.6, hatch="////", label="10代続いた名が次の10代で")
    for i, r in enumerate(R): ax.text(i - .2, r["new"] + 1.2, num(r["new"]), ha="center", fontsize=8.5); ax.text(i + .2, r["lasted"] + 1.2, num(r["lasted"]), ha="center", fontsize=8.5)
    ax.plot([4.5, 4.5], [0, 76], color=INK, ls=":", lw=1.2); ax.text(4.6, 66, "ここから右は、続いた名のほうが\n途絶えやすい", fontsize=9.5, va="center"); ax.set_xticks(x); ax.set_xticklabels([f"{r['start']}人" for r in R]); ax.set_xlabel("始めの人数"); ax.set_ylim(0, 100); ax.set_ylabel("10代のあいだに途絶える割合（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("始めの人数が7人以上だと、向きが逆になる（式の値）")
    save(fig, "a3088_by_start.png", SRC + "平均1人・分散1で伝える場。棒はすべて式の値")
    print(out["field_check"]["all_equal"], out["other_way"])


if __name__ == "__main__":
    main()
