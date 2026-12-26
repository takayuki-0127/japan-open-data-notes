"""3805 つなぎ目が1か所につき4度・8度まで曲がるゆるい線路だと、でたらめな順で輪にできる割合は、ゆるみのないときの何倍ずつになるのか？（模型の線路）

基本の箱（左へ曲げた曲線8本＋直線4本）の並べる順495通りの全部で、端をぴったり戻すのに要る曲げを出す。
要る曲げ＝12か所のつなぎ目をうまく選んで曲げたとき、いちばん大きく曲げる所の角度を、できるだけ小さくした値。乱数は、別の解き方の始めの値にだけ使う。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import (orders, is_loop, shape_keys, bend_need, walk, ends, q_inv, round_half_up, field_check, rounded,
                    FIELD_EXPECTED, BASIC, L, R, S, H, RES, DATA, save, BLUE, PURPLE, ORANGE, GREEN, GRAY, INK, LIGHT)
from other_way import left_gap, CLOSED

SRC = "出典：作成者が置いた架空のデータ（記事3805）。曲線8本（全部左へ）と直線4本の並べる順495通りの全部"
ANGLES = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10)
TINY = 1e-9


def pct(a, b):
    return 100 * float(a) / float(b)


def text(one):
    return "".join("LRSH"[k] for k in one)


def show(v, nd=4):
    """表と図に書く値：小数4桁に四捨五入し、余分な0を取る"""
    if isinstance(v, (float, np.floating)):
        s = f"{round_half_up(v, nd):.{nd}f}".rstrip("0").rstrip(".")
        return "0" if s == "-0" else s
    return str(v)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); keys = list(rows[0])
        w.writerow(keys)
        for r in rows:
            w.writerow([show(r[k]) for k in keys])


def draw_track(ax, one, points, ticks, lw=4.0, cut=16):
    """線路の絵：部品ごとに色を変え、つなぎ目に短い線を入れる。points は部品ごとに cut 点＋最後の端"""
    tone = {L: BLUE, R: PURPLE, S: ORANGE, H: GREEN}
    for i, k in enumerate(one):
        q = points[i * cut:(i + 1) * cut + 1]
        ax.plot(q[:, 0], q[:, 1], color=tone[int(k)], lw=lw, solid_capstyle="butt", zorder=2)
    for i in ticks:
        a, b = points[max(i * cut - 1, 0)], points[min(i * cut + 1, len(points) - 1)]
        d = (b - a) / np.hypot(*(b - a)); n = np.array([-d[1], d[0]]) * 0.14
        p = points[i * cut]
        ax.plot([p[0] - n[0], p[0] + n[0]], [p[1] - n[1], p[1] + n[1]], color=INK, lw=1.0, zorder=3)
    ax.set_aspect("equal"); ax.axis("off")

def by_kind(counts, **k):
    """回す・裏返す・逆にたどると重なる並べ方をまとめ、1種類ずつ要る曲げを出す。返り値：代表、要る曲げ、残ったずれ、順の数"""
    o = orders(counts)
    _, i, n = np.unique(shape_keys(o), return_index=True, return_counts=True)
    a, e = bend_need(o[i], **k)
    return o[i], a, e, n


def share(a, n, x):
    c = int(n[a <= x + TINY].sum())
    return c, pct(c, n.sum())


def bent(one, turns=12):
    """絵と交わりの確かめに使う、つなぎ目ごとの曲げ（ラジアン）。bend_need と同じ解き方を1つの並べ方で行う"""
    p, h = walk(one); step = np.diff(p[0], axis=0); m = len(one)
    off = np.radians(45) * h[0, -1] - 2 * np.pi * round(h[0, -1] / 8)
    phi = np.zeros(m); I, J = np.triu_indices(m, 1)
    for _ in range(turns):
        c = np.cumsum(phi)
        g = np.c_[np.cos(c) * step[:, 0] - np.sin(c) * step[:, 1], np.sin(c) * step[:, 0] + np.cos(c) * step[:, 1]]
        q = np.r_[[[0.0, 0.0]], np.cumsum(g, axis=0)]
        A = np.stack([-(q[-1, 1] - q[:-1, 1]), q[-1, 0] - q[:-1, 0], np.ones(m)])
        want = A @ phi - np.array([q[-1, 0], q[-1, 1], phi.sum() + off])
        y = np.cross(A.T[I], A.T[J]); pr = y @ A; den = np.abs(pr).sum(axis=1); num = y @ want
        val = np.where(den > 1e-12, np.abs(num) / np.where(den > 1e-12, den, 1), -1); k = val.argmax()
        z = pr[k] * np.sign(num[k]); free = np.abs(z) < 1e-9
        phi = np.where(free, 0.0, val[k] * np.sign(z))
        phi[free] = np.linalg.lstsq(A[:, free], want - A @ phi, rcond=None)[0]
    return phi


def line_of(one, phi, cut=16):
    """曲げを入れてつないだ線の点（曲線は cut 等分）"""
    pts, p, a = [], np.zeros(2), 0.0
    b = np.radians(45); t = np.arange(cut + 1) / cut
    for k, f in zip(one, phi):
        a += f
        x, y = (np.sin(b * t), 1 - np.cos(b * t)) if k == L else (t, np.zeros(cut + 1))
        q = p + np.c_[x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)]
        pts.append(q[:-1]); p = q[-1]; a += b if k == L else 0.0
    return np.r_[np.concatenate(pts), [p]]


def touches(points, m, cut=16):
    """2つ以上離れた部品どうしが交わるかと、いちばん近い所の長さ"""
    a, d = points[:-1], np.diff(points, axis=0); who = np.repeat(np.arange(m), cut)
    cr = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    r = a[None] - a[:, None]; den = cr(d[:, None], d[None])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cr(r, d[None]) / den; u = cr(r, d[:, None]) / den
    gap = np.abs(who[:, None] - who[None]); gap = np.minimum(gap, m - gap)
    hit = (np.abs(den) > 1e-12) & (t > -TINY) & (t < 1 + TINY) & (u > -TINY) & (u < 1 + TINY) & (gap >= 2)
    return bool(hit.any()), float(np.hypot(r[..., 0], r[..., 1])[gap >= 2].min())


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    rep, a, e, n = by_kind(BASIC)
    base = int(is_loop(orders(BASIC)).sum()); total = int(n.sum())
    o = orders(BASIC); _, back = np.unique(shape_keys(o), return_inverse=True)
    each = a[back]                                          # 495通りの1つずつに、その種類の要る曲げを当てる
    alone, _ = bend_need(o); longer, _ = bend_need(o, turns=60)

    # ---- 主な値と、曲がる角度ごとの表 ----
    table = []
    for x in ANGLES:
        c, p = share(a, n, x)
        table.append({"angle_deg": x, "orders": c, "pct": p, "times": c / base})
    out["main"] = {"total_orders": total, "loops_without_play": base, "by_angle": table,
                   "kinds": len(a), "kinds_not_settled": int(np.isinf(a).sum()), "largest_left_gap": float(e.max()),
                   "solved_one_by_one": {"not_settled_after_12_turns": int(np.isinf(alone).sum()),
                                         "smallest_need_of_those": float(each[np.isinf(alone)].min()) if np.isinf(alone).any() else None,
                                         "orders_by_angle_one_by_one": {str(x): int((alone <= x + TINY).sum()) for x in (3, 4, 5, 5.05, 6, 7, 8, 10)},
                                         "orders_by_angle_by_kind": {str(x): int((each <= x + TINY).sum()) for x in (3, 4, 5, 5.05, 6, 7, 8, 10)},
                                         "largest_difference_of_settled_after_12_turns": float(np.abs(alone - each)[np.isfinite(alone)].max()),
                                         "not_settled_after_60_turns": int(np.isinf(longer).sum()),
                                         "largest_difference_after_60_turns": float(np.abs(longer - each).max())},
                   "need_median_not_loop": q_inv(each[each > TINY], .5)}
    # 別の解き方（other_way.py）：要る曲げより0.001度広い上限で閉じ、0.001度狭い上限では閉じないか
    rng = np.random.default_rng([3805, 0]); j = a > TINY
    wide, narrow = (left_gap(rep[j], a[j] + w, 20, rng) for w in (0.001, -0.001))
    out["main"]["other_way"] = {"kinds": int(j.sum()), "starts": 20, "closed_0.001deg_wider": int((wide < CLOSED).sum()),
                                "closed_0.001deg_narrower": int((narrow < CLOSED).sum()), "smallest_left_gap_narrower": round(float(narrow.min()), 6)}
    order = np.argsort(a, kind="stable"); steps, seen = [], 0
    gap0, _ = ends(rep)
    for j in order:
        if a[j] > 11:
            continue
        seen += int(n[j])
        steps.append({"parts": text(rep[j]), "need_deg": max(float(a[j]), 0.0) if a[j] > TINY else 0.0, "orders_of_kind": int(n[j]),
                      "orders_up_to_here": seen, "pct_up_to_here": pct(seen, total), "end_gap_without_bend": float(gap0[j]) if a[j] > TINY else 0.0})
    out["steps_up_to_11deg"] = steps
    write_csv(RES / "steps.csv", steps)

    # ---- 直し方の回数 ----
    out["turns"] = [{"turns": t, "largest_change_deg": float(np.abs(by_kind(BASIC, turns=t)[1] - a)[a < 11].max())} for t in (6, 24)]

    # ---- 決まりを変える ----
    var = [{"rule": "主な場", "total": total, "a": a, "n": n, "way": (rep, 45, 1.0)}]
    for st in (0.7, 1.2):
        x, b, _, k = by_kind(BASIC, straight=st)
        var.append({"rule": f"直線の長さ{st}", "total": total, "a": b, "n": k, "way": (x, 45, st)})
    for tol in (0.02, 0.03, 0.05):
        m = a.copy()                                        # ぴったり戻る分も入れる
        for th in np.arange(24) * np.pi / 12:
            b, _ = bend_need(rep, aim=(tol * np.cos(th), tol * np.sin(th)))
            m = np.minimum(m, b)
        var.append({"rule": f"端のずれを半径の{round(tol * 100)}%まで許す", "total": total, "a": m, "n": n})
    for name, c, d in (("直線2本", (8, 0, 2, 0), 45), ("直線6本", (8, 0, 6, 0), 45), ("直線8本", (8, 0, 8, 0), 45),
                       ("30度の曲線12本＋直線4本", (12, 0, 4, 0), 30), ("左10本・右2本＋直線2本", (10, 2, 2, 0), 45)):
        x, b, _, k = by_kind(c, deg=d); bad = np.isinf(b)
        again = bend_need(x[bad], deg=d, turns=300)[0] if bad.any() else np.zeros(0)
        var.append({"rule": name, "total": int(k.sum()), "a": b, "n": k, "again": again, "way": (x, d, 1.0)})
    rows = []
    for v in var:
        r = {"rule": v["rule"], "total_orders": v["total"], "kinds_not_settled": int(np.isinf(v["a"]).sum())}
        g = v.get("again", np.zeros(0)); done = g[np.isfinite(g)]
        r["still_not_settled_after_300_turns"] = int(len(g) - len(done))
        r["smallest_need_of_those_settled_late"] = float(done.min()) if len(done) else "なし"
        c0 = share(v["a"], v["n"], 0)[0]
        for x in (0, 3, 4, 5, 6, 7, 8):
            c, p = share(v["a"], v["n"], x); r[f"orders_{x}deg"] = c; r[f"pct_{x}deg"] = p
        for x in (4, 8):                                    # その角度のすぐ下とすぐ上にある、要る曲げ
            r[f"last_need_up_to_{x}deg"] = float(max(v["a"][v["a"] <= x + TINY].max(), 0)); r[f"next_need_above_{x}deg"] = float(v["a"][v["a"] > x + TINY].min())
        r["times_4deg"] = r["orders_4deg"] / c0; r["times_8deg"] = r["orders_8deg"] / c0
        rows.append(r)
    out["variants"] = rows
    write_csv(RES / "variants.csv", rows)
    out["variants_other_way"] = []                          # 4度・8度で輪にできる順を、別の解き方で数え直す
    for v in var:
        if "way" in v:
            x, d, st = v["way"]; q = {"rule": v["rule"], "kinds": len(x), "starts": 5}
            for t in (4, 8):
                ok = left_gap(x, float(t), 5, rng, turns=100, deg=d, straight=st) < CLOSED
                q[f"orders_{t}deg"] = int(v["n"][ok].sum()); q[f"kinds_different_{t}deg"] = int((ok != (v["a"] <= t + TINY)).sum())
            out["variants_other_way"].append(q)
    write_csv(DATA / "all_orders.csv", [{"order_no": i + 1, "parts": text(o), "need_deg": float(x) if x > TINY else 0.0}
                                        for i, (o, x) in enumerate(zip(o, each))])

    # ---- 曲げて閉じた線が自分と交わるか（8度まで） ----
    look = []
    for j in order:
        if TINY < a[j] <= 8:
            phi = bent(rep[j]); q = line_of(rep[j], phi); hit, near = touches(q, len(phi))
            look.append({"parts": text(rep[j]), "need_deg": float(a[j]), "difference_deg": float(abs(np.degrees(np.abs(phi).max()) - a[j])),
                         "left_gap": float(np.hypot(*q[-1])), "crosses": hit, "nearest": near, "orders": int(n[j])})
    out["bent_lines"] = look

    # ---- 図1：曲がる角度と、輪にできる割合 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    xs = np.arange(0, 1001) / 100
    for v, c, ls, name in ((var[1], GRAY, "--", "直線の長さを0.7に"), (var[2], GRAY, ":", "直線の長さを1.2に"), (var[0], BLUE, "-", "主な場（直線の長さ1）")):
        ax.step(xs, [share(v["a"], v["n"], x)[1] for x in xs], where="post", color=c, ls=ls, lw=2.4 if c == BLUE else 1.6, label=name)
    for x, dx, dy in ((4, 0.12, -3.6), (8, 0.12, -3.6)):
        c, p = share(a, n, x)
        ax.plot([x], [p], "o", color=INK, ms=6, zorder=4)
        ax.text(x + dx, p + dy, f"{x}度：{show(p)}%（{show(c / base)}倍）", fontsize=9.5)
    ax.text(0.1, 7.4, f"3度までは{show(pct(base, total))}%のまま", fontsize=9.5)
    ax.set_xlim(0, 10); ax.set_ylim(0, 70); ax.set_xticks(range(11))
    ax.set_xlabel("つなぎ目1か所が曲がる角度の上限（度）"); ax.set_ylabel("輪にできる並べ方の割合（%）")
    ax.set_title("曲がる角度を増やすと、割合は段になって上がる"); ax.legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, "a3805_steps.png", SRC)

    # ---- 図2：4度までで閉じる3種類（曲げる前と曲げたあと） ----
    pick = [j for j in order if TINY < a[j] <= 4]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.2))
    for col, j in enumerate(pick):
        phi = bent(rep[j])
        for row, f in enumerate((np.zeros(12), phi)):
            ax = axes[row, col]; q = line_of(rep[j], f)
            draw_track(ax, rep[j], q, range(13))
            ax.plot(*q[-1], "o", color=INK, ms=6, zorder=5); ax.plot(*q[0], "o", mfc="white", mec=INK, ms=9 if row == 0 else 11, zorder=4)
            ax.set_title(f"曲げない：端が{show(float(gap0[j]))}離れる" if row == 0 else f"{show(float(a[j]))}度まで曲げると閉じる", fontsize=11)
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=4, label="曲線"), Line2D([], [], color=ORANGE, lw=4, label="直線"),
                        Line2D([], [], marker="o", mfc="white", mec=INK, lw=0, ms=8, label="始めの端"),
                        Line2D([], [], marker="o", color=INK, lw=0, label="最後の端")], loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle("4度まで曲がれば輪にできる3種類の並べ方（離れは曲線の半径を1とした長さ）", y=0.98)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.12, hspace=0.18)
    save(fig, "a3805_bent.png", SRC, y=0.0)

    # ---- 図3：要る曲げの分布 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    cnt, _ = np.histogram(np.where(each > TINY, each, -0.5), bins=np.arange(-1, 26))
    ax.bar(np.arange(-1, 25) + 0.5, cnt, width=0.9, color=LIGHT)
    for x, v in zip(np.arange(-1, 25) + 0.5, cnt):
        if v:
            ax.text(x, v + 1.2, str(v), ha="center", fontsize=8.5)
    for x in (4, 8):
        ax.axvline(x, color=INK, ls=":", lw=1.2); ax.text(x + 0.15, 86, f"{x}度", fontsize=9.5)
    ax.set_xticks([-0.5] + list(range(1, 26, 2))); ax.set_xticklabels(["曲げ\nなし"] + [str(x) for x in range(1, 26, 2)])
    ax.set_ylim(0, 92); ax.set_xlabel("端をぴったり戻すのに要る曲げ（度。1度ごとにまとめた）"); ax.set_ylabel("並べ方の数（通り）")
    ax.set_title("495通りの、輪にするのに要る曲げ")
    save(fig, "a3805_need.png", SRC, y=-0.07)
    out["histogram_1deg"] = {"no_bend": int(cnt[0]), "from_0_1_2_deg": cnt[1:].tolist()}
    with open(RES / "a3805_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
