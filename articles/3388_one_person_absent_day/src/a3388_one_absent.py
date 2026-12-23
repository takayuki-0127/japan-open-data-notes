"""3388 1人だけ来られない日が1日あるとき、動かす場面をなるべく少なくして直すのと、全部を組み直すのとで、待つ回の増え方は何回違うのか？（撮影の順番）

共通の場（場の種3381）の「入れかえで決めた順」を5場面ずつ4日に分け、1人が1日だけ来られなくなったときの2つの直し方を比べる。
少なく動かす＝その日のその人の出る場面だけを、ほかの日の場面と1対1で入れかえる。組み直す＝その日にその人の場面を置かない決まりを足して、入れかえで決め直す。
"""
import json
from itertools import permutations
import numpy as np
from common import *

NO = 3388
SRC = "出典：作成者が置いた架空のデータ（記事3388。場の乱数の種 3381）"
DAY = np.arange(SCENES)[:, None] // 5    # 撮る順の何番目が何日目か（0〜3）
NAMES = "ABCDEFGH"
REMAKE = range(338101, 338106)           # 出番の表を作り直す種（5通り）


def rng(*s):
    return np.random.default_rng([NO, *s])


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入で小数 nd 桁"""
    return f"{round_half_up(v, nd):.{nd}f}"


def span(rows, key):
    v = [r[key][0] if isinstance(r[key], (list, tuple)) else r[key] for r in rows]; return [min(v), max(v)]


def table_panel(ax, m, order, title, width=None, block=0):
    """1つの出番の表を、撮る順に並べて描く。黒＝出番、水色＝待つ回、白＝最初の出番より前と最後の出番より後。
    block を渡すと、その場面数ごとにすき間を空ける"""
    x = m[order]; w = waiting(x[:, None])[:, 0]; wd = np.ones(len(x)) if width is None else width[order]; left = np.r_[0, np.cumsum(wd)[:-1]]
    if block:
        left = left + .4 * (np.arange(len(x)) // block)
    for i in range(len(x)):
        for p in range(PEOPLE):
            c = INK if x[i] >> p & 1 else LIGHT if w[i] >> p & 1 else "white"
            ax.add_patch(plt.Rectangle((left[i], p), wd[i], 1, fc=c, ec=GRAY, lw=.6))
    ax.set_xlim(-.03, left[-1] + wd[-1] + .03); ax.set_ylim(PEOPLE + .03, -.03); ax.set_yticks(np.arange(PEOPLE) + .5); ax.set_yticklabels(list(NAMES))
    ax.set_xticks(left + wd / 2); ax.set_xticklabels([int(s) + 1 for s in order], fontsize=8.5); ax.tick_params(length=0); ax.set_title(title, fontsize=11.5, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    return left, wd


def table_key(fig, y=.0):
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=INK, label="出番"), plt.Rectangle((0, 0), 1, 1, fc=LIGHT, ec=GRAY, label="待つ回"), plt.Rectangle((0, 0), 1, 1, fc="white", ec=GRAY, label="最初の出番より前・最後の出番より後")],
               loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(.5, y))


def start():
    got = rounded(field_check()); ok = got == FIELD_EXPECTED; print("共通の場の確かめ", ok, flush=True)
    M = make_field(); P, w = base_orders(M)
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": ok}}, M, P, w


def write(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def absent_pairs(M, P, g, need=True):
    """来られない人と日を、1つの表で1組ずつでたらめに選ぶ。need＝その日に出番のある組だけから（出番16回以上の人は除く）"""
    X = take(M, P); T = M.shape[1]; k = counts(M); H = np.stack([((X >> p) & 1).reshape(4, 5, T).sum(1) for p in range(PEOPLE)])
    ok = (k <= 15)[:, None] & ((H > 0) if need else True); s = np.where(ok, g.random(H.shape), -1).reshape(32, T).argmax(0)
    return s // 4, s % 4, H.reshape(32, T)[s, np.arange(T)]


def few_moves(m, p0, who, day, skip=False):
    """その日の、来られない人の出る場面を前から1つずつ、ほかの日の「その人の出ない場面」と入れかえる。相手は待つ回がいちばん少なくなるもの。
    skip＝来られない日は、その人は待っていないと数える"""
    p = p0.copy()
    for i in range(day * 5, day * 5 + 5):
        if m[p[i]] >> who & 1:
            js = [j for j in range(20) if j // 5 != day and not m[p[j]] >> who & 1 and p[j] == p0[j]]
            Z = np.tile(p[:, None], (1, len(js))); c = np.arange(len(js)); Z[i, c] = p[js]; Z[js, c] = p[i]; v = waiting(m[Z])
            if skip:
                v[day * 5:day * 5 + 5] &= np.uint8(255 - (1 << who))
            p = Z[:, np.bitwise_count(v).sum(0, dtype=np.int64).argmin()]
    return p


def mask(who, day):
    """撮る順×表：来られない日の所だけ、来られない人の印"""
    return np.where(DAY == day, 1 << who, 0).astype(np.uint8)


def away_wait(X, B):
    """来られない日は、その人は待っていないと数えた待つ回の合計［表］"""
    return np.bitwise_count(waiting(X) & ~B).sum(0, dtype=np.int64)


def rebuild(M, who, day, g, begin, away=False):
    """来られない日にその人の場面を置かない決まりを足して、入れかえで決め直す（決まりに外れる場面1つにつき1000回と数えて避ける）"""
    B = np.tile(mask(who, day), (1, STARTS)); N = ~B
    def cost(X):
        v = waiting(X)
        if away:
            v &= N[:, :X.shape[1]]
        return np.bitwise_count(v).sum(0, dtype=np.uint8).astype(np.int64) + 1000 * ((X & B[:, :X.shape[1]]) != 0).sum(0)
    Q, b = swap_search(M, g, cost, begin=begin); assert b.max() < 1000 and not (take(M, Q) & mask(who, day)).any(); return Q, b


def moved(Z, P):
    return (Z != P).sum(0)


def day_moved(Z, P):
    return (np.argsort(Z, 0) // 5 != np.argsort(P, 0) // 5).sum(0)


def fix(M, P, w, seed):
    """2つの直し方で直す。待ちの数え方2通り"""
    T = M.shape[1]; who, day, h = absent_pairs(M, P, rng(seed, 0)); B = mask(who, day); each = lambda s: np.stack([few_moves(M[:, t], P[:, t], int(who[t]), int(day[t]), s) for t in range(T)], 1)
    F = each(False); a = total_wait(take(M, F)); Q, b = rebuild(M, who, day, rng(seed, 1), [F]); assert not (take(M, F) & B).any()
    G = each(True); a2 = away_wait(take(M, G), B); R, b2 = rebuild(M, who, day, rng(seed, 4), [G], True)
    w2 = away_wait(take(M, P), B)                        # もとの順でも、その日のその人の待ちを外した合計
    r = {"on_day": mean_band(h), "wait_on_day": mean_band(w - w2), "wait_on_day_some_pct": 100 * float((w > w2).mean()), "both_few": mean_band(a2 - w2), "both_redo": mean_band(b2 - w2), "few": mean_band(a - w), "redo": mean_band(b - w), "gap": mean_band(a - b), "away_few": mean_band(a2 - w), "away_redo": mean_band(b2 - w), "away_gap": mean_band(a2 - b2),
         "moved_few": mean_band(moved(F, P)), "moved_redo": mean_band(moved(Q, P)), "day_moved_few": mean_band(day_moved(F, P)), "day_moved_redo": mean_band(day_moved(Q, P)),
         "redo_not_more_pct": 100 * float((b <= w).mean()), "few_not_more_pct": 100 * float((a <= w).mean()), "same_pct": 100 * float((a == b).mean()), "away_redo_less_pct": 100 * float((b2 < w).mean())}
    return r, who, day, h, F, a, Q, b, a2, b2


def main():
    out, M, P, w = start(); r, who, day, h, F, a, Q, b, a2, b2 = fix(M, P, w, FIELD_SEED); T = TABLES
    r.update({"before": float(w.mean()), "twice": bool((moved(F, P) == 2 * h).all()), "gap_q10_q50_q90": [int(q_inv(a - b, q)) for q in (.1, .5, .9)], "moved_redo_q10_q50_q90": [int(q_inv(moved(Q, P), q)) for q in (.1, .5, .9)]})
    out["main"] = r; print(r, flush=True)
    out["by_on_day"] = [{"on_day": q, "tables": int((h == q).sum()), "few": mean_band((a - w)[h == q]), "redo": mean_band((b - w)[h == q]), "gap": mean_band((a - b)[h == q])} for q in range(1, 6)]
    out["by_day"] = [{"day": q + 1, "tables": int((day == q).sum()), "few": mean_band((a - w)[day == q]), "redo": mean_band((b - w)[day == q]), "gap": mean_band((a - b)[day == q])} for q in range(4)]
    flat = lambda rows: [{k: v for x, y in q.items() for k, v in (zip((x, x + "_low", x + "_high"), y) if isinstance(y, tuple) else ((x, y),))} for q in rows]
    wcsv(RES / "by_on_day.csv", flat(out["by_on_day"])); wcsv(RES / "by_day.csv", flat(out["by_day"])); print(out["by_on_day"], out["by_day"], flush=True)
    two = np.flatnonzero(h == 2)[:200]; best = []
    for t in two:
        m, p = M[:, t], P[:, t]; d, z = int(day[t]), int(who[t]); I = [i for i in range(d * 5, d * 5 + 5) if m[p[i]] >> z & 1]; J = [j for j in range(20) if j // 5 != d and not m[p[j]] >> z & 1]; Z = []
        for x, y in permutations(J, 2):
            for i, j in ((I[0], I[1]), (I[1], I[0])):
                q = p.copy(); q[I[0]], q[I[1]] = p[x], p[y]; q[x], q[y] = p[i], p[j]; Z.append(q)
        best.append(total_wait(m[np.array(Z).T]).min())
    best = np.array(best); out["two_scenes_all_ways"] = {"tables": len(two), "one_by_one": mean_band((a - w)[two]), "all_ways": mean_band(best - w[two]), "redo": mean_band((b - w)[two]), "gap_all_ways": mean_band(best - b[two])}; print(out["two_scenes_all_ways"], flush=True)
    out["any_day"] = {"no_fix_needed_pct": 100 * float((absent_pairs(M, P, rng(FIELD_SEED, 2), False)[2] == 0).mean())}
    # 組み直した順と待つ回が同じ順の中で、もとの順と同じ位置に残る場面の多いもの
    B = np.tile(mask(who, day), (1, STARTS)); P0 = np.tile(P, (1, STARTS))
    def near(X, Z):
        n = X.shape[1]; return 100 * (np.bitwise_count(waiting(X)).sum(0, dtype=np.uint8).astype(np.int64) + 1000 * ((X & B[:, :n]) != 0).sum(0)) + (Z != P0[:, :n]).sum(0)
    V, v = swap_search(M, rng(FIELD_SEED, 5), near, begin=[Q, F] + [P] * 18); out["near_original"] = {"more": mean_band(v // 100 - w), "moved": mean_band(moved(V, P))}; print(out["near_original"], out["any_day"], flush=True)
    out["remake"] = []
    for s in REMAKE:
        A = make_field(s); C, u = base_orders(A, s); out["remake"].append({"seed": s, **fix(A, C, u, s)[0]}); print(s, flush=True)
    out["remake_range"] = {q: span(out["remake"], q) for q in ("few", "redo", "gap", "away_few", "away_redo", "away_gap", "both_few", "both_redo", "moved_few", "moved_redo")}; print(out["remake_range"], flush=True)
    wcsv(DATA / "per_table.csv", [{"table": t + 1, "person": NAMES[who[t]], "day": int(day[t]) + 1, "scenes_on_day": int(h[t]), "before": int(w[t]), "few": int(a[t]), "redo": int(b[t]), "few_not_counted": int(a2[t]), "redo_not_counted": int(b2[t])} for t in range(T)])
    e = 0; wcsv(DATA / "first_table.csv", [{"scene": s + 1, "people": "".join(NAMES[p] for p in range(8) if M[s, e] >> p & 1), "at_before": int(np.flatnonzero(P[:, e] == s)[0]) + 1, "at_few": int(np.flatnonzero(F[:, e] == s)[0]) + 1, "at_redo": int(np.flatnonzero(Q[:, e] == s)[0]) + 1} for s in range(20)])
    write(out)

    # ---- 図1：1つ目の表の見本 ----
    fig, axs = plt.subplots(3, 1, figsize=(9.6, 9.4)); fig.subplots_adjust(hspace=.36, bottom=.09); q, d = int(who[e]), int(day[e])
    for ax, o, t in ((axs[0], P[:, e], "もとの順"), (axs[1], F[:, e], "少なく動かす"), (axs[2], Q[:, e], "全部を組み直す")):
        n = int((o != P[:, e]).sum()); table_panel(ax, M[:, e], o, f"{t}：待つ回の合計 {total_wait(M[o, e:e + 1])[0]}回" + (f"、位置の変わった場面 {n}" if n else ""), block=5); ax.text(-.25, 8.55, "場面", ha="right", va="center", fontsize=9)
        for c, lw in ((INK, 5), ("white", 2)):
            ax.add_patch(plt.Rectangle((d * 5.4, q), 5, 1, fc="none", ec=c, lw=lw, zorder=5, clip_on=False))
    table_key(fig); save(fig, f"a{NO}_first_table.png", SRC + f"。1つ目の表。すき間は日の境、黒い二重の枠は{NAMES[q]}が来られない{d + 1}日目")

    # ---- 図2：待つ回の増え、数え方2通り ----
    fig, ax = plt.subplots(figsize=(9.8, 5))
    for i, (x, y) in enumerate((("few", "redo"), ("away_few", "away_redo"), ("both_few", "both_redo"))):
        for j, (k, c, hc, ec, n) in enumerate(((x, "white", "////", BLUE, "少なく動かす"), (y, LIGHT, "", INK, "全部を組み直す"))):
            v = r[k]; at = i + (j - .5) * .4; ax.bar(at, v[0], .36, color=c, hatch=hc, ec=ec, lw=.9, label=n if i == 0 else None); ax.plot([at, at], v[1:], color=INK, lw=1.4)
            ax.text(at, v[2] + .25 if v[0] > 0 else v[1] - .3, ("+" if v[0] > 0 else "−") + f"{lab(abs(v[0]))}回", ha="center", va="bottom" if v[0] > 0 else "top")
    ax.axhline(0, color=INK, lw=1); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["来られない日の待ちも\n数える（主な数え方）", "来られない日の待ちを\n直した後だけ数えない", "来られない日の待ちを\nもとの順でも数えない"]); ax.set_ylim(-2.2, 11.5); ax.set_xlim(-.6, 2.6)
    ax.set_ylabel("待つ回の合計の増え（表の平均）"); ax.legend(frameon=False, loc="upper right"); ax.set_title("組み直しで増えるか減るかは、待ちの数え方で変わる"); save(fig, f"a{NO}_two_counts.png", SRC + "。1,000通りの平均。黒い線は平均の幅")

    # ---- 図3：その日の出番の数ごと ----
    fig, ax = plt.subplots(figsize=(8.6, 4.7))
    for j, (k, c, hc, ec, n) in enumerate((("few", "white", "////", BLUE, "少なく動かす"), ("redo", LIGHT, "", INK, "全部を組み直す"))):
        for i, x in enumerate(out["by_on_day"]):
            v = x[k]; at = i + (j - .5) * .4; ax.bar(at, v[0], .37, color=c, hatch=hc, ec=ec, lw=.9, label=n if i == 0 else None); ax.plot([at, at], v[1:], color=INK, lw=1.4); ax.text(at, v[2] + .3, lab(v[0]), ha="center", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{x['on_day']}場面\n（{x['tables']}表）" for x in out["by_on_day"]]); ax.set_ylim(0, max(x["few"][2] for x in out["by_on_day"]) * 1.14); ax.set_xlabel("来られない日の、その人の出番の数"); ax.set_ylabel("待つ回の合計の増え（表の平均）")
    ax.legend(frameon=False, loc="upper left"); ax.set_title("その日の出番が多いほど、少なく動かす直し方の増えが大きい"); save(fig, f"a{NO}_by_scenes.png", SRC + "。黒い線は平均の幅", y=-.05)


if __name__ == "__main__":
    main()
