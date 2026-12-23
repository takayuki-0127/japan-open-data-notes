"""3387 1日5場面で4日に分けて撮るとき、話の順と待つ回の少ない順とで、8人の来る日の合計は何日違い、来る日を少なくする順にするとさらに何日減るのか？（撮影の順番）

共通の場（場の種3381）の出番の表1,000通り。撮る順の頭から5場面ずつを1日とし、その日に1つでも出番のある人の数を4日分足す。
話の順、待つ回で決めた順、来る日で決めた順の3つを比べる。
"""
import json
from itertools import combinations
from math import comb
import numpy as np
from common import *

NO = 3387
SRC = "出典：作成者が置いた架空のデータ（記事3387。場の乱数の種 3381）"
CHECK = 500                              # 置き方を変える確かめに使う表の数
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


def days(X, L=5):
    """8人の来る日の合計［表］。頭から L 場面ずつが1日"""
    n, R = X.shape; return np.bitwise_count(np.bitwise_or.reduce(X.reshape(n // L, L, R), 1)).sum(0, dtype=np.int64)


def inside(X, L=5):
    """日ごとに分けて数えた待つ回の合計［表］（日をまたぐ待ちは入れない）"""
    return sum(total_wait(X[i:i + L]) for i in range(0, len(X), L))


def random_days(k, L=5, n=SCENES):
    """式：でたらめな順の来る日＝日の数×（1−その日に出番が1つもない割合）"""
    e = np.array([n // L * (1 - comb(n - L, q) / comb(n, q)) for q in range(n + 1)]); return e[k].sum(0)


def least_days(m):
    """確かめ用：1つの表で、5場面ずつ4日への分け方を全部試したときの、来る日のいちばん小さい合計"""
    U = np.zeros(1 << SCENES, np.uint8)
    for s in range(SCENES):
        U[1 << s:2 << s] = U[:1 << s] | m[s]
    F = np.array([sum(1 << i for i in q) for q in combinations(range(SCENES), 5)]); c = np.bitwise_count(U[F]); ten = np.full(1 << SCENES, 99, np.uint8)
    for f, v in zip(F, c):
        ok = (F & f) == 0; k = F[ok] | f; ten[k] = np.minimum(ten[k], v + c[ok])
    return int((ten.astype(int) + ten[::-1]).min())


def measure(M, P, w, seed):
    a, b = days(M), days(take(M, P)); Q, d = swap_search(M, rng(seed), lambda X: days(X))
    r = {"story": mean_band(a), "by_wait": mean_band(b), "by_days": mean_band(d), "story_minus_wait": mean_band(a - b), "wait_minus_days": mean_band(b - d), "story_minus_days": mean_band(a - d)}
    return r, Q, a, b, d


def main():
    out, M, P, w = start(); r, Q, a, b, d = measure(M, P, w, FIELD_SEED); k = counts(M); st = total_wait(M); wd = total_wait(take(M, Q)); T = np.arange(TABLES)
    r.update({"random_formula": float(random_days(k).mean()), "floor": float((-(-k // 5)).sum(0).mean()), "wait_story": float(st.mean()), "wait_by_wait": float(w.mean()), "wait_by_days": float(wd.mean()),
              "not_fewer_than_story_pct": 100 * float((b >= a).mean()), "same_as_days_pct": 100 * float((b == d).mean()), "at_floor_pct": 100 * float((d == (-(-k // 5)).sum(0)).mean()),
              "inside_story": float(inside(M).mean()), "inside_by_wait": float(inside(take(M, P)).mean()), "inside_by_days": float(inside(take(M, Q)).mean()),
              "story_minus_wait_q10_q50_q90": [int(q_inv(a - b, q)) for q in (.1, .5, .9)], "wait_minus_days_q10_q50_q90": [int(q_inv(b - d, q)) for q in (.1, .5, .9)]})
    wait_first = lambda X: total_wait(X) * 1000 + days(X)
    days_first = lambda X: days(X) * 1000 + total_wait(X)
    x = swap_search(M, rng(FIELD_SEED, 1), wait_first, begin=[P])[1]; y = swap_search(M, rng(FIELD_SEED, 2), days_first, begin=[Q])[1]
    r["wait_tie"] = {"wait": mean_band(x // 1000), "days": mean_band(x % 1000), "days_less_than_common": mean_band(b - x % 1000), "days_more_than_by_days": mean_band(x % 1000 - d)}
    r["days_tie"] = {"wait": mean_band(y % 1000), "days": mean_band(y // 1000), "wait_more_than_common": mean_band(y % 1000 - w)}
    out["main"] = r; print(r, flush=True)
    pd = lambda X: np.stack([((np.bitwise_or.reduce(X.reshape(4, 5, -1), 1) >> p) & 1).sum(0) for p in range(PEOPLE)])
    da, db, dq = pd(M), pd(take(M, P)), pd(take(M, Q)); by = [{"appearances": q, "people": int((k == q).sum()), "story": float(da[k == q].mean()), "by_wait": float(db[k == q].mean()), "by_days": float(dq[k == q].mean()), "floor": -(-q // 5)} for q in range(1, 16) if (k == q).sum() >= 100]
    out["by_appearances"] = by; wcsv(DATA / "by_appearances.csv", by)
    ex = [least_days(M[:, t]) for t in range(20)]; out["all_splits"] = {"tables": 20, "least": ex, "swap": d[:20].tolist(), "equal": ex == d[:20].tolist()}; print(out["all_splits"], flush=True)
    out["remake"] = []
    for s in REMAKE:
        A = make_field(s); B, v = base_orders(A, s); out["remake"].append({"seed": s, **measure(A, B, v, s)[0]}); print(s, flush=True)
    out["remake_range"] = {q: span(out["remake"], q) for q in ("story", "by_wait", "by_days", "story_minus_wait", "wait_minus_days")}; print(out["remake_range"], flush=True)
    rows = []
    def add(name, X, u, z, L=5, people=PEOPLE):
        s, p, q = days(X, L), days(u, L), z; g, h = mean_band(s - p), mean_band(p - q)
        rows.append({"case": name, "tables": X.shape[1], "random_formula": float(random_days(counts(X, people), L).mean()), "story": float(s.mean()), "by_wait": float(p.mean()), "by_days": float(q.mean()), "story_minus_wait": g[0], "sw_low": g[1], "sw_high": g[2], "wait_minus_days": h[0], "wd_low": h[1], "wd_high": h[2]}); print(rows[-1], flush=True)
    add("主な置き方（1日5場面×4日）", M, take(M, P), d)
    for L in (4, 10):
        f = lambda X: days(X, L); add(f"1日{L}場面×{SCENES // L}日", M, take(M, P), swap_search(M, rng(FIELD_SEED, 3), f)[1], L)
    for n, kw in (("出番の割合20%", {"rate": .2}), ("出番の割合50%", {"rate": .5}), ("出番の割合70%", {"rate": .7}), ("前の場面の引きつぎ0%", {"carry": 0}), ("前の場面の引きつぎ60%", {"carry": .6}), ("出る人4人", {"people": 4}), ("出る人12人", {"people": 12})):
        X = make_field(FIELD_SEED, CHECK, **kw); O = swap_search(X, rng(FIELD_SEED, 4), starts=10)[0]; add(n, X, take(X, O), swap_search(X, rng(FIELD_SEED, 5), lambda X: days(X), starts=10)[1], people=kw.get("people", 8))
    out["cases"] = rows; wcsv(RES / "cases.csv", rows)
    wcsv(DATA / "per_table.csv", [{"table": i + 1, "days_story": int(a[i]), "days_by_wait": int(b[i]), "days_by_days": int(d[i]), "wait_by_wait": int(w[i]), "wait_by_days": int(wd[i])} for i in T])
    wcsv(DATA / "first_table.csv", [{"scene": s + 1, "people": "".join(NAMES[p] for p in range(8) if M[s, 0] >> p & 1), "at_by_wait": int(np.flatnonzero(P[:, 0] == s)[0]) + 1, "at_by_days": int(np.flatnonzero(Q[:, 0] == s)[0]) + 1} for s in range(20)])
    write(out)

    # ---- 図1：1つ目の表の見本 ----
    fig, axs = plt.subplots(3, 1, figsize=(9.6, 9.4)); fig.subplots_adjust(hspace=.36, bottom=.09)
    for ax, o, t, n in ((axs[0], np.arange(20), "話の順", a[0]), (axs[1], P[:, 0], "待つ回で決めた順", b[0]), (axs[2], Q[:, 0], "来る日で決めた順", d[0])):
        table_panel(ax, M[:, 0], o, f"{t}：来る日の合計 {n}日、待つ回の合計 {total_wait(M[o, :1])[0]}回", block=5); ax.text(-.25, 8.55, "場面", ha="right", va="center", fontsize=9)
    table_key(fig); save(fig, f"a{NO}_first_table.png", SRC + "。1つ目の表。すき間は日の境")

    # ---- 図2：来る日の合計 ----
    fig, ax = plt.subplots(figsize=(9.6, 4.8)); t = r["wait_tie"]["days"]
    z = [("でたらめな順\n（式）", (r["random_formula"],) * 3, ORANGE, "", ORANGE), ("話の順", r["story"], GREEN, "", GREEN), ("待つ回で\n決めた順", r["by_wait"], BLUE, "", BLUE), ("待つ回が同じ中で\n来る日の少ない順", t, "white", "////", BLUE), ("来る日で\n決めた順", r["by_days"], BROWN, "", BROWN)]
    for i, (n, q, c, h, e) in enumerate(z):
        ax.bar(i, q[0], .6, color=c, hatch=h, ec=e); ax.plot([i, i], q[1:], color=INK, lw=1.4); ax.text(i, q[2] + .5, f"{lab(q[0])}日", ha="center")
    ax.axhline(r["floor"], color=INK, ls=":", lw=1.3, label=f"出番の数÷5の切り上げの合計 {lab(r['floor'])}日（これより少なくできない）"); ax.legend(frameon=False, loc="upper right", fontsize=9.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([n for n, *_ in z]); ax.set_ylim(0, 34); ax.set_ylabel("8人の来る日の合計（表の平均）"); ax.set_title(f"話の順から{lab(r['story_minus_wait'][0])}日、来る日で決めるとさらに{lab(r['wait_minus_days'][0])}日少ない")
    save(fig, f"a{NO}_days.png", SRC + "。1日5場面、1,000通りの平均。細い黒い線は平均の幅")

    # ---- 図3：置き方を変える ----
    fig, ax = plt.subplots(figsize=(9.2, 6)); n = len(rows)
    for i, x in enumerate(rows):
        ax.barh(i - .19, x["story_minus_wait"], .36, color=GREEN, label="話の順 − 待つ回で決めた順" if i == 0 else None); ax.barh(i + .19, x["wait_minus_days"], .36, color=BROWN, label="待つ回で決めた順 − 来る日で決めた順" if i == 0 else None)
        for y, q in ((i - .19, "sw"), (i + .19, "wd")):
            ax.plot([x[q + "_low"], x[q + "_high"]], [y, y], color=INK, lw=1.4)
        ax.text(x["sw_high"] + .08, i - .19, f"{lab(x['story_minus_wait'])}日", va="center", fontsize=9.5); ax.text(x["wd_high"] + .08, i + .19, f"{lab(x['wait_minus_days'])}日", va="center", fontsize=9.5)
    ax.set_yticks(range(n)); ax.set_yticklabels([x["case"] for x in rows]); ax.invert_yaxis(); ax.set_xlim(0, max(x["sw_high"] for x in rows) * 1.14); ax.set_xlabel("来る日の合計が何日少なくなるか")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.4, -.2), ncol=2, fontsize=9.5); ax.set_title("少なくなる日数は、出番の割合や人の数で変わる"); save(fig, f"a{NO}_cases.png", SRC + f"。割合・引きつぎ・人の数を変えた分は{CHECK}通りの表。黒い線は差の幅", y=-.05)


if __name__ == "__main__":
    main()
