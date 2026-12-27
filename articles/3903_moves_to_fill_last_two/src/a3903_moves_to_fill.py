"""3903：でたらめに置いて2マスだけ残った枠を、全部埋めるのに動かす板のいちばん少ない枚数"""
import csv, json
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3903）。板を敷く枠、乱数の種 3903"
gen = lambda *a: np.random.default_rng(list(a))


def rh(x, n=4):
    return round_half_up(x, n)


def dump(d, name):
    f = lambda v: {str(k): f(i) for k, i in v.items()} if isinstance(v, dict) else [f(i) for i in v] if isinstance(v, (list, tuple, np.ndarray)) else bool(v) if isinstance(v, (bool, np.bool_)) else int(v) if isinstance(v, (int, np.integer)) else round(float(v), 10) if isinstance(v, (float, np.floating)) else v
    (RES / name).write_text(json.dumps(f(d), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def wcsv(path, rows):
    """csv モジュールで書き、読み直して列の数がそろうかを確かめる"""
    g = lambda v: rh(v, 6) if isinstance(v, (float, np.floating)) else v
    with open(path, "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0]); w.writerows([g(v) for v in r.values()] for r in rows)
    with open(path, newline="", encoding="utf-8") as h:
        assert {len(r) for r in csv.reader(h)} == {len(rows[0])}


def checked():
    got = rounded(field_check()); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def wmean(x, W=None):
    return float(np.average(np.asarray(x, float), weights=W))


def filled(K):
    """全部埋まった枠だけを取り出す"""
    return K[left_over(K) == 0]


RUNS = {4: 20000, 6: 60000, 8: 100000}


def cell_first(n, runs, rng):
    """でたらめの別の決まり：先に空いたマスを選び、置ける向き（上下左右）から1つを同じ割合で選ぶ"""
    out = []
    for i in range(0, runs, BATCH):
        t = min(BATCH, runs - i); o = np.argsort(rng.random((t, n * n)), 1); u = rng.random((t, n * n, 4)); q = np.full((t, n + 2, n + 2), 9, np.uint8); q[:, 1:-1, 1:-1] = EMPTY; r = np.arange(t)
        dy, dx = np.array([0, 0, 1, -1]), np.array([1, -1, 0, 0]); me, you = np.array([LEFT, RIGHT, TOP, BOTTOM], np.uint8), np.array([RIGHT, LEFT, BOTTOM, TOP], np.uint8)
        for k in range(n * n):
            y, x = np.divmod(o[:, k], n); y, x = y + 1, x + 1; ok = (q[r[:, None], y[:, None] + dy, x[:, None] + dx] == EMPTY) & (q[r, y, x] == EMPTY)[:, None]; d = np.where(ok, u[:, k], -1).argmax(1); g = ok.any(1)
            q[r[g], y[g], x[g]] = me[d[g]]; q[r[g], (y + dy[d])[g], (x + dx[d])[g]] = you[d[g]]
        out.append(q[:, 1:-1, 1:-1])
    return np.concatenate(out)


def boards(K):
    """板の置き場所ごとに、置いてあれば1"""
    return np.concatenate([(K[:, :, :-1] == LEFT).reshape(len(K), -1), (K[:, :-1, :] == TOP).reshape(len(K), -1)], 1).astype(np.float32)


def share(ok):
    p = float(np.mean(ok)); e = 1.96 * np.sqrt(p * (1 - p) / len(ok)); return [p * 100, (p - e) * 100, (p + e) * 100]


def two_left(K):
    """2マスだけ残った枠、動かす枚数、空きの離れ（縦と横の差の合計）、空きの行の番号"""
    n = K.shape[1]; Z = K[left_over(K) == 2]; m = np.array([moves_to_fill(k) for k in Z]); ij = np.nonzero(Z.reshape(len(Z), -1) == EMPTY)[1].reshape(-1, 2)
    return Z, m, np.abs(ij // n @ [1, -1]) + np.abs(ij % n @ [1, -1]), ij // n


def summary(K):
    Z, m, d, row = two_left(K)
    return {"runs": len(K), "two_left": len(m), "two_left_pct": len(m) / len(K) * 100, "moves": mean_band(m), "one_move_pct": share(m == 1), "counts": {k: int((m == k).sum()) for k in range(1, m.max() + 1)},
            "by_distance": {int(k): {"runs": int((d == k).sum()), "share_pct": (d == k).mean() * 100, "moves": m[d == k].mean(), "one_move": int((m[d == k] == 1).sum()), "one_move_pct": (m[d == k] == 1).mean() * 100} for k in np.unique(d)},
            "empties_all_in_bottom_row": bool((row == K.shape[1] - 1).all())}


def main():
    out = {"field_check": checked(), "random": {}, "order": {}, "cell_first": {}, "remake": {}, "order_remake": {}, "nearest_check": {}}; keep = None
    for n, r in RUNS.items():
        K = at_random(n, n, r, gen(3903, n, n, 0)); out["random"][f"{n}x{n}"] = summary(K)
        if n < 8:                                             # 全部の敷き方の中の、いちばん似たものと違う枚数に照らす
            Z, m, d, _ = two_left(K); A = all_ways(n, n); T, Q = boards(A), boards(Z); near = np.concatenate([(Q[i:i + 500] @ T.T).max(1) for i in range(0, len(Q), 500)]).astype(int)
            out["nearest_check"][f"{n}x{n}"] = {"frames": len(m), "all_equal": bool((n * n // 2 - 1 - near == m).all())}
            if n == 6:
                keep = [(Z[i], A[int((Q[i] @ T.T).argmax())], int(m[i]), int(d[i])) for i in (np.flatnonzero(m == 1)[0], np.flatnonzero(m == 3)[0])]
        del K
        if n > 4:
            out["order"][f"{n}x{n}"] = summary(in_order(n, n, r, gen(3903, n, n, 1))); out["cell_first"][f"{n}x{n}"] = summary(cell_first(n, r, gen(3903, n, n, 3)))
            out["remake"][f"{n}x{n}"] = {}; out["order_remake"][f"{n}x{n}"] = {}
            for s in range(390301, 390306):
                a = summary(at_random(n, n, r, gen(s, n, n, 0))); out["remake"][f"{n}x{n}"][s] = {"two_left": a["two_left"], "moves": a["moves"][0], "one_move_pct": a["one_move_pct"][0], "most": max(a["counts"]), "far_one_move": sum(v["one_move"] for k, v in a["by_distance"].items() if k >= 5)}
                b = summary(in_order(n, n, r, gen(s, n, n, 1))); out["order_remake"][f"{n}x{n}"][s] = {"two_left": b["two_left"], "moves": b["moves"][0], "one_move": b["counts"][1], "empties_all_in_bottom_row": b["empties_all_in_bottom_row"]}
    dump(out, "a3903_main.json")
    rows = [(nm, k, v) for nm, g in (("でたらめ", "random"), ("でたらめ（先にマスを選ぶ）", "cell_first"), ("順に置く", "order")) for k, v in out[g].items()]
    wcsv(RES / "rules.csv", [{"rule": a, "frame": k, "runs": v["runs"], "two_left": v["two_left"], "moves_mean": v["moves"][0], "moves_low": v["moves"][1], "moves_high": v["moves"][2], "one_move_pct": v["one_move_pct"][0], "one_move_low": v["one_move_pct"][1], "one_move_high": v["one_move_pct"][2]} for a, k, v in rows])
    wcsv(DATA / "by_distance.csv", [{"rule": a, "frame": k, "distance": d, **x} for a, k, v in rows for d, x in v["by_distance"].items()])
    wcsv(DATA / "by_moves.csv", [{"rule": a, "frame": k, "moves": m, "runs": x} for a, k, v in rows for m, x in v["counts"].items()])
    figures(out, keep)


def figures(out, keep):
    # ---- 図1 ----
    def places_of(k):
        return {(int(y), int(x), int(k[y, x])) for y, x in zip(*np.nonzero((k == LEFT) | (k == TOP)))}
    fig, ax = plt.subplots(1, 4, figsize=(14, 4.2))
    for j, (z, a, m, d) in enumerate(keep):
        p, q = places_of(z), places_of(a); assert len(p - q) == m and len(q - p) == m + 1
        draw_ways(ax[2 * j], z, {s[:2] for s in p - q}); draw_ways(ax[2 * j + 1], a, {s[:2] for s in q - p}); ax[2 * j].set_title(f"例{j + 1}　前：空き（斜線）の離れは{d}\n動かすのは紫の縁の{m}枚", fontsize=11); ax[2 * j + 1].set_title(f"例{j + 1}　あと：紫の縁は\n動かした{m}枚と、足した1枚", fontsize=11)
    fig.tight_layout(); save(fig, "a3903_before_after.png", SRC + "。例1・例2は、動かす枚数が1枚・3枚の最初の回。青い板が横、白い板が縦")
    # ---- 図2 ----
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, n in zip(axs, (6, 8)):
        a, b = out["random"][f"{n}x{n}"], out["order"][f"{n}x{n}"]; x = np.arange(1, max(*a["counts"], *b["counts"]) + 1); u, v = ([c["counts"].get(int(i), 0) / c["two_left"] * 100 for i in x] for c in (a, b))
        ax.bar(x - .2, u, .4, color=GREEN, label="でたらめに置いて2マス残った回"); ax.bar(x + .2, v, .4, color=ORANGE, label="順に置いて2マス残った回")
        for i in x[:3]:
            ax.text(i - .2, u[i - 1] + 1, f"{rh(u[i - 1], 1):.1f}", ha="center", fontsize=9); ax.text(i + .2, v[i - 1] + 1, f"{rh(v[i - 1], 1):.1f}" if v[i - 1] else "0", ha="center", fontsize=9)
        ax.set_xticks(x); ax.set_xlabel("動かす板の枚数"); ax.set_title(f"{n}×{n}　平均　でたらめ{rh(a['moves'][0], 1):.1f}枚・順{rh(b['moves'][0], 1):.1f}枚", fontsize=12)
    axs[0].set_ylabel("2マス残った回のうちの割合（%）"); axs[0].set_ylim(0, 80); axs[1].legend(frameon=False, fontsize=10); fig.tight_layout(); save(fig, "a3903_moves.png", SRC)
    # ---- 図3 ----
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, n in zip(axs, (6, 8)):
        t = out["random"][f"{n}x{n}"]["by_distance"]; k = list(t); one = [t[i]["share_pct"] * t[i]["one_move_pct"] / 100 for i in k]; al = [t[i]["share_pct"] for i in k]
        ax.bar(k, one, 1.4, color=GREEN, label="1枚動かすだけで埋まる"); ax.bar(k, [p - q for p, q in zip(al, one)], 1.4, bottom=one, color="white", edgecolor=GREEN, hatch="///", label="2枚以上動かす")
        for i, p in zip(k, al):
            ax.text(i, p + 1, f"{rh(p, 1):.1f}%", ha="center", fontsize=9.5)
        ax.set_xticks(k); ax.set_xlabel("空きの2マスの離れ（縦の差＋横の差）"); ax.set_title(f"{n}×{n}", fontsize=12)
    axs[0].set_ylabel("2マス残った回のうちの割合（%）"); axs[0].set_ylim(0, 65); axs[1].legend(frameon=False, fontsize=10); fig.tight_layout(); save(fig, "a3903_distance.png", SRC)


if __name__ == "__main__":
    main()
