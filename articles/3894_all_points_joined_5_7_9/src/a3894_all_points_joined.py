"""記事3894：5・7・9個の点を全部結んだ図をでたらめになぞり、描き切れる割合と残る線を数える。
5点と7点はなぞり方を全部たどる。9点と11点は、でたらめに20万回ずつなぞる。"""
import csv, json
from common import *

SRC = "作成者が置いた架空の図（記事3894）"
RUNS, BATCH = 200_000, 50_000


def r4(x):
    return round_half_up(x, 4)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1      # 読み直して、全行の列の数が同じかを見る


def check_field():
    got = rounded(field_check()); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def all_even_board(n):
    """n が偶数のとき、向かいの1点とだけ結ばない図。どの点にも偶数本が集まる"""
    return Board(n, [e for e in combinations(range(n), 2) if e[1] - e[0] != n // 2])


def many(board, runs, rng, rule="random", batch=BATCH):
    """runs 回なぞり、残る線の数を返す"""
    out = []
    for i in range(0, runs, batch):
        m = min(batch, runs - i); out.append(ones(trace_random(board, np.full(m, (1 << board.size) - 1), np.zeros(m), rng, rule)))
    return np.concatenate(out)


def counted(left, size):
    """20万回などの値。幅は平均±1.96×標準誤差"""
    N = len(left); p = 100 * (left == 0).mean(); h = 1.96 * np.sqrt(p * (100 - p) / N); e = 1.96 * left.std(ddof=1) / np.sqrt(N); miss = left[left > 0]
    q = 1.96 * miss.std(ddof=1) / np.sqrt(len(miss))
    return {"runs": N, "finish_pct": r4(p), "finish_low": r4(p - h), "finish_high": r4(p + h), "left_mean": r4(left.mean()), "left_plus_minus": r4(e),
            "left_when_failed": r4(miss.mean()), "left_when_failed_plus_minus": r4(q), "left_pct_of_lines": r4(100 * left.mean() / size), "failed_left_pct_of_lines": r4(100 * miss.mean() / size)}


def traced(board, rule="random"):
    """全部たどった値"""
    t = trace_all(board, [(1 << board.size) - 1], [0], rule)[0]; left = t @ np.arange(len(t)); f = left / (1 - t[0]) if t[0] < 1 - 1e-12 else None
    return t, {"finish_pct": r4(100 * t[0]), "left_mean": r4(left), "left_when_failed": r4(f) if f else None,
               "left_pct_of_lines": r4(100 * left / board.size), "failed_left_pct_of_lines": r4(100 * f / board.size) if f else None}


def main():
    out = {"field_check": check_field()}; dist, rows = {}, []
    for n in (5, 7):
        b = full_board(n); dist[n], a = traced(b); ways = int(trace_all(b, [(1 << b.size) - 1], [0], count=True)[0, 0])
        c = counted(many(b, RUNS, np.random.default_rng([3894, n])), b.size)
        out[f"points_{n}"] = {"lines": b.size, "how": "全部たどった", **a, "ways_to_finish_from_one_point": ways, "check_by_200000_runs": c}
    for n in (9, 11):
        b = full_board(n); left = many(b, RUNS, np.random.default_rng([3894, n])); dist[n] = np.bincount(left, minlength=b.size + 1) / RUNS
        rm = [counted(many(b, RUNS, np.random.default_rng([389400 + q, n])), b.size) for q in range(1, 6)]
        span = lambda k: [min(r[k] for r in rm), max(r[k] for r in rm)]
        out[f"points_{n}"] = {"lines": b.size, "how": "でたらめに20万回", **counted(left, b.size), "remake": {k: span(k) for k in ("finish_pct", "left_mean", "left_when_failed")}}
        print(n, out[f"points_{n}"], flush=True)
    b = full_board(9); out["points_9_one_million_runs"] = counted(many(b, 1_000_000, np.random.default_rng([3894, 9, 2])), b.size)
    # ---- 決まりを変える：向かいの1点と結ばない図、行き止まりを後回し ----
    ev = []
    for n in (4, 6):
        b = all_even_board(n); ev.append({"points": n, "lines": b.size, "finish_pct": traced(b)[1]["finish_pct"], "left_mean": traced(b)[1]["left_mean"]})
    b = all_even_board(8); c = counted(many(b, RUNS, np.random.default_rng([3894, 8]), batch=RUNS), b.size)
    ev.append({"points": 8, "lines": b.size, **{k: c[k] for k in ("finish_pct", "left_mean", "finish_low", "finish_high")}}); out["not_joined_to_opposite"] = ev
    later = [{"points": n, **{k: traced(full_board(n), "later")[1][k] for k in ("finish_pct", "left_mean")}} for n in (5, 7)]
    rng = np.random.default_rng([3888, 1]); many9 = lambda rule: ones(trace_random(full_board(9), np.full(100_000, (1 << 36) - 1), np.zeros(100_000), rng, rule))
    many9("random"); c = counted(many9("later"), 36); later.append({"points": 9, **{k: c[k] for k in ("finish_pct", "left_mean", "finish_low", "finish_high")}}); out["dead_ends_later"] = later
    # ---- 残る線の数ごとの割合 ----
    for n in (5, 7, 9, 11):
        for i, v in enumerate(dist[n]):
            if v > 0:
                rows.append({"points": n, "lines": n * (n - 1) // 2, "lines_left": i, "pct": r4(100 * v)})
    write_csv(DATA / "left_distribution.csv", rows)
    out["fewest_left_when_failed"] = {str(n): min(r["lines_left"] for r in rows if r["points"] == n and r["lines_left"] > 0) for n in (5, 7, 9, 11)}
    out["left_3_pct"] = {str(n): r4(100 * dist[n][3]) for n in (5, 7, 9, 11)}
    out["left_over_half_pct"] = {str(n): r4(100 * sum(v for i, v in enumerate(dist[n]) if 2 * i > n * (n - 1) // 2)) for n in (5, 7, 9, 11)}
    keys = ["finish_pct", "left_mean", "left_when_failed", "left_pct_of_lines", "failed_left_pct_of_lines"]
    write_csv(RES / "by_points.csv", [{"points": n, "lines": out[f"points_{n}"]["lines"], **{k: out[f"points_{n}"][k] for k in keys}} for n in (5, 7, 9, 11)])
    json.dump(out, open(RES / "a3894_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    P = [out[f"points_{n}"] for n in (5, 7, 9, 11)]; lab = [f"{n}点\n{p['lines']}本" for n, p in zip((5, 7, 9, 11), P)]; lab[3] += "（参考）"
    # ---- 図1：見本 ----
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
    for ax, n, p in zip(axes, (5, 7, 9), P):
        a = np.pi / 2 - 2 * np.pi * np.arange(n) / n; x, y = np.cos(a), np.sin(a)
        for i, j in combinations(range(n), 2):
            ax.plot([x[i], x[j]], [y[i], y[j]], color=INK, lw=1, zorder=1)
        ax.scatter(x, y, s=60, color=GREEN, zorder=2); ax.set_aspect("equal"); ax.axis("off"); ax.margins(.08)
        ax.set_title(f"{n}点・{p['lines']}本\n描き切れる割合 {'約' if n == 9 else ''}{round_half_up(p['finish_pct'], 1):.1f}%\n残る線の平均 {'約' if n == 9 else ''}{round_half_up(p['left_mean'], 2):.2f}本", fontsize=11)
    fig.suptitle("全部の点を結んだ図（どの点から始めてもよい）", y=1.02); fig.tight_layout(); save(fig, "a3894_joined_figures.png", SRC)
    # ---- 図2：描き切る割合と残り ----
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2)); x = np.arange(4)
    for ax, k, yl, tt, nd, col in ((axes[0], "finish_pct", "描き切れる割合（%）", "描き切れる割合", 1, GREEN), (axes[1], "left_mean", "本", "残る線の平均（描き切れた回は0本）", 2, BLUE)):
        v = [p[k] for p in P]; ax.bar(x, v, .6, color=col)
        for i, q in enumerate(v):
            ax.text(i, q + max(v) * .02, f"{round_half_up(q, nd):.{nd}f}", ha="center", fontsize=9.5)
        ax.set_ylim(0, 100 if k == "finish_pct" else max(v) * 1.15); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12); ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9)
    ax = axes[2]
    for k, c, l, m in (("failed_left_pct_of_lines", BROWN, "描き切れない回だけ", "s"), ("left_pct_of_lines", BLUE, "全部の回", "o")):
        v = [p[k] for p in P]; ax.plot(x, v, marker=m, color=c, label=l)
        for i, q in enumerate(v):
            ax.text(i + .06, q + 1.2, f"{round_half_up(q, 1):.1f}", ha="left", fontsize=9)
    ax.set_ylim(0, 40); ax.set_xlim(-.3, 3.5); ax.set_ylabel("全部の線のうち（%）"); ax.set_title("残る線は、線全体の何%か", fontsize=12); ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=9); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); save(fig, "a3894_by_points.png", SRC + "。5・7点は全部たどった値、9・11点は20万回ずつ")
    # ---- 図3：残る線の数ごと ----
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), sharey=True)
    for ax, n in zip(axes, (5, 7, 9)):
        d = [(r["lines_left"], r["pct"]) for r in rows if r["points"] == n]; ax.bar([i for i, _ in d[1:]], [v for _, v in d[1:]], .75, color=BLUE)
        for i, v in d[1:]:
            if i <= 4:
                ax.text(i, v + .2, f"{round_half_up(v, 1):.1f}", ha="center", fontsize=8.5)
        ax.set_title(f"{n}点（描き切れた{round_half_up(d[0][1], 1):.1f}%は除く）", fontsize=11); ax.set_xlabel("残る線の数（本）"); ax.set_xlim(0, 25); ax.set_xticks(range(0, 25, 3))
    axes[0].set_ylabel("全部の回のうち（%）"); fig.suptitle("描き切れないときに残る線の数（1本・2本で止まる回はない）", y=1.02)
    fig.tight_layout(); save(fig, "a3894_left_distribution.png", SRC + "。5・7点は全部たどった値、9点は20万回")


if __name__ == "__main__":
    main()
