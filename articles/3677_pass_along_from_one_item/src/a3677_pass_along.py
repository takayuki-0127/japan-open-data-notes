"""3677 世話役が品を1つだけ出し、受け取った人が次の人へ自分の品を渡していくと、渡す相手をでたらめに選んでも、2人どうしで組むより何人多く取りかえられるのか？（ほしい物の交換会）

1つの会で20回、世話役の品をほしい3人と、渡す相手を引き直す。会ごとに平均して、同じ会の2人の組だけの人数と比べる。
"""
import json
from common import *

ART = 3677
SRC = "出典：作成者が置いた架空の交換会（乱数の種 3669・3677）"
REMAKE = [366901, 366902, 366903, 366904, 366905]


def field_result():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in r) + "\n")


def write_json(out):
    with open(RES / f"a{ART}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def err(band):
    """棒や点に付ける幅の線"""
    b = np.atleast_2d(np.array(band, float)); return [b[:, 0] - b[:, 1], b[:, 2] - b[:, 0]]


def r2(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


KINDS = {"hot40": "人気の品に票の40%", "hot60": "人気の品に票の60%", "wants2": "書く数2つ", "wants4": "書く数4つ", "people30": "30人", "people100": "100人", "vary1to5": "書く数が1〜5でばらつく", "circles": "好みの組が2つ"}


def field(kind="base", seed=FIELD_SEED):
    """共通の場と、置き方を1つだけ変えた場（会のリスト）"""
    if kind.startswith("hot"): return draw_wants(seed, share=int(kind[3:]) / 100)
    if kind in ("wants2", "wants4"): return draw_wants(seed, top=int(kind[-1]))
    if kind == "people30": return draw_wants(seed, people=30)
    if kind == "people100": return draw_wants(seed, 300, 100)
    if kind == "vary1to5":       # 書く数が人ごとに1〜5（平均3）
        w = draw_wants(seed, top=5); k = np.random.default_rng([seed, 2]).integers(1, 6, (FAIRS, PEOPLE))
        return [[row[:m] for row, m in zip(a, b)] for a, b in zip(w.tolist(), k)]
    if kind == "circles":        # 25人ずつ2つの好みの組。自分の組の品を9倍選びやすい
        g = np.random.default_rng([seed, 3]).random((FAIRS, PEOPLE)).argsort(1).argsort(1) % 2
        wait = -np.log1p(-np.random.default_rng([seed, 0, PEOPLE]).random((FAIRS, PEOPLE, PEOPLE)))
        wait /= np.where(g[:, :, None] == g[:, None, :], 9.0, 1.0)
        wait[:, np.arange(PEOPLE), np.arange(PEOPLE)] = np.inf
        return np.argsort(wait, 2, kind="stable")[:, :, :WANTS]
    return draw_wants(seed)


EACH, STARTERS, TRIES = 20, 3, 200


def wanters_of(w):
    """品ごとに、その品をほしいと書いた人の一覧"""
    wt = [[] for _ in w]
    for i, x in enumerate(w):
        for j in x: wt[int(j)].append(i)
    return wt


def pass_along(wt, first, rng=None):
    """受け取った人の列。rng があれば次の人をでたらめに、なければ「その人の品をほしい残りの人」がいちばん多い人を選ぶ"""
    left, cand, line = set(range(len(wt))), list(first), []
    while cand:
        if rng is not None: p = cand[int(rng.random() * len(cand))]
        else: p = cand[int(np.argmax([sum(q in left for q in wt[p] if q != p) for p in cand]))]
        left.remove(p); line.append(p); cand = [q for q in wt[p] if q in left]
    return line


def line_ok(w, first, line):
    """列の決まりを、ほしい品の一覧から確かめる：始めは世話役の品をほしい人、次は前の人の品を書いた人、同じ人は1回だけ、終わりは渡せる相手なし"""
    want = [set(map(int, x)) for x in w]
    return line[0] in first and len(set(line)) == len(line) and all(a in want[b] for a, b in zip(line, line[1:])) and not any(line[-1] in want[q] for q in range(len(w)) if q not in line)


def scene(W, redo=0, tries=0, starters=STARTERS, check=False):
    rng = np.random.default_rng([ART, redo]); n = len(W[0]); A, B, M, D, runs, ok = [], [], [], [], [], True
    for w in W:
        wt = wanters_of(w); b = people_in(best_short(w, 2)); firsts = [[int(x) for x in rng.permutation(n)[:starters]] for _ in range(EACH)]
        lines = [pass_along(wt, x, rng) for x in firsts]; v = [len(x) for x in lines]; A.append(np.mean(v)); B.append(b); runs += [(x, b) for x in v]
        M.append(np.mean([len(pass_along(wt, x)) for x in firsts]))
        if tries: D.append(max(len(pass_along(wt, firsts[0], rng)) for _ in range(tries)))
        if check: ok &= all(line_ok(w, x, y) for x, y in zip(firsts, lines))
    A, B, L = np.array(A), np.array(B), np.array(runs); pct = lambda x: float(100 * np.mean(x))
    o = {"pass": mean_band(A), "pairs": mean_band(B), "pass_minus_pairs": mean_band(A - B), "pass_to_most_wanted": mean_band(M),
         "runs_pct_more_same_less": [pct(L[:, 0] > L[:, 1]), pct(L[:, 0] == L[:, 1]), pct(L[:, 0] < L[:, 1])], "fairs_pct_mean_less": pct(A < B),
         "pass_p10_p50_p90": [int(q_inv(L[:, 0], x)) for x in (.1, .5, .9)], "pass_max": int(L[:, 0].max()), "stopped_by_3_pct": pct(L[:, 0] <= 3)}
    if tries: o["longest_of_200"] = mean_band(D)
    if check: o["all_lines_follow_rule"] = ok
    return o, L


def main():
    out = {"field_check": field_result()}; o, L = scene(field(), 0, TRIES, check=True); out["main"] = o
    out["remake"] = {str(s): scene(field(seed=s), 101 + k)[0] for k, s in enumerate(REMAKE)}
    names = {**KINDS}; out["kinds"] = {k: scene(field(k))[0] for k in names}; out["kinds"]["hot50"] = scene(field("hot50"))[0]
    out["starters"] = {str(s): scene(field(), starters=s)[0] for s in (1, 6)}; write_json(out)
    H = ["pass", "pass_low", "pass_high", "pairs", "pairs_low", "pairs_high", "pass_minus_pairs", "diff_low", "diff_high", "runs_more_pct", "runs_same_pct", "runs_less_pct", "pass_to_most_wanted"]
    row = lambda z: [*z["pass"], *z["pairs"], *z["pass_minus_pairs"], *z["runs_pct_more_same_less"], z["pass_to_most_wanted"][0]]
    write_csv(RES / "settings.csv", ["changed", "value"] + H, [["main", "base"] + row(o)] + [[g, k] + row(z) for g in ("remake", "kinds", "starters") for k, z in out[g].items()])
    size = np.arange(51); hp = np.bincount(L[:, 0], minlength=51) / len(L) * 100; ht = np.bincount(L[:, 1], minlength=51) / len(L) * 100
    write_csv(DATA / "people_per_run.csv", ["people", "pass_runs_pct", "pairs_fairs_pct"], [[int(a), float(b), float(c)] for a, b, c in zip(size, hp, ht)])

    # ---- 図1：1回ごとの人数の分かれ方 ----
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True)
    for ax, h, c, nm, m in ((axes[0], ht, BLUE, "2人の組だけ", o["pairs"][0]), (axes[1], hp, PURPLE, "1つの品から渡していく", o["pass"][0])):
        ax.bar(size, h, width=.86, color=c, label=nm); ax.axvline(m, color=INK, lw=1.2, ls="--", label=f"平均 {r2(m)}人"); ax.legend(frameon=False, loc="upper right"); ax.set_ylabel("割合（%）")
    axes[1].set_xlabel("取りかえられた人（50人のうち）"); axes[0].set_title("渡していくほうは平均が多いが、すぐ止まる回もある"); fig.tight_layout()
    save(fig, "a3677_spread.png", SRC + "。上は1,000回の会、下は1つの会で20回ずつ。縦の目盛りは上下で違う")

    # ---- 図2：置き方で向きが変わる ----
    order = [("主な場", o)] + [(KINDS[k], out["kinds"][k]) for k in ("wants4", "people100", "vary1to5", "people30", "wants2", "hot40")] + [(KINDS["circles"], out["kinds"]["circles"]), ("人気の品に票の50%", out["kinds"]["hot50"]), (KINDS["hot60"], out["kinds"]["hot60"])]
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); y = np.arange(len(order)); b = np.array([z["pass_minus_pairs"] for _, z in order]); less = b[:, 0] < 0
    ax.barh(y, b[:, 0], height=.62, color=PURPLE, edgecolor=[BROWN if k else PURPLE for k in less], linewidth=[3 if k else 0 for k in less], xerr=err(b), ecolor=INK, capsize=3)
    ax.axvline(0, color=INK, lw=.8); ax.set_yticks(y); ax.set_yticklabels([k for k, _ in order]); ax.invert_yaxis(); ax.set_xlabel("渡していく − 2人の組だけ（人。0より左なら、渡していくほうが少ない）")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=PURPLE, label="平均で渡していくほうが多い"), Patch(facecolor=PURPLE, edgecolor=BROWN, lw=3, label="平均で渡していくほうが少ない")], frameon=False, loc="lower right", fontsize=9.5)
    ax.set_title("人気が大きく偏ると、渡していくほうが少なくなる"); save(fig, "a3677_settings.png", SRC + "。黒い線は幅")

    # ---- 図3：渡し方 ----
    fig, ax = plt.subplots(figsize=(8, 3.6)); T = [("2人の組だけ", o["pairs"], BLUE, None), ("でたらめに渡す", o["pass"], PURPLE, None), ("ほしい人がいちばん多く\n残る人へ渡す", o["pass_to_most_wanted"], "white", "///"), ("でたらめな渡し方200通りの\nうち、いちばん長い列", o["longest_of_200"], "white", "...")]
    for i, (nm, v, c, h) in enumerate(T):
        ax.barh(i, v[0], height=.6, color=c, edgecolor=BLUE if i == 0 else PURPLE, hatch=h, xerr=err(v), ecolor=INK, capsize=3); ax.text(v[2] + .7, i, f"{r2(v[0])}人", va="center")
    ax.set_yticks(range(4)); ax.set_yticklabels([t[0] for t in T]); ax.invert_yaxis(); ax.set_xlim(0, 42); ax.set_xlabel("取りかえられた人の平均（50人のうち）"); ax.set_title("同じ会でも、だれに渡すかで列の長さは大きく変わる"); save(fig, "a3677_ways.png", SRC + "。青は2人の組、紫は渡していく取りかえ。黒い線は幅", y=-.06)


if __name__ == "__main__":
    main()
