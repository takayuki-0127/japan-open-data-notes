"""2869 ヒントを使って解いた組を「解けた」に入れるかどうかで、8つの謎の解ける割合は何ポイント違うのか？

共通の場（場の種2865）。10分でヒントを1つ、1組3つまで。足した乱数はない。
"""
import csv
import json
from common import *

R6 = lambda v: [round_half_up(x, 6) for x in v]
PC = lambda x: R6(100 * z for z in mean_band(per_run(x)))                       # 割合（%）と幅
MB = lambda x: R6(mean_band(per_run(x)))                                        # 平均と幅
DF = lambda a, b: R6(100 * z for z in mean_band(per_run(a) - per_run(b)))       # 割合の差（ポイント）と幅
DM = lambda a, b: R6(mean_band(per_run(a) - per_run(b)))                        # 平均の差と幅
REMAKE = (286501, 286502, 286503, 286504, 286505)                               # 場を作り直す種（5通り）


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); ks = list(rows[0]); w.writerow(ks)
        for r in rows:
            w.writerow([f"{r[k]:.6f}" if isinstance(r[k], float) else r[k] for k in ks])


def fmt(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def check_field():
    got = field_check()
    assert got == FIELD_EXPECTED, got
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def finish(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

SRC = "出典：作成者が置いた架空のデータ（記事2869）。1,000組×500回、謎8つ・平均6分・9割・60分、10分でヒント（3つまで）"


def count(F, at=HINT_AT, p=P, cap=HINT_CAP):
    T, S, H = own_time(F), can_solve(F, N, p), hint_time(F)
    b = play(T, S, H, at, cap); ok = b["end"] <= LIMIT; own = ok & ~b["hinted"]
    return T, S, b, ok, own


def summary(b, ok, own):
    start = np.concatenate([np.zeros((len(ok), 1)), b["end"][:, :-1]], axis=1) < LIMIT      # 時間内に取りかかった謎
    n = per_run(start).sum(axis=1); r = [per_run(x).sum(axis=1) / n for x in (ok, own)]
    pc = lambda v: R6(100 * z for z in mean_band(v))
    return {"with_hinted": PC(ok.mean(1)), "own_only": PC(own.mean(1)), "diff": DF(ok.mean(1), own.mean(1)),
            "started_with_hinted": pc(r[0]), "started_own_only": pc(r[1]), "started_diff": pc(r[0] - r[1]),
            "all8_with_hinted": PC(ok.all(1)), "all8_own_only": PC(own.all(1)), "all8_diff": DF(ok.all(1), own.all(1))}


def main():
    out = {"field_check": check_field()}
    F = make_field(); T, S, b, ok, own = count(F)
    m = summary(b, ok, own); out["main"] = m
    d1, d8 = per_run(ok.mean(1)) - per_run(own.mean(1)), per_run(ok.all(1)) - per_run(own.all(1))
    out["all8_diff_over_diff"] = R6(ratio_band(d8, d1))
    out["one_run_10_90"] = {k: R6([q_inv(100 * v, .1), q_inv(100 * v, .9)]) for k, v in (("diff", d1), ("all8_diff", d8))}
    plain = play(T, S)["end"] <= LIMIT                                        # ヒントを出さない催し
    out["no_hint_event"] = {"solved": PC(plain.mean(1)), "own_only_minus_no_hint": DF(own.mean(1), plain.mean(1)), "all8": PC(plain.all(1)),
                            "all8_own_only_minus_no_hint": DF(own.all(1), plain.all(1))}
    h = ok & b["hinted"]                                                      # ヒントで解いた謎の中身：待っていれば自力で解けた謎か
    out["hinted_solved"] = {"count": int(h.sum()), "self_solvable_pct": R6([100 * (h & S).sum() / h.sum()])[0],
                            "teams_with_any_hinted_pct": PC(h.any(1))}
    rows = [{"puzzle": i + 1, "with_hinted_pct": 100 * float(ok[:, i].mean()), "own_only_pct": 100 * float(own[:, i].mean()),
             "diff_points": 100 * float(h[:, i].mean()), "no_hint_event_pct": 100 * float(plain[:, i].mean())} for i in range(N)]
    out["by_puzzle"] = [{k: R6([v])[0] if isinstance(v, float) else v for k, v in r.items()} for r in rows]; wcsv(RES / "by_puzzle.csv", rows)
    wcsv(DATA / "runs_counts.csv", [{"run": i + 1, "solved_with_hinted": int(x), "solved_own_only": int(y), "all8_with_hinted": int(z), "all8_own_only": int(w), "solved_no_hint_event": int(v)}
         for i, (x, y, z, w, v) in enumerate(zip(*[np.rint(per_run(q) * TEAMS) for q in (ok.sum(1), own.sum(1), ok.all(1), own.all(1), plain.sum(1))]))])
    del T, S, b, ok, own, plain, h
    out["variants"] = {}
    for name, kw in (("5分で出す", dict(at=5.)), ("15分で出す", dict(at=15.)), ("割合8割", dict(p=.8)), ("上限なし", dict(cap=None))):
        out["variants"][name] = summary(*count(F, **kw)[2:])
    del F
    out["remake"] = {}
    for sd in REMAKE:
        G = make_field(sd); s = summary(*count(G)[2:]); del G
        out["remake"][str(sd)] = {k: s[k] for k in ("with_hinted", "own_only", "diff", "all8_with_hinted", "all8_own_only", "all8_diff")}
    wcsv(RES / "variants.csv", [{"case": c, **{f"{k}_{e}": x for k, v in s.items() for e, x in zip(("mean", "low", "high"), v)}}
                                for c, s in [("基本", m), *out["variants"].items()]])
    finish("a2869_main.json", out)

    # 図1：1つずつの割合と、8つ全部の割合
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(2)
    A, B = [m["with_hinted"][0], m["all8_with_hinted"][0]], [m["own_only"][0], m["all8_own_only"][0]]
    ax.bar(x - .2, A, .38, color=BLUE, label="ヒントで解いた謎も入れる"); ax.bar(x + .2, B, .38, color=ORANGE, label="自力で解いた謎だけ")
    for i in x:
        ax.text(i - .2, A[i] + 1.2, fmt(A[i]) + "%", ha="center", fontsize=10); ax.text(i + .2, B[i] + 1.2, fmt(B[i]) + "%", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels([f"解けた謎の割合\n差 {fmt(m['diff'][0])}ポイント", f"8つ全部を解けた組の割合\n差 {fmt(m['all8_diff'][0])}ポイント"])
    ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    ax.set_title("1つずつの差は、8つ全部で見ると大きく開く"); save(fig, "a2869_one_vs_all.png", SRC)

    # 図2：何番目の謎か
    fig, ax = plt.subplots(figsize=(8, 4.4)); x = np.arange(1, N + 1); bp = out["by_puzzle"]
    for k, c, mk, l in (("with_hinted_pct", BLUE, "o", "ヒントで解いた謎も入れる"), ("own_only_pct", ORANGE, "s", "自力で解いた謎だけ"), ("no_hint_event_pct", GRAY, "^", "ヒントを出さない催し")):
        y = [r[k] for r in bp]; ax.plot(x, y, marker=mk, color=c, label=l); ax.text(8.12, y[-1], fmt(y[-1]) + "%", va="center", fontsize=9, color=INK)
    ax.set_xlim(.7, 8.9); ax.set_ylim(0, 105); ax.set_xticks(x); ax.set_xlabel("何番目の謎か"); ax.set_ylabel("時間内に解けた組の割合（%）"); ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.set_title("「ヒントの分を数えない」と「ヒントを出さない」は別の数"); save(fig, "a2869_by_puzzle.png", SRC)

    # 図3：決まりを変える
    fig, ax = plt.subplots(figsize=(8, 4.4)); vs = [("基本\n（10分・上限3）", m)] + [(k, v) for k, v in out["variants"].items()]; x = np.arange(len(vs))
    for o, k, c, l in ((-.2, "diff", LIGHT, "解けた謎の割合の差"), (.2, "all8_diff", BLUE, "8つ全部を解けた組の割合の差")):
        y = [v[k][0] for _, v in vs]; ax.bar(x + o, y, .38, color=c, label=l)
        for i in x: ax.text(i + o, y[i] + 1, fmt(y[i]), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([k for k, _ in vs]); ax.set_ylim(0, 80); ax.set_ylabel("入れる・入れないの差（ポイント）"); ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("差の大きさは、ヒントを出す時刻で大きく変わる"); save(fig, "a2869_variants.png", SRC)


if __name__ == "__main__":
    main()
