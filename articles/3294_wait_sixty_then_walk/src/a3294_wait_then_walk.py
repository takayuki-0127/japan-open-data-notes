"""3294 2人のうち片方が、はじめの60歩だけ待ってから順に回り始めると、はじめから2人とも回るのにくらべて、平均の歩数は何歩延びるのか、縮むのか？（はぐれた相手探し）

共通の場（場の種3285）の会場で、2人とも順に回る。2人目だけが、はじめの何歩かを待ってから回り始める。
始めの位置と向きの全部の組を並べて歩数を数え、待つ歩数・2人の回る道・見える距離・会場の広さを変える。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_hall, tracks_route, tracks_wait, all_pairs, mean_steps, slow_mean, mean_band, pair_left, hop, make_starts,
                    field_check, rounded, FIELD_EXPECTED, RES, DATA, save, BLUE, LIGHT, INK)

SRC = "出典：作成者が置いた架空の会場（乱数の種 3285）"
REMAKES = (328501, 328502, 328503, 328504, 328505)
T = 800
H = make_hall(); RT = tracks_route(H, T)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def ring(side=10):
    """1周して始めのマスへ戻る道（左の列を下りに使う）"""
    p = [0] + [side * r + c for r in range(side) for c in (range(1, side) if r % 2 == 0 else range(side - 1, 0, -1))]
    return np.array(p + [side * r for r in range(side - 1, 0, -1)])


def tracks_ring(delay=0):
    p = ring(); at = np.empty(100, int); at[p] = np.arange(100); t = np.maximum(np.arange(T + 1) - delay, 0)
    return np.stack([p[(at[:, None] + t) % 100], p[(at[:, None] - t) % 100]], 1).reshape(-1, T + 1)


def other_path(A, B):
    """会えない組が残りうる道。会えない割合（%）と、会えた組だけの平均。全部の組の平均は出さない"""
    z = all_pairs(H, A, B); f = z["first"][z["use"]]
    return {"never_pct": float(100 * (f < 0).mean()), "met_mean": float(f[f >= 0].mean())}


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    z0 = all_pairs(H, RT, RT); f0, use, m0 = z0["first"], z0["use"], mean_steps(z0["left"])
    # 待つ歩数 0〜198 の全部（同じ道の2人は200歩までに全部会う）
    A = RT[:, :201]; sweep = []
    for d in range(199):
        z = all_pairs(H, A, tracks_route(H, 200, delay=d)); assert z["left"][-1] == 0
        q = (z["first"] - f0)[use]; m = mean_steps(z["left"])
        sweep.append({"wait": d, "steps": m, "longer_by": m - m0, "slow": slow_mean(z["left"]), "longest": int(z["first"].max()),
                      "shorter_pct": float(100 * (q < 0).mean()), "same_pct": float(100 * (q == 0).mean()), "longer_pct": float(100 * (q > 0).mean()),
                      "most_longer": int(q.max()), "most_shorter": int(-q.min()), "most_longer_pct": float(100 * (q == q.max()).mean())})
        if d == 60:
            f60, d60, L60 = z["first"], q, z["left"]
    write(DATA / "by_wait.csv", sweep)
    ext = np.array([r["longer_by"] for r in sweep]); keep = mean_steps(all_pairs(H, RT, tracks_wait(H, T))["left"])
    out["main"] = dict(sweep[60], both_from_start=m0, slow_from_start=sweep[0]["slow"], longest_from_start=sweep[0]["longest"],
                       median=[int(np.argmax(x <= .5)) for x in (z0["left"], L60)])
    out["sweep"] = {"smallest_after_0": float(ext[1:].min()), "always_rising": bool((np.diff(ext) > 0).all()), "rises": int((np.diff(ext) > 0).sum()), "smallest_rise": float(np.diff(ext).min())}
    out["keep_waiting"] = {"steps": keep, "longer_by": keep - m0}
    out["by_wait"] = [sweep[d] for d in (0, 10, 20, 40, 60, 80, 100, 198)]; write(RES / "by_wait.csv", out["by_wait"])
    B = tracks_route(H, T, delay=60); both = mean_steps(all_pairs(H, B, B)["left"]); out["both_wait_60"] = {"steps": both, "longer_by": both - m0}

    # 始めの2人の間が遠い・近いで分ける
    D = H["dist"].repeat(2, 0).repeat(2, 1); rows = []
    for lo, hi in ((1, 3), (4, 6), (7, 9), (10, 18)):
        k = use & (D >= lo) & (D <= hi); rows.append({"from": lo, "to": hi, "start": float(f0[k].mean()), "wait60": float(f60[k].mean()), "longer_by": float((f60 - f0)[k].mean())})
    out["by_distance"] = rows; write(RES / "by_distance.csv", rows)
    # 2人の始めの向き（道の番号の前向き・後ろ向き）
    w = np.arange(200) % 2; same = w[:, None] == w
    out["same_way"] = {n: {"start": float(f0[k & use].mean()), "wait60": float(f60[k & use].mean())} for n, k in (("same", same), ("opposite", ~same))}

    # 2人の回る道が違う、輪の道
    C = H["path"] // 10 + 10 * (H["path"] % 10); rows = []
    for n, a, b0, b60 in (("横に折り返す道と縦に折り返す道", RT, tracks_route(H, T, C), tracks_route(H, T, C, 60)), ("輪の道", tracks_ring(), tracks_ring(), tracks_ring(60))):
        p, q = other_path(a, b0), other_path(a, b60)
        rows.append({"path": n, "never_pct": p["never_pct"], "never_wait60_pct": q["never_pct"], "met_mean": p["met_mean"], "met_wait60_mean": q["met_mean"]})
    out["other_path"] = rows; write(RES / "other_path.csv", rows)

    # 2人ともでたらめに歩く（2人目だけ60歩待つ）
    P = np.where(np.eye(100, dtype=bool), 0, 1 / 9900); tot = 0.0
    for _ in range(60):
        tot += P.sum(); P = hop(H, P); P[np.arange(100), np.arange(100)] = 0
    x = tot + P.sum() * mean_steps(pair_left(H, start=P / P.sum())); r = mean_steps(pair_left(H)); out["random"] = {"start": r, "wait60": float(x), "longer_by": float(x - r)}
    rows = []
    for s in (1, 2):
        p = mean_steps(all_pairs(H, RT, RT, s)["left"]), mean_steps(all_pairs(H, RT, B, s)["left"]); rows.append({"case": f"見える距離{s}マス", "wait": 60, "start": p[0], "waited": p[1], "longer_by": p[1] - p[0]})
    h = make_hall(20); a = tracks_route(h, 1700); p0 = mean_steps(all_pairs(h, a, a)["left"])
    for d in (60, 240):
        p = mean_steps(all_pairs(h, a, tracks_route(h, 1700, delay=d))["left"]); rows.append({"case": "会場20×20", "wait": d, "start": p0, "waited": p, "longer_by": p - p0})
    out["other_field"] = rows; write(RES / "other_field.csv", rows)

    def walked(sd):
        a, b, way = make_starts(sd); return (f60 - f0)[2 * a + 1 - way[:, 0], 2 * b + 1 - way[:, 1]]
    out["walked"] = mean_band(walked(3285)); out["remake"] = [{"seed": s, "longer_by": float(walked(s).mean())} for s in REMAKES]
    write(RES / "remake.csv", out["remake"])
    v, c = np.unique(d60, return_counts=True); write(DATA / "pair_change.csv", [{"change": int(i), "pairs_pct": float(100 * j / len(d60))} for i, j in zip(v, c)])
    json.dump(out, open(RES / "a3294_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    # 図
    fig, ax = plt.subplots(figsize=(8, 4.6)); ax.plot(range(199), ext, color=INK, lw=2, label="2人目が待ってから回る")
    ax.axhline(keep - m0, color=INK, ls="--", lw=1.2, label=f"2人目が待ち続ける（{keep - m0:.4f}歩）"); ax.axhline(0, color=INK, ls=":", lw=1.2, label="はじめから2人とも回る（差0）")
    ax.plot([60], [ext[60]], "o", color=INK); ax.annotate(f"60歩待つ {ext[60]:.4f}歩", (60, ext[60]), (68, 8.6), fontsize=10)
    ax.set(xlabel="2人目が待つ歩数", ylabel="平均の歩数の延び", xlim=(0, 200), ylim=(-1, 21)); ax.legend(frameon=False, loc="upper left", fontsize=9.5, ncols=1)
    ax.set_title("2人が同じ道を回るなら、待つほど延びる"); save(fig, "a3294_by_wait.png", SRC + "。全部の組を並べた値")

    fig, ax = plt.subplots(figsize=(8, 4.6)); bins = np.arange(-100, 31, 5) + .5; h_ = np.histogram(d60[d60 != 0], bins=bins)[0] * 100 / len(d60)
    ax.bar(bins[:-1] + 2.5, h_, 4.6, color="white", edgecolor=INK, lw=1.1); ax.axvline(0, color=INK, ls=":", lw=1.4)
    s = out["main"]; ax.text(-98, 32, f"縮む {s['shorter_pct']:.4f}%\n（最大{s['most_shorter']}歩）", fontsize=10.5, va="top"); ax.text(2, 32, f"延びる\n{s['longer_pct']:.4f}%\n（最大{s['most_longer']}歩）", fontsize=10.5, va="top")
    ax.set(xlabel="60歩待つと変わる歩数（5歩ずつ。変わらない組は除く）", ylabel="組の割合（%）", ylim=(0, 62), xlim=(-101, 32))
    ax.set_title("縮む組もあるが、延びる組の方が多い"); save(fig, "a3294_pair_change.png", SRC + "。全部の組を並べた値")

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6)); o = out["other_path"]; lab = ["横と縦に\n折り返す道", "輪の道"]
    for i, r_ in enumerate(o):
        for j, k in enumerate(("never_pct", "never_wait60_pct")):
            axes[0].bar(i + (j - .5) * .38, r_[k], .34, color=LIGHT, edgecolor=INK, lw=.9, hatch=("..", "//")[j], label=("はじめから回る", "60歩待ってから回る")[j] if i == 0 else None); axes[0].text(i + (j - .5) * .38, r_[k] + 1, f"{r_[k]:.2f}%", ha="center", fontsize=9.5)
        for j, k in enumerate(("met_mean", "met_wait60_mean")):
            axes[1].bar(i + (j - .5) * .38, r_[k], .34, color=("white" if j else BLUE), edgecolor=BLUE, lw=1.4, hatch="///" if j else None, label=("はじめから回る", "60歩待ってから回る")[j] if i == 0 else None); axes[1].text(i + (j - .5) * .38, r_[k] + 1, f"{r_[k]:.2f}歩", ha="center", fontsize=9.5)
    for ax, t, y, top in zip(axes, ("いつまでも会えない組", "会えた組だけの平均の歩数"), ("組の割合（%）", "歩数"), (70, 82)):
        ax.set_xticks((0, 1), lab); ax.set(ylabel=y, ylim=(0, top)); ax.set_title(t, fontsize=12); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle("2人の道が違うか輪の道なら、待つと会えない組が減る", y=1.02); save(fig, "a3294_other_path.png", SRC + "。全部の組を並べた値")


if __name__ == "__main__":
    main()
