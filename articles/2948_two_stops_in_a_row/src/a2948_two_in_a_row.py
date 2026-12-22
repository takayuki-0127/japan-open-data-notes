"""2948 2回続けて中止なら取りやめとする決まりで、見込みの平均10人の講座が20回のうちに取りやめになる割合（開く人数の下限）"""
import json, time
from common import *
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

NO = 2948
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}、乱数の種 2937）"
REMADE = (293701, 293702, 293703)
ROUNDS = 20                      # 1つの講座が続く回数。40万回を2万講座に分ける
LIGHT_GRAY = "#e6e5e0"


def R(x, nd=4):
    """四捨五入。計算の細かいずれで5の手前に落ちないよう、先に小数9桁にそろえる"""
    return round_half_up(round(float(x), 9), nd)


def band(t, k=1):
    """（平均, 下, 上）を k 倍して四捨五入で並べる（割合は k=100 で％）"""
    return [R(k * z) for z in t]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for r in rows:
            f.write(",".join("" if r[k] is None else str(r[k]) for k in ks) + "\n")


def field():
    """共通の場の確かめの値との照らし合わせ"""
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(out):
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def run_formula(c, k, T=ROUNDS):
    """1回の中止の割合 c がどの回も同じで別々のとき、T 回のうちに k 回続けて中止になる割合。続いた数を1回ずつ追う"""
    p = np.zeros(k + 1); p[0] = 1
    for _ in range(T):
        q = np.zeros(k + 1); q[k] = p[k]; q[0] = p[:k].sum() * (1 - c); q[1:k + 1] += p[:k] * c; p = q
    return float(p[k])


def dropped_at(s, k):
    """k 回目の続けての中止が決まった回（1から数える）。取りやめにならなければ0"""
    r = s[:, k - 1:].copy()
    for j in range(1, k): r &= s[:, k - 1 - j:-j]
    return np.where(r.any(1), r.argmax(1) + k, 0)


def courses(M=MEAN, sp=SPREAD, same=False, seed=FIELD_SEED):
    F = make_field(M, sp, seed=seed)
    return np.random.default_rng([NO, 4]).poisson(np.repeat(F["rate"].reshape(-1, ROUNDS)[:, :1], ROUNDS, 1)) if same else F["apply"].reshape(-1, ROUNDS)


def one(M=MEAN, m=MINIMUM, k=2, sp=SPREAD, same=False, T=ROUNDS, seed=FIELD_SEED):
    s = courses(M, sp, same, seed)[:, :T] < m; w = dropped_at(s, k); q = w > 0; b = band(mean_band(q), 100)
    return {"mean": M, "minimum": m, "in_a_row": k, "rounds": T, "spread": sp, "same_rate_in_course": "同じ" if same else "回ごとに別", "dropped_pct": b[0], "dropped_lo": b[1], "dropped_hi": b[2],
            "formula_pct": None if same else R(100 * run_formula(exact_stop(m, M, sp), k, T)), "stop_pct": R(100 * s.mean()), "drop_round_median": int(q_inv(w[q], .5)) if q.any() else None}


def main():
    t0 = time.time(); out = {"field_check": field()}
    s = courses() < MINIMUM; w = dropped_at(s, 2); q = w > 0; c = exact_stop(); r = one()
    stops = s.sum(1); by_round = [{"round": t, **{f"counted_{k}_pct": R(100 * ((dropped_at(s, k) > 0) & (dropped_at(s, k) <= t)).mean()) for k in (2, 3, 4)}, **{f"formula_{k}_pct": R(100 * run_formula(c, k, t)) for k in (2, 3, 4)}} for t in range(2, ROUNDS + 1)]
    write_csv(RES / "by_round.csv", by_round)
    out["main"] = {**r, "drop_round_q10": int(q_inv(w[q], .1)), "drop_round_q90": int(q_inv(w[q], .9)), "stops_in_20_mean": band(mean_band(stops)), "stops_in_20_q10_q90": [int(z) for z in q_inv(stops, [.1, .9])],
                   "stops_mean_dropped": R(stops[q].mean()), "stops_mean_kept": R(stops[~q].mean()), "both_of_two_formula_pct": R(100 * c * c), "pairs": ROUNDS - 1, "sum_of_pairs_pct": R(100 * 19 * c * c), "stop_formula_pct": R(100 * c),
                   "people_mean_before_drop": None}
    # 中止の回数ごとに、2回続いた所がある講座の割合
    bs = [{"stops": k, "courses": int((stops == k).sum()), "dropped_pct": R(100 * q[stops == k].mean())} for k in range(0, 13)]; write_csv(RES / "by_stops.csv", bs); out["by_stops"] = bs
    # 取りやめが決まったときまでに見えている申し込みの平均（取りやめの講座だけ）
    n = courses(); seen = np.array([n[i, :w[i]].mean() for i in np.flatnonzero(q)]); out["main"]["people_mean_before_drop"] = band(mean_band(seen))
    # 素朴に1回ずつ数える作りとの照らし
    z = 0
    for v in n[:2000]:
        run = 0
        for x in v:
            run = run + 1 if x < MINIMUM else 0
            if run == 2: z += 1; break
    out["plain_trace_2000_courses"] = {"plain": z, "here": int(q[:2000].sum()), "equal": z == int(q[:2000].sum())}; assert z == int(q[:2000].sum())
    var = [r] + [one(**k) for k in [dict(k=3), dict(k=4)] + [dict(m=m) for m in (5, 6, 7, 9, 10)] + [dict(M=M) for M in (6, 8, 12, 15)] + [dict(T=10), dict(sp=.1), dict(sp=.5), dict(same=True), dict(same=True, k=3), dict(same=True, k=4)]]
    write_csv(RES / "variants.csv", var); out["variants"] = var
    rem = [{"seed": sd, **{k: v for k, v in one(seed=sd).items() if k.startswith(("dropped", "stop_pct"))}} for sd in REMADE]; write_csv(RES / "remade_fields.csv", rem); out["remade_fields"] = rem
    write_csv(DATA / "first_courses.csv", [{"course": i + 1, "round": t + 1, "apply": int(n[i, t]), "stopped": int(s[i, t]), "dropped_at": int(w[i])} for i in range(12) for t in range(ROUNDS)])
    dump(out)

    # 図1：はじめの12講座の20回（どこで取りやめと分かるか）
    fig, ax = plt.subplots(figsize=(9.6, 5))
    for i in range(12):
        for t in range(ROUNDS):
            after = w[i] and t + 1 > w[i]; ax.add_patch(plt.Rectangle((t + .54, i - .4), .92, .8, color=LIGHT_GRAY if after else ORANGE if s[i, t] else BLUE)); ax.text(t + 1, i, str(n[i, t]), ha="center", va="center", fontsize=8.5, color=GRAY if after else INK if s[i, t] else "white")
        if w[i]: ax.add_patch(plt.Rectangle((w[i] - 1.5, i - .44), 2, .88, fill=False, ec=INK, lw=1.8)); ax.text(20.75, i, f"{w[i]}回目で取りやめ", va="center", fontsize=9)
        else: ax.text(20.75, i, "続く", va="center", fontsize=9)
    ax.set_xlim(.4, 24.6); ax.set_ylim(11.6, -.6); ax.set_xticks(range(1, 21)); ax.set_yticks(range(12)); ax.set_yticklabels([f"講座{i + 1}" for i in range(12)], fontsize=9); ax.set_xlabel("何回目か（中の数字は締めの日の申し込みの数）", x=.42); ax.tick_params(length=0)
    for z in ("left", "bottom"): ax.spines[z].set_visible(False)
    ax.legend(handles=[Patch(color=BLUE, label="開いた回"), Patch(color=ORANGE, label="中止になった回"), Patch(color=LIGHT_GRAY, label="取りやめのあとの回"), Patch(fc="none", ec=INK, lw=1.8, label="はじめて2回続いた所")], frameon=False, fontsize=9, ncol=4, loc="lower center", bbox_to_anchor=(.42, 1.0)); ax.set_title("取りやめは、2回目の続けての中止が決まった締めの日に分かる", pad=32, x=.46)
    save(fig, f"a{NO}_first_courses.png", SRC + "。2万講座のうち、はじめの12講座")

    # 図2：何回目までに取りやめになるか
    fig, ax = plt.subplots(figsize=(8.4, 4.5)); x = [b["round"] for b in by_round]
    for k, col, mk in ((2, BLUE, "o"), (3, ORANGE, "s"), (4, GRAY, "^")):
        y = [b[f"counted_{k}_pct"] for b in by_round]; ax.plot(x, y, "-", marker=mk, ms=4.5, color=col, label=f"{k}回続けて中止なら取りやめ"); ax.text(20.3, y[-1], f"{R(y[-1], 1):.1f}%", va="center", fontsize=10.5)
    ax.set_xlim(1, 22.3); ax.set_ylim(0, 100); ax.set_xticks([2, 5, 8, 10, 15, 20]); ax.set_xticklabels([f"{k}回目" for k in (2, 5, 8, 10, 15, 20)]); ax.set_ylabel("それまでに取りやめになった講座（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("回を重ねるほど、取りやめの講座は増える（見込みの平均10人、下限8人）", fontsize=12.5)
    save(fig, f"a{NO}_by_round.png", SRC)

    # 図3：平均と下限を変える
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), sharey=True, gridspec_kw={"wspace": .08}); base = [v for v in var if v["in_a_row"] == 2 and v["rounds"] == 20 and v["spread"] == SPREAD and v["same_rate_in_course"] != "同じ"]
    for ax, key, other, val, t in ((axes[0], "mean", "minimum", 8, "見込みの平均を変える（下限8人）"), (axes[1], "minimum", "mean", 10, "下限を変える（見込みの平均10人）")):
        v = sorted((b for b in base if b[other] == val), key=lambda b: b[key]); y = np.array([b["dropped_pct"] for b in v]); x = np.arange(len(v)); ax.bar(x, y, color=ORANGE, width=.62, label="20回のうちに取りやめになった講座"); ax.bar(x, 100 - y, bottom=y, color=BLUE, width=.62, label="20回続いた講座"); ax.plot(x, [b["formula_pct"] for b in v], "o", color=INK, ms=5, label="取りやめの割合の式の値")
        for i, z in enumerate(y): ax.text(i, z - 3, f"{R(z, 1):.1f}%" if z < 99.95 else f"{R(z, 2):.2f}%", ha="center", va="top", fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels([f"{b[key]:g}人" for b in v]); ax.set_title(t, fontsize=12, pad=8); ax.set_ylim(0, 103)
    axes[0].set_ylabel("講座の割合（%）"); h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=9.5, ncol=3, loc="lower center", bbox_to_anchor=(.5, .98))
    save(fig, f"a{NO}_mean_and_minimum.png", SRC + "。2回続けて中止なら取りやめ")
    print("秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
