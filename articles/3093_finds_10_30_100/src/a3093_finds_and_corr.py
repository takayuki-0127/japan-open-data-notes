"""3093 1か所で出た数が10・30・100個のとき、型の割合だけで並べた順と本当の古い順との相関はいくつずつなのか（出土品の並べ方）

共通の場（場の種3093）の30か所を、出た数を変えて並べ直し、本当の順との相関とずれを数える。
場面で足す乱数は、でたらめに並べた場合だけ（種の並び[3093, 5]）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, peaks, type_share, draw_types, arrange, turn, to_place, rank_corr, mean_band, q_inv, rounded, round_half_up,
                    field_check, save, FIELD_EXPECTED, FIELD_SEED, RUNS, SITES, FINDS, LENGTHS, DATA, RES, BLUE, GRAY, INK)

SRC = "出典：作成者が置いた架空のデータ（記事3093）。"
REMAKE = (309301, 309302, 309303, 309304, 309305)      # 場を作り直すときの種
MANY = (5, 10, 20, 30, 50, 100, 200, 300)
WEIGHT = np.array([1, 3, 1, 3, 1, 3, 1, 3.])           # 型の出やすさが3倍違う置き方


def band(v):
    """回ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(float(v), 9), nd):.{nd}f}"


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3093）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def shift(pos):
    """並べた番と本当の番の差の大きさ［回×場所］"""
    return np.abs(pos - np.arange(1, pos.shape[1] + 1))


def measure(pos):
    c = rank_corr(pos)
    return {"corr": band(c), "corr_q10": float(q_inv(c, .1)), "corr_q90": float(q_inv(c, .9)), "shift": band(shift(pos).mean(1)),
            "runs_corr_090_or_more_pct": [min(100., max(0., v)) for v in band(100. * (c >= .9))]}


def equal_axis(X):
    """別の並べ方：場所ごとの割合から型ごとの平均を引き、いちばん大きい違いの軸を1本（出た数による重みなし）"""
    P = X / X.sum(2, keepdims=True); S = P - P.mean(1, keepdims=True)
    v = np.linalg.eigh(np.einsum("rik,ril->rkl", S, S))[1][:, :, -1]
    return np.einsum("rik,rk->ri", S, v)


def main():
    out = {"field_check": check_field()}
    F = make_field(); t = F["t"]; pos, by = {}, []
    for L in LENGTHS:
        p = type_share(t, length=L)
        for n in MANY:
            q = arrange(F, draw_types(F, p, n)); by.append({"length": int(L), "finds": n, **measure(q)})
            if L == 40 and n in FINDS:
                pos[n] = q
        out[f"no_noise_corr_length{int(L)}"] = float(rank_corr(arrange(F, p)).mean())
    out["by_length_and_finds"] = by
    out["main"] = {str(n): next(r for r in by if r["length"] == 40 and r["finds"] == n) for n in FINDS}
    out["main_diff"] = {"corr_30_minus_10": band(rank_corr(pos[30]) - rank_corr(pos[10])), "corr_100_minus_30": band(rank_corr(pos[100]) - rank_corr(pos[30])),
                        "shift_10_minus_30": band((shift(pos[10]) - shift(pos[30])).mean(1)), "shift_30_minus_100": band((shift(pos[30]) - shift(pos[100])).mean(1))}
    z = turn(np.argsort(np.random.default_rng([FIELD_SEED, 5]).random((RUNS, SITES)), 1) + 1)
    out["random_order"] = measure(z)

    ways = []
    def add(name, f):
        ways.append({"way": name, **{f"corr_{n}": band(rank_corr(f(n))) for n in FINDS}})
    p = type_share(t)
    add("主な場", lambda n: pos[n])
    for nm, c0 in (("型の山を−20〜120年に置く", peaks(8, -20, 120)), ("型の山を10〜90年に置く", peaks(8, 10, 90))):
        add(nm, lambda n: arrange(F, draw_types(F, type_share(t, c0), n)))
    add("型の出やすさが3倍違う", lambda n: arrange(F, draw_types(F, type_share(t, weight=WEIGHT), n)))
    add("重みなしの並べ方", lambda n: turn(to_place(equal_axis(draw_types(F, p, n)), F["key"])))
    def known(n):
        X = draw_types(F, p, n); return turn(to_place((X * peaks()).sum(2) / X.sum(2), F["key"]))
    add("型の山の年を知っている並べ方", known)
    out["other_ways"] = ways

    out["remake"] = []
    for sd in REMAKE:
        G = make_field(sd); g = type_share(G["t"]); r = {"seed": sd}
        for n in FINDS:
            q = arrange(G, draw_types(G, g, n)); r[f"corr_{n}"] = float(rank_corr(q).mean()); r[f"shift_{n}"] = float(shift(q).mean())
        out["remake"].append(r)
    out["remake_range"] = {k: [min(r[k] for r in out["remake"]), max(r[k] for r in out["remake"])] for k in out["remake"][0] if k != "seed"}

    (RES / "a3093_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    write_csv(RES / "by_length_and_finds.csv", [{"length": r["length"], "finds": r["finds"], **flat("corr", r["corr"]), "corr_q10": r["corr_q10"], "corr_q90": r["corr_q90"],
                                                 **flat("shift", r["shift"]), **flat("over090_pct", r["runs_corr_090_or_more_pct"])} for r in by])
    write_csv(RES / "other_ways.csv", [{"way": w["way"], **{k: v for n in FINDS for k, v in flat(f"corr_{n}", w[f"corr_{n}"]).items()}} for w in ways])
    write_csv(DATA / "run1_places.csv", [{"true_no": i + 1, "true_year": float(t[0, i]), **{f"place_{n}": int(pos[n][0, i]) for n in FINDS}} for i in range(SITES)])
    c = {n: rank_corr(pos[n]) for n in FINDS}
    write_csv(DATA / "corr_by_run.csv", [{"run": r + 1, **{f"corr_{n}": float(c[n][r]) for n in FINDS}} for r in range(RUNS)])

    # 図1：相関とずれ
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4)); M = [out["main"][str(n)] for n in FINDS]; x = np.arange(3)
    ax = axes[0]
    ax.axhline(out["random_order"]["corr"][0], color=GRAY, lw=1.6, label="でたらめに並べたとき（" + num(out["random_order"]["corr"][0]) + "）")
    ax.bar(x, [m["corr"][0] for m in M], color=BLUE, width=.55, label="型の割合で並べた相関の平均")
    for i, m in enumerate(M):
        ax.plot([i, i], [m["corr_q10"], m["corr_q90"]], color=INK, lw=1.4, label="1回ごとの振れ（10%点〜90%点）" if i == 0 else None)
        ax.text(i, m["corr_q90"] + .02, num(m["corr"][0], 4), ha="center", fontsize=10)
    ax.set_ylim(0, 1.42); ax.set_yticks(np.arange(0, 1.01, .2)); ax.set_ylabel("本当の順との相関"); ax.set_title("相関"); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax = axes[1]; ax.bar(x, [m["shift"][0] for m in M], color=BLUE, width=.55)
    for i, m in enumerate(M):
        ax.plot([i, i], m["shift"][1:], color=INK, lw=1.4, label="平均の95%の幅" if i == 0 else None); ax.text(i, m["shift"][2] + .08, num(m["shift"][0], 2) + "番", ha="center", fontsize=10)
    ax.set_ylim(0, 5); ax.set_ylabel("1か所あたりのずれ（番）"); ax.set_title("並べた番と本当の番の差"); ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels([f"{n}個" for n in FINDS]); ax.set_xlabel("1か所で出た数")
    fig.suptitle("相関が0.97でも、1か所あたり1.5番ほどずれている", y=.97); fig.tight_layout()
    save(fig, "a3093_corr_and_shift.png", SRC + "30か所、型のはやる長さ40年、5,000回の平均")

    # 図2：型のはやる長さ
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for L, ls, mk in ((18, "-", "o"), (40, "--", "s"), (60, ":", "^")):
        r = [r for r in by if r["length"] == L]
        ax.plot([a["finds"] for a in r], [a["corr"][0] for a in r], ls=ls, marker=mk, color=BLUE, label=f"型のはやる長さ {L}年")
    ax.axhline(out["random_order"]["corr"][0], color=GRAY, lw=1.6, label="でたらめに並べたとき")
    ax.set_xscale("log"); ax.set_xticks(MANY); ax.set_xticklabels(MANY); ax.minorticks_off(); ax.set_xlim(4.5, 340); ax.set_ylim(0, 1.06)
    ax.set_xlabel("1か所で出た数（個。対数の目盛り）"); ax.set_ylabel("本当の順との相関（平均）"); ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1, .14))
    ax.set_title("同じ出た数でも、型のはやる長さで相関は大きく違う")
    save(fig, "a3093_by_length.png", SRC + "30か所、5,000回の平均")

    # 図3：1回目の並び
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.1), sharey=True)
    for ax, n in zip(axes, FINDS):
        ax.plot([1, 30], [1, 30], color=GRAY, lw=1.6, label="本当の順のとおり"); ax.plot(np.arange(1, 31), pos[n][0], "o", ms=5, color=BLUE, label="並べた番")
        ax.set_title(f"{n}個（相関{num(c[n][0], 2)}）", fontsize=12); ax.set_xlabel("本当の番（1がいちばん古い）"); ax.set_xticks([1, 10, 20, 30]); ax.set_yticks([1, 10, 20, 30])
    axes[0].set_ylabel("並べた番"); axes[0].legend(frameon=False, fontsize=8.5, loc="upper left"); axes[0].set_ylim(0, 36)
    fig.suptitle("1回目の30か所の並び。出た数が増えると線に寄るが、小さな前後は残る", y=.97); fig.tight_layout()
    save(fig, "a3093_run1_places.png", SRC + "5,000回のうちの1回目")


if __name__ == "__main__":
    main()
