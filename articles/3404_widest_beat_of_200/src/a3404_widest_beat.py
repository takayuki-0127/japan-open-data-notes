"""3404 12人が全員の平均に合わせる200拍のうち、いちばん差が開いた1拍は、200拍の差の平均の何倍なのか？（合奏のそろい）

共通の場（場の種3393）を使う。101〜300拍の200拍から、差のいちばん大きい1拍を回ごとに取り出す。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_noise, play, width, mean_band, ratio_band, q_inv, field_check, rounded, FIELD_EXPECTED,
                    FIRST, RUNS, RES, DATA, save, BLUE, INK)

SRC = "出典：作成者が置いた架空の合奏（乱数の種 3393）"
REMAKES = (339301, 339302, 339303, 339304, 339305)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow([f"{v:.6f}" if isinstance(v, float) else v for v in r.values()])


def checked():
    got = rounded(field_check())
    return {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}


def dump(out, name):
    json.dump(out, open(RES / name, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def wide(z, *a, last=300, **k):
    """101拍目から last 拍目までの、拍ごとの差［拍×回］"""
    return width(play(z, *a, **k)[FIRST:last + 1])


def times(w):
    """いちばん開いた拍÷平均（回を1つの単位にする）"""
    return ratio_band(w.max(0), w.mean(0))


def view(w):
    return {"mean": mean_band(w.mean(0)), "widest": mean_band(w.max(0)), "times": times(w)}


def main():
    out = checked(); z = make_noise(); w = wide(z); M, A = w.max(0), w.mean(0); T = (10, 50, 100, 200); at = w.argmax(0)
    out["main"] = {**view(w), "widest_p10_p50_p90": [float(q_inv(M, q)) for q in (.1, .5, .9)], "times_p10_p50_p90": [float(q_inv(M / A, q)) for q in (.1, .5, .9)],
                   "beats_p10_p50_p90": [float(q_inv(w, q)) for q in (.1, .5, .9)], "beats_over_1.5_pct": float((w > 1.5 * A.mean()).mean() * 100),
                   "runs_with_beat_over_1.5_pct": float((M > 1.5 * A.mean()).mean() * 100), "widest_in_first_half_pct": mean_band((at < 100) * 100.0)}
    out["by_beats"] = {str(t): times(w[:t]) for t in T}; q = M / A; pick = int(np.flatnonzero(q == q_inv(q, .5))[0]); one = w[:, pick]   # 倍がちょうど真ん中の回
    out["middle_run"] = {"run": pick + 1, "mean": float(one.mean()), "widest": float(one.max()), "widest_beat": int(at[pick]) + FIRST, "times": float(one.max() / one.mean())}
    P = (2, 3, 4, 8, 12); out["by_people"] = {str(n): view(w if n == 12 else wide(z, people=n)) for n in P}
    out["by_share"] = {str(g): times(wide(z, share=g)) for g in (.1, .2, .7, 1.0, 1.8)}
    out["other_rules"] = {t: times(wide(z, t)) for t in ("front", "ring", "two")}
    s = np.ones(12); s[5] = 3; out["one_person_triple"] = view(wide(z, scale=s))
    zz = np.concatenate([z[:, :, :2000], make_noise(part=2)[:, :, :2000]], 1); del z; out["by_people"]["24"] = {**view(wide(zz, people=24)), "runs": 2000}; del zz
    L = wide(make_noise(beats=900, runs=1000, part=4), last=900); out["long"] = {"runs": 1000, "800": times(L), "200": times(L[:200])}; del L
    out["noise_shape"] = {q: view(wide(make_noise(shape=q))) for q in ("flat", "tails", "alike", "shared")}
    out["remake"] = [{"seed": q, **view(wide(make_noise(q)))} for q in REMAKES]
    dump(out, "a3404_main.json")
    write(RES / "by_people.csv", [{"people": n, "mean": v["mean"][0], "widest": v["widest"][0], "times": v["times"][0]} for n, v in out["by_people"].items()])
    write(DATA / "runs.csv", [{"run": i + 1, "mean": float(A[i]), "widest": float(M[i])} for i in range(RUNS)])
    write(DATA / "middle_run_by_beat.csv", [{"beat": FIRST + i, "gap": float(v)} for i, v in enumerate(one)])

    # 図
    r = out["middle_run"]; fig, ax = plt.subplots(figsize=(9, 4.3)); b = np.arange(FIRST, 301); ax.plot(b, one, color=BLUE, lw=1.1, label="拍ごとの差")
    ax.axhline(r["mean"], color=INK, ls=":", lw=1.3, label=f"200拍の平均（{r['mean']:.1f}ミリ秒）"); ax.plot(r["widest_beat"], r["widest"], "o", color=BLUE, ms=9, label=f"いちばん開いた拍（{r['widest']:.1f}ミリ秒）")
    ax.set(xlabel="拍", ylabel="最初と最後の音の差（ミリ秒）", xlim=(98, 303), ylim=(0, 90)); ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    ax.set_title(f"倍が真ん中の回の200拍：いちばん開いた拍は平均の{r['times']:.2f}倍"); save(fig, "a3404_one_run.png", SRC + "。4,000回のうち、倍がちょうど真ん中の回。12人・直す割合40%・全員の平均に合わせる")

    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.4)); N = (2, 3, 4, 8, 12, 24); i = np.arange(6); V = [out["by_people"][str(n)] for n in N]
    axs[0].bar(i - .2, [v["mean"][0] for v in V], .38, color="white", edgecolor=BLUE, lw=1.6, label="200拍の平均"); axs[0].bar(i + .2, [v["widest"][0] for v in V], .38, color=BLUE, label="いちばん開いた拍")
    for a, v in zip(i, V): axs[0].text(a - .2, v["mean"][0] + 1.2, f"{v['mean'][0]:.0f}", ha="center", fontsize=9); axs[0].text(a + .2, v["widest"][0] + 1.2, f"{v['widest'][0]:.0f}", ha="center", fontsize=9)
    axs[0].set(ylabel="最初と最後の音の差（ミリ秒）", ylim=(0, 98)); axs[0].legend(frameon=False, fontsize=9, loc="upper left"); axs[0].set_title("差そのものは、人数が多いほど大きい")
    axs[1].plot(i, [v["times"][0] for v in V], "o", mfc="white", mec=INK, ms=8, label="いちばん開いた拍÷200拍の平均")
    for a, v in zip(i, V): axs[1].text(a, v["times"][0] + .13, f"{v['times'][0]:.2f}倍", ha="center", fontsize=9)
    axs[1].set(ylabel="平均の何倍か", ylim=(0, 4.3)); axs[1].legend(frameon=False, fontsize=9, loc="lower left"); axs[1].set_title("倍は、人数が少ないほど大きい")
    for ax in axs: ax.set_xticks(i, [f"{n}人" for n in N]); ax.set_xlim(-.6, 5.6)
    fig.tight_layout(); save(fig, "a3404_by_people.png", SRC + "。全員の平均に合わせる・直す割合40%。24人だけ2,000回")

    n = out["noise_shape"]; o = out["other_rules"]
    rows = [("主：左右対称の山の形のぶれ", out["main"]["times"]), ("均しいぶれ", n["flat"]["times"]), ("前の拍と似るぶれ", n["alike"]["times"]), ("ほかの人と似るぶれ", n["shared"]["times"]), ("時々大きいぶれ", n["tails"]["times"]), ("1人だけぶれが3倍", out["one_person_triple"]["times"]),
            ("隣の1人へ順に合わせる", o["front"]), ("両隣の2人に合わせる", o["ring"]), ("2つの組に分ける", o["two"])]
    fig, ax = plt.subplots(figsize=(8.8, 4.8)); y = np.arange(len(rows))[::-1]; ax.axvline(rows[0][1][0], color=INK, ls=":", lw=1)
    ax.hlines(y, [q[1][1] for q in rows], [q[1][2] for q in rows], color=INK, lw=1.4); ax.plot([q[1][0] for q in rows], y, "o", mfc="white", mec=INK, ms=8, label="数えた倍（95%の幅は印より狭い）")
    for b, q in zip(y, rows): ax.text(q[1][0] + .03, b, f"{q[1][0]:.2f}倍", va="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=1))
    ax.set_yticks(y, [q[0] for q in rows]); ax.set(xlabel="いちばん開いた拍は、200拍の平均の何倍か", xlim=(1.4, 2.65)); ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("ぶれの形を変えると、倍は縮みも開きもする"); save(fig, "a3404_cases.png", SRC + "。12人・直す割合40%・200拍。点線は主な場")


if __name__ == "__main__":
    main()
