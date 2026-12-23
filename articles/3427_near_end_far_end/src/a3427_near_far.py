"""3427 20×4×3の部屋の片端で音を出すと、音が届いてから20デシベル下がるまでの時間は、同じ端と反対の端とで何倍違うのか？（響きの長さ）

共通の場（場の種3417）を使う。縦の位置で区切った場所の中にある線の強さだけを足す。場面の乱数は使わない。
"""
import csv, json
import numpy as np
import matplotlib.pyplot as plt
from common import (trace, mean_band, boot_band, ratio_of_means, field_check, rounded, fast_lib, FIELD_EXPECTED, FIELD_SEED, LONG, SRC_LONG, EVEN, FLOOR,
                    SMOOTH, DIFFUSE, SPEED, STEP, REPS, RES, DATA, save, BLUE, ORANGE, GREEN, INK)

SOURCE = "出典：作成者が置いた架空の部屋（乱数の種 3417）"
REMAKES = (341701, 341702, 341703, 341704, 341705)
FEW = 40                                  # 確かめの表の回数
NEAR, FAR = (0., 2.), (18., 20.)          # 同じ端・反対の端（縦の位置、m）
FAR_WALL = (.05, .8, .05, .05, .05, .05)  # 反対の端の壁だけがよく吸う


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


def slow_check(**k):
    """numpy だけの版と C の版の答えの、いちばん大きい違い（400本・2回）"""
    a, b = (trace(seed=FIELD_SEED, lines=400, reps=2, slow=s, **k) for s in (False, True))
    return {"used_c": bool(fast_lib()), "largest_gap": float(np.abs(a - b).max())}


def heard(zone, absorb=EVEN, way=SMOOTH, seed=FIELD_SEED, reps=FEW, **k):
    return trace(LONG, absorb, way, seed=seed, zone=zone, seconds=3. if absorb == EVEN else 6., reps=reps, **k)


def first(E):
    """線が初めて届いた時刻（秒、回ごと）"""
    return np.array([np.argmax(e > 0) for e in E]) * STEP


def left_time(E, down=20):
    """初めて届いてから、これから届く分の合計が、届く全部より down デシベル下になるまでの秒数（回ごと）"""
    o = []
    for e in E:
        c = np.cumsum(e[::-1])[::-1]; o.append((np.argmax(c <= c[0] * 10 ** (-down / 10)) - np.argmax(e > 0)) * STEP)
    return np.array(o)


def moment_time(E, down=20, w=10):
    """10ミリ秒ごとにならした強さが、いちばん強い所より down デシベル下を最後に上回るまでの秒数（回ごと）"""
    o = []
    for e in E:
        e = e[np.argmax(e > 0):]; e = e[:len(e) // w * w].reshape(-1, w).mean(1); o.append((np.nonzero(e >= e.max() * 10 ** (-down / 10))[0][-1] + 1) * w * STEP)
    return np.array(o)


def pair(n, f):
    return {"near_sec": mean_band(n), "far_sec": mean_band(f), "times": boot_band(ratio_of_means, f, n)}


def both(**k):
    return pair(left_time(heard(NEAR, **k)), left_time(heard(FAR, **k)))


def copied_end(zone, seconds=1.2, spots=60):
    """別に書いた作り：音を出す場所を面の向こうへ写し、場所の中の60点に届く分から同じ時間を出す（全部0.2）"""
    g = np.random.default_rng(3); L = np.array(LONG); reach = SPEED * seconds; h = np.zeros(int(round(seconds / STEP))); ix = [np.arange(-int(reach / l) - 2, int(reach / l) + 3) for l in L]
    pos = [np.where(i % 2 == 0, i * l + s, (i + 1) * l - s) for i, l, s in zip(ix, L, SRC_LONG)]; G = [.8 ** np.abs(i) for i in ix]
    for _ in range(spots):
        p = g.random(3) * [zone[1] - zone[0], L[1], L[2]] + [zone[0], 0, 0]; yz = ((pos[1] - p[1])[:, None] ** 2 + (pos[2] - p[2])[None] ** 2).ravel(); gy = (G[1][:, None] * G[2][None]).ravel()
        for x, gx in zip(pos[0] - p[0], G[0]):
            r = x * x + yz; ok = (r < reach ** 2) & (gy * gx > 1e-9); h += np.bincount((np.sqrt(r[ok]) / SPEED / STEP).astype(int), gx * gy[ok] / r[ok], minlength=len(h))[:len(h)]
    return float(left_time(h[None])[0])


def main():
    out = checked(); out["slow_check"] = slow_check(room=LONG, absorb=EVEN, scatter=SMOOTH, zone=NEAR, seconds=1.)
    n, f = heard(NEAR, reps=REPS), heard(FAR, reps=REPS); a, b = left_time(n), left_time(f); u, v = first(n), first(f)
    out["main"] = {**pair(a, b), "arrive_sec": [float(u.mean()), float(v.mean())], "straight_17m_sec": 17 / SPEED, "round_trip_40m_sec": 40 / SPEED, "from_start_times": boot_band(ratio_of_means, b + v, a + u), "total_near_over_far": boot_band(ratio_of_means, n.sum(1), f.sum(1))}
    out["remake"] = [{"seed": s, **both(seed=s, reps=REPS)} for s in REMAKES]
    out["other_way_sec"] = {"near": copied_end(NEAR), "far": copied_end(FAR)}
    out["by_depth"] = {str(d): pair(left_time(n, d), left_time(f, d)) for d in (10, 30)}; out["moment"] = {str(d): pair(moment_time(n, d), moment_time(f, d)) for d in (10, 20, 30)}
    out["cases"] = {"ten_percent": both(way=.1), "diffuse": both(way=DIFFUSE), "floor_smooth": both(absorb=FLOOR), "floor_diffuse": both(absorb=FLOOR, way=DIFFUSE), "far_wall": both(absorb=FAR_WALL), "source_3m": both(src=(3., 2., 1.5)), "lines_16000": both(lines=16000),
                    "last_1m": pair(left_time(heard((0., 1.))), left_time(heard((19., 20.))))}
    Z = [(k, k + 2.) for k in np.arange(0., 20., 2.)]; out["by_place"] = {"%d-%d" % z: mean_band(left_time(heard(z))) for z in Z}
    dump(out, "a3427_main.json")
    write(RES / "by_place.csv", [{"place_m": k, "sec": v[0], "low": v[1], "high": v[2]} for k, v in out["by_place"].items()])
    write(DATA / "runs.csv", [{"run": i + 1, "near": float(a[i]), "far": float(b[i])} for i in range(REPS)])

    def rest(E):
        """これから届く分の合計（100回の平均）を、届いた時を0秒・0デシベルにして返す"""
        e = E.mean(0); e = e[np.argmax(e > 0):]; c = np.cumsum(e[::-1])[::-1]; return 10 * np.log10(c[:601] / c[0])
    A, B = rest(n), rest(f); write(DATA / "rest_curves.csv", [{"sec": i * STEP, "near": float(A[i]), "far": float(B[i])} for i in range(0, 601, 5)])

    # 図
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); t = np.arange(601) * STEP; m = out["main"]
    ax.plot(t, A, color=BLUE, lw=1.8, label=f"同じ端（0〜2m）：{m['near_sec'][0]:.3f}秒"); ax.plot(t, B, color=BLUE, ls="--", lw=1.8, label=f"反対の端（18〜20m）：{m['far_sec'][0]:.3f}秒"); ax.axhline(-20, color=INK, ls=":", lw=1.2, label="20デシベル下")
    for k, ls in (("near_sec", "-"), ("far_sec", "--")): ax.vlines(m[k][0], -36, -20, color=INK, lw=.8, ls=ls)
    ax.set(xlabel="線が初めて届いてからの秒数", ylabel="これから届く分の合計（デシベル。届く全部が0）", xlim=(0, .6), ylim=(-36, 1)); ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.set_title(f"20デシベル下がるまでの時間は、反対の端が同じ端の{m['times'][0]:.2f}倍"); save(fig, "a3427_rest.png", SOURCE + "。20×4×3m、全部の面0.2、なめらかな壁。4,000本を100回計算し直した平均")

    fig, ax = plt.subplots(figsize=(8.8, 4.3)); x = [z[0] + 1 for z in Z]; ax.plot(x, [v[0] for v in out["by_place"].values()], "o-", color=BLUE, ms=7, lw=1.2, label="なめらかな壁")
    for i, (c, v) in enumerate(zip(x, out["by_place"].values())): ax.text(c, v[0] + .016, f"{v[0]:.3f}", ha="center", fontsize=9, zorder=5, bbox=dict(fc="white", ec="none", pad=.8))
    ax.axvline(SRC_LONG[0], color=INK, ls=":", lw=1.2, label="音を出す場所（端から1m）"); ax.set(xlabel="聞く場所（縦の位置、2mずつ。m）", ylabel="20デシベル下がるまでの秒数", xlim=(0, 20), ylim=(0, .45)); ax.set_xticks(range(0, 21, 2)); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax.set_title("離れるほど長くなるが、真ん中を過ぎるとほとんど変わらない"); save(fig, "a3427_by_place.png", SOURCE + "。20×4×3m、全部の面0.2。4,000本を40回。線が初めて届いた時から数える")

    C, M = out["cases"], out["moment"]
    rows = [("主：これから届く分の合計で20", m, BLUE), ("合計で10デシベル下まで", out["by_depth"]["10"], BLUE), ("合計で30デシベル下まで", out["by_depth"]["30"], BLUE), ("その時々の強さで20", M["20"], BLUE), ("反対の端の壁だけ0.8", C["far_wall"], BLUE), ("出す場所を端から3mに", C["source_3m"], BLUE), ("床だけ0.8・なめらか", C["floor_smooth"], BLUE), ("全部0.2・10%散る", C["ten_percent"], GREEN), ("全部0.2・いつも散る", C["diffuse"], ORANGE), ("床だけ0.8・いつも散る", C["floor_diffuse"], ORANGE)]
    write(RES / "by_case.csv", [{"case": r[0], "near_sec": r[1]["near_sec"][0], "far_sec": r[1]["far_sec"][0], "times": r[1]["times"][0], "low": r[1]["times"][1], "high": r[1]["times"][2]} for r in rows])
    fig, ax = plt.subplots(figsize=(9, 5.2)); y = np.arange(len(rows))[::-1]; names = {BLUE: "なめらかな壁", GREEN: "10%だけ散る壁", ORANGE: "いつも散る壁"}
    for c, lab in names.items(): k = [i for i, r in enumerate(rows) if r[2] == c]; ax.barh(y[k], [rows[i][1]["times"][0] for i in k], .62, color=c, label=lab)
    ax.hlines(y, [r[1]["times"][1] for r in rows], [r[1]["times"][2] for r in rows], color=INK, lw=1.4); ax.axvline(1, color=INK, ls=":", lw=1.2, label="同じ端と同じ長さ")
    for q, r in zip(y, rows): ax.text(r[1]["times"][2] + .04, q, f"{r[1]['times'][0]:.2f}倍", va="center", fontsize=9.5)
    ax.set_yticks(y, [r[0] for r in rows]); ax.set(xlabel="反対の端は、同じ端の何倍か", xlim=(0, 3.6)); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("決め方と部屋で倍率は変わるが、試した中では反対の端が長い")
    save(fig, "a3427_cases.png", SOURCE + "。20×4×3m。上の4本は100回、ほかは40回。床だけ・壁だけの部屋は、ほかの面が0.05")


if __name__ == "__main__":
    main()
