"""2686 預けるときは入る2時間に散らばるので列がほとんどできないのに、受け取りの待ちの平均は預けるときの何倍になるのか？（荷物の預かり）

企画158の共通の場（場の種2685）の100日をそのまま使い、同じ人の預けるときの待ちと受け取りの待ちを比べる。
「何倍」＝受け取りの待ちの平均（100日の平均）÷預ける待ちの平均（100日の平均）。日ごとの比の平均も並べる。
確かめ：預ける割合2割・4割、窓口5・6（預けるときも返すときも同じ数）、待ちのいちばん長い人どうしの比。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (iter_field, build_day, field_check, q_inv, FIELD_EXPECTED, RES, DATA, save,
                    BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2686
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画158の共通の場（来る人5,000・預ける3割・窓口4つ・100日、乱数 seed 2685）"


def run(keep=False, **kw):
    rows, days = [], []
    for k, D in enumerate(iter_field()):
        B = build_day(D, **kw)
        dw, rw = B["dep_wait"], B["ret_wait"]
        rows.append({"day": k + 1, "n_dep": int(B["n"]), "dep_wait_mean_s": float(dw.mean()), "ret_wait_mean_s": float(rw.mean()),
                     "ratio_day": float(rw.mean() / dw.mean()), "dep_wait_max_s": float(dw.max()), "ret_wait_max_s": float(rw.max()),
                     "dep_waited_share": float((dw > 0).mean()), "ret_waited_share": float((rw > 0).mean()),
                     "dep_line_max": int(B["dep_line_max"]), "ret_line_max": int(B["ret_line_max"])})
        if keep:
            days.append((dw.copy(), rw.copy()))
    return rows, days


def summ(rows):
    g = lambda k: np.array([r[k] for r in rows])
    dw, rw = g("dep_wait_mean_s"), g("ret_wait_mean_s")
    dmx, rmx = g("dep_wait_max_s"), g("ret_wait_max_s")
    rd = g("ratio_day")
    return {"n_dep_mean": float(g("n_dep").mean()),
            "dep_wait_mean_s": float(dw.mean()), "ret_wait_mean_s": float(rw.mean()), "ret_wait_mean_min": float(rw.mean() / 60),
            "ratio_of_means": float(rw.mean() / dw.mean()), "ratio_day_mean": float(rd.mean()),
            "ratio_day_q10": float(q_inv(rd, 0.1)), "ratio_day_q50": float(q_inv(rd, 0.5)), "ratio_day_q90": float(q_inv(rd, 0.9)),
            "ratio_day_min": float(rd.min()), "ratio_day_max": float(rd.max()),
            "dep_wait_max_s": float(dmx.mean()), "ret_wait_max_min": float(rmx.mean() / 60),
            "ratio_of_max_means": float(rmx.mean() / dmx.mean()),
            "dep_waited_share": float(g("dep_waited_share").mean()), "ret_waited_share": float(g("ret_waited_share").mean()),
            "dep_line_max_mean": float(g("dep_line_max").mean()), "ret_line_max_mean": float(g("ret_line_max").mean())}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}

    rows, days = run(keep=True)
    out["main"] = summ(rows)
    # 100日の全員を合わせた待ちの分位点
    alld = np.concatenate([d for d, _ in days]); allr = np.concatenate([r for _, r in days])
    out["main"]["pooled"] = {"n_people": int(len(alld)),
                             "dep_wait_q50_s": float(q_inv(alld, 0.5)), "dep_wait_q90_s": float(q_inv(alld, 0.9)),
                             "dep_wait_q99_s": float(q_inv(alld, 0.99)),
                             "ret_wait_q10_min": float(q_inv(allr, 0.1) / 60), "ret_wait_q50_min": float(q_inv(allr, 0.5) / 60),
                             "ret_wait_q90_min": float(q_inv(allr, 0.9) / 60)}

    robust = [{"variant": "共通の場（3割・窓口4つ）", **summ(rows)}]
    for p in (0.2, 0.4):
        robust.append({"variant": f"預ける割合{int(p * 10)}割", **summ(run(p=p)[0])})
    for c in (5, 6):
        robust.append({"variant": f"窓口{c}つ", **summ(run(c_in=c, c_out=c)[0])})
    out["robust"] = robust

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rws):
        with open(path, "w", encoding="utf-8") as f:
            ks = [k for k in rws[0].keys() if not isinstance(rws[0][k], dict)]
            f.write(",".join(ks) + "\n")
            for x in rws:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", robust)
    wcsv(DATA / "days_wait.csv", rows)
    # 待ちの分かれ方（100日の全員）
    hd_edges = np.arange(0, 62, 2.0); hr_edges = np.arange(0, 5.0 * (np.ceil(allr.max() / 60 / 5) + 1), 5.0)
    hd = np.histogram(alld[alld > 0], bins=hd_edges)[0]; hr = np.histogram(allr[allr > 0] / 60, bins=hr_edges)[0]
    hrows = [{"kind": "dep_s", "from": float(a), "to": float(b), "people": int(n)} for a, b, n in zip(hd_edges[:-1], hd_edges[1:], hd)]
    hrows = [{"kind": "dep_s", "from": 0.0, "to": 0.0, "people": int((alld == 0).sum())}] + hrows
    hrows += [{"kind": "ret_min", "from": 0.0, "to": 0.0, "people": int((allr == 0).sum())}]
    hrows += [{"kind": "ret_min", "from": float(a), "to": float(b), "people": int(n)} for a, b, n in zip(hr_edges[:-1], hr_edges[1:], hr)]
    wcsv(DATA / "wait_hist.csv", hrows)

    M = out["main"]
    # ---- 図1：預ける待ち（秒）と受け取りの待ち（分）の分かれ方 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))
    ax = axes[0]
    ax.bar(hd_edges[:-1] + 1, hd / len(alld) * 100, width=1.8, color=BLUE)
    ax.bar([-1], [(alld == 0).mean() * 100], width=1.8, color=GREEN)
    ax.text(1.5, (alld == 0).mean() * 100 - 4, f"← 待たない {(alld == 0).mean() * 100:.1f}%", ha="left", fontsize=9, color=GREEN)
    ax.set_xlim(-3, 60); ax.set_ylim(0, 80)
    ax.set_xlabel("預けるときの待ち（秒）"); ax.set_ylabel("人の割合（%、100日の全員）")
    ax.set_title(f"預ける：平均{M['dep_wait_mean_s']:.3f}秒")
    ax = axes[1]
    ax.bar(hr_edges[:-1] + 2.5, hr / len(allr) * 100, width=4.5, color=ORANGE)
    ax.set_xlim(0, hr_edges[-1]); ax.set_ylim(0, max(hr / len(allr) * 100) * 1.25)
    ax.set_xlabel("受け取りの待ち（分）"); ax.set_ylabel("人の割合（%、100日の全員）")
    ax.set_title(f"受け取り：平均{M['ret_wait_mean_min']:.3f}分")
    fig.suptitle("同じ窓口4つでも、横の目盛りは秒と分で違う", y=1.02)
    save(fig, f"a{NO}_wait_hist.png", SRC + "。左は2秒刻み（0秒は緑）、右は5分刻み")

    # ---- 図2：日ごとの比 ----
    rd = np.array([r["ratio_day"] for r in rows]); dwd = np.array([r["dep_wait_mean_s"] for r in rows])
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.scatter(dwd, rd, s=16, color=BLUE, alpha=0.85)
    ax.axhline(M["ratio_of_means"], color=ORANGE, lw=1.2, ls="--")
    ax.text(dwd.max(), M["ratio_of_means"] * 1.04, f"平均どうしの比 {M['ratio_of_means']:.2f}倍", color=ORANGE, fontsize=9, ha="right")
    ax.axhline(M["ratio_day_mean"], color=GREEN, lw=1.2, ls=":")
    ax.text(dwd.max(), M["ratio_day_mean"] * 1.04, f"日ごとの比の平均 {M['ratio_day_mean']:.2f}倍", color=GREEN, fontsize=9, ha="right")
    ax.set_xlim(0, dwd.max() * 1.08); ax.set_ylim(0, rd.max() * 1.1)
    ax.set_xlabel("その日の預ける待ちの平均（秒）"); ax.set_ylabel("受け取りの待ち÷預ける待ち（倍）")
    ax.set_title("預ける待ちが短い日ほど、比は大きく出る")
    save(fig, f"a{NO}_ratio_days.png", SRC + "。点は1日")

    # ---- 図3：確かめ（秒・分と倍を並べる） ----
    names = ["3割・窓口4\n（共通の場）", "2割", "4割", "窓口5", "窓口6"]
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.2))
    xx = np.arange(len(robust))
    cols = [BLUE, LIGHT, LIGHT, GREEN, GREEN]
    for ax, key, tt, fmt, scale in [(axes[0], "dep_wait_mean_s", "預ける待ちの平均（秒）", "{:.3f}", 1),
                                    (axes[1], "ret_wait_mean_min", "受け取りの待ちの平均（分）", "{:.2f}", 1),
                                    (axes[2], "ratio_of_means", "何倍（平均どうし、対数目盛り）", "{:,.0f}", 1)]:
        vals = [r[key] * scale for r in robust]
        ax.bar(xx, vals, color=cols, width=0.6)
        for xi, vv in zip(xx, vals):
            ax.text(xi, vv * 1.15 if key == "ratio_of_means" else vv + max(vals) * 0.02, fmt.format(vv), ha="center", fontsize=8)
        ax.set_xticks(xx); ax.set_xticklabels(names, fontsize=8)
        ax.set_title(tt, fontsize=10.5)
        if key == "ratio_of_means":
            ax.set_yscale("log"); ax.set_ylim(1, max(vals) * 5)
        else:
            ax.set_ylim(0, max(vals) * 1.18)
    fig.suptitle("預ける待ちが数秒なので、何倍かは置き方で大きく振れる", y=1.03)
    save(fig, f"a{NO}_robust.png", SRC + "。窓口5・6は預けるときも返すときも同じ数")
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
