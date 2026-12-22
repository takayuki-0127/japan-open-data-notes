"""2714 戦いの長さが30秒〜5分とばらつくと、平均の長さを待ち時間で割った使える回数の見込みは、本当の平均の回数よりどれだけ外れるのか？（技の待ち時間）

企画160の共通の場（場の種2709）の100,000回の戦いの長さと、技1〜技4（1つずつ、uses_alone）。
見込み＝平均の長さ÷待ち時間、本当＝戦いごとの回数（切り上げ）の平均。外れを2つに分ける：
 ①平均の長さの戦い1回で切り上げて数えた回数 ceil(平均÷待ち時間) と本当の差（長さのばらつきの分）
 ②見込みと①の差（端数の分）
確かめ：長さの分布を一様30〜300秒・幅を狭めた分布（長さの対数が一様の60〜180秒）にした場合（乱数は記事の番号2714）、
場の作り直し（seed 271401〜271405）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, uses_alone, naive_uses, field_check, FIELD_EXPECTED, round_half_up, CD_MS, SKILLS,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2714
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画160の共通の場（乱数 seed 2709）、技を1つずつ見る"
R4 = lambda x: round_half_up(x, 4)


def by_skill(L):
    """技ごとの 見込み・本当・外れ・平均の長さで1回切り上げて数えた回数"""
    L = np.asarray(L, dtype=np.int64)
    Lm = L.mean()
    Lm_ms = int(np.floor(Lm + 0.5))
    rows = []
    for name, c in zip(SKILLS, CD_MS):
        u = uses_alone(L, c)
        true = u.mean()
        nv = Lm / c
        per_battle_naive = naive_uses(L, c).mean()
        cm = int(uses_alone(Lm_ms, c))
        rows.append({"skill": name, "cd_s": int(c // 1000), "true": R4(true), "naive": R4(nv),
                     "naive_per_battle_mean": R4(per_battle_naive),
                     "miss": R4(nv - true), "miss_pct": R4((nv / true - 1) * 100),
                     "ceil_at_mean": cm, "ceil_miss": R4(cm - true), "ceil_miss_pct": R4((cm / true - 1) * 100),
                     "part_spread": R4(cm - true), "part_fraction": R4(nv - cm),
                     "per_battle_gap_mean": R4((u - L / c).mean())})
    return {"L_mean_s": R4(Lm / 1000), "L_mean_ms_rounded": Lm_ms, "rows": rows}


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    L = make_field()["L_ms"]
    out["main"] = by_skill(L)

    # ---- 確かめ：長さの分布を変える（乱数は記事の番号2714）、場の作り直し ----
    rng = np.random.default_rng(NO)
    u1 = rng.random(len(L))
    L_uni = (np.floor((30.0 + 270.0 * u1) * 10 + 0.5).astype(np.int64)) * 100           # 一様30〜300秒
    u2 = rng.random(len(L))
    L_nar = (np.floor(60.0 * 10.0 ** (u2 * np.log10(3.0)) * 10 + 0.5).astype(np.int64)) * 100   # 長さの対数が一様の60〜180秒
    variants = [("共通の場（長さの対数が一様の30〜300秒、seed 2709）", L), ("一様30〜300秒", L_uni),
                ("長さの対数が一様の60〜180秒（幅を狭めた）", L_nar)]
    for k in range(1, 6):
        s = NO * 100 + k
        variants.append((f"作り直し seed {s}", make_field(seed=s)["L_ms"]))
    rob = []
    for name, Lv in variants:
        b = by_skill(Lv) if Lv is not L else out["main"]
        rec = {"variant": name, "L_mean_s": b["L_mean_s"]}
        for r in b["rows"]:
            i = r["skill"][-1]
            rec[f"true_{i}"] = r["true"]; rec[f"naive_{i}"] = r["naive"]; rec[f"miss_pct_{i}"] = r["miss_pct"]
            rec[f"ceil_miss_pct_{i}"] = r["ceil_miss_pct"]
        rob.append(rec)
    out["robust"] = rob

    # ---- 技4：長さ10秒ごとの本当の回数と見込み ----
    edges = np.arange(30000, 300001, 10000)
    bins = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (L >= a) & ((L < b) if b < 300000 else (L <= b))
        bins.append({"L_from_s": int(a // 1000), "L_to_s": int(b // 1000), "battles": int(m.sum()),
                     "uses4_mean": float(uses_alone(L[m], 60000).mean()), "naive4_mean": float((L[m] / 60000).mean())})

    # ---- 書き出し ----
    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = list(rows[0].keys()); f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) and path.parent == DATA else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "by_skill.csv", out["main"]["rows"])
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "skill4_by_length.csv", bins)

    rows = out["main"]["rows"]
    x = np.arange(4)
    labs = [f"{r['skill']}\n（{r['cd_s']}秒）" for r in rows]
    # ---- 図1：技ごとの外れ（%） ----
    fig, ax = plt.subplots(figsize=(8, 4.3))
    w = 0.36
    v1 = [r["miss_pct"] for r in rows]; v2 = [r["ceil_miss_pct"] for r in rows]
    ax.bar(x - w / 2, v1, w, color=ORANGE, label="平均の長さ÷待ち時間（小数のまま）")
    ax.bar(x + w / 2, v2, w, color=LIGHT, edgecolor=BLUE, label="平均の長さの戦い1回で切り上げて数える")
    for xi, a, b in zip(x, v1, v2):
        ax.text(xi - w / 2, a - 0.6, f"{a:.2f}%", ha="center", va="top", fontsize=8.5)
        ax.text(xi + w / 2, (b - 0.6) if b < 0 else (b + 0.4), f"{b:+.2f}%", ha="center", va="top" if b < 0 else "bottom", fontsize=8.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=9.5)
    ax.set_ylim(-23, 4); ax.set_ylabel("本当の平均の回数からの外れ（%）")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    ax.set_title("待ち時間の長い技ほど、平均の長さで割った見込みは大きく少なく出る")
    save(fig, f"a{NO}_miss_by_skill.png", SRC)

    # ---- 図2：回数の並び（本当・見込み・切り上げ） ----
    fig, axes = plt.subplots(1, 4, figsize=(10, 3.8))
    for ax, r in zip(axes, rows):
        vals = [r["true"], r["naive"], r["ceil_at_mean"]]
        ax.bar([0, 1, 2], vals, color=[BLUE, ORANGE, LIGHT], width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v * 1.02, f"{v:g}", ha="center", fontsize=8.5)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["本当の\n平均", "平均の長さ\n÷待ち時間", "平均の長さで\n切り上げ"], fontsize=7.5)
        ax.set_ylim(0, max(vals) * 1.18); ax.set_title(f"{r['skill']}（{r['cd_s']}秒）", fontsize=11)
    axes[0].set_ylabel("使える回数")
    fig.suptitle(f"100,000回の戦い（平均の長さ{out['main']['L_mean_s']:.4f}秒）", y=1.02)
    fig.tight_layout()
    save(fig, f"a{NO}_counts_by_skill.png", SRC)

    # ---- 図3：技4 の長さごとの回数と見込み ----
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    mid = [(b["L_from_s"] + b["L_to_s"]) / 2 for b in bins]
    ax.plot(mid, [b["uses4_mean"] for b in bins], "o-", color=BLUE, ms=4, label="本当の回数（長さ10秒ごとの平均）")
    ax.plot(mid, [b["naive4_mean"] for b in bins], "s--", color=ORANGE, ms=4, label="長さ÷60秒")
    ax.set_xlabel("戦いの長さ（秒、10秒ごと）"); ax.set_ylabel("技4 の使える回数")
    ax.set_xlim(25, 305); ax.set_ylim(0, 5.6)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("技4（60秒）：回数はどの長さでも長さ÷60秒と同じか上に出る")
    save(fig, f"a{NO}_skill4_by_length.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
