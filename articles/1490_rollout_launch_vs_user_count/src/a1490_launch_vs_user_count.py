"""A1490 落ちる率を起動の回数で数えるか利用者の数で数えるかで、どちらの不具合が悪く見えるかは入れかわるか"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, save

SEED = 1490
SRC = "出典：架空の写真整理のアプリの10%の段の起動と落ちた記録（作成者が置いた率からの乱数、seed 1490）"
N, DAYS_MAX, MEAN_LAUNCH, SHAPE = 100_000, 14, 3.0, 2.0
WINDOWS = (1, 3, 7, 14)
OTHER = 3.0  # どの利用者にも起きるほかの落ち方（起動1万回あたり）


def make_launches(rng):
    m = rng.gamma(SHAPE, MEAN_LAUNCH / SHAPE, size=N)
    L = rng.poisson(m[:, None], size=(N, DAYS_MAX))
    return m, L


def run(rng, L, x_share, x_prob, y_prob):
    """X：一部の利用者だけ、起動のたびに x_prob で落ちる。Y：更新後の最初の起動で y_prob で1回だけ落ちる"""
    is_x = rng.random(N) < x_share
    cx = np.zeros_like(L)
    cx[is_x] = rng.binomial(L[is_x], x_prob)
    launched = L > 0
    first = np.where(launched.any(1), launched.argmax(1), -1)
    ycrash = (rng.random(N) < y_prob) & (first >= 0)
    cy = np.zeros_like(L)
    cy[np.where(ycrash)[0], first[ycrash]] = 1
    co = rng.binomial(L, OTHER / 1e4)
    return is_x, cx, cy, co


def measures(L, cx, cy, co, w):
    Lw = L[:, :w].sum(); xs, ys, os_ = cx[:, :w].sum(1), cy[:, :w].sum(1), co[:, :w].sum(1)
    out = {"launches": int(Lw), "users_opened": int((L[:, :w].sum(1) > 0).sum())}
    for k, c in (("X", xs), ("Y", ys), ("other", os_)):
        out[f"{k}_crashes"] = int(c.sum())
        out[f"{k}_per10k_launches"] = round(float(c.sum() / Lw * 1e4), 3)
        out[f"{k}_users_pct"] = round(float((c > 0).mean() * 100), 3)
        out[f"{k}_users_pct_of_opened"] = round(float((c > 0).sum() / out["users_opened"] * 100), 3)
        out[f"{k}_crashes_per_hit_user"] = round(float(c.sum() / max((c > 0).sum(), 1)), 3)
    out["worse_by_launch"] = "X" if out["X_per10k_launches"] > out["Y_per10k_launches"] else "Y"
    out["worse_by_user"] = "X" if out["X_users_pct"] > out["Y_users_pct"] else "Y"
    return out


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    m, L = make_launches(rng)
    is_x, cx, cy, co = run(rng, L, 0.005, 0.4, 0.03)
    base = {f"{w}days": measures(L, cx, cy, co, w) for w in WINDOWS}
    # 見込み：X の起動あたりは x_share×x_prob、Y は y_prob×開いた人÷起動
    expect = {"X_per10k_launches": round(0.005 * 0.4 * 1e4, 3),
              "Y_per10k_launches": {f"{w}days": round(0.03 * base[f"{w}days"]["users_opened"] / base[f"{w}days"]["launches"] * 1e4, 3) for w in WINDOWS},
              "crossover_days_note": "Y の起動あたりは、見る日数が延びるほど分母だけ増える"}
    # 1日ずつの起動あたりの率（日数を延ばしたときの曲線）
    curve = []
    for w in range(1, DAYS_MAX + 1):
        r = measures(L, cx, cy, co, w)
        curve.append({"days": w, "X_per10k_launches": r["X_per10k_launches"], "Y_per10k_launches": r["Y_per10k_launches"],
                      "X_users_pct": r["X_users_pct"], "Y_users_pct": r["Y_users_pct"]})
    curve = pd.DataFrame(curve)
    curve.to_csv(RES / "by_window_days.csv", index=False)
    cross = curve[curve.X_per10k_launches > curve.Y_per10k_launches].days
    # X の利用者の起動の割合（でたらめに選んだので約0.5%）
    xl_share = float(L[is_x, :7].sum() / L[:, :7].sum() * 100)

    # 確かめ：X に当たる人の割合×X の起動あたりの落ちる確率×Y の確率×見る日数
    rng_g = np.random.default_rng(SEED + 1)
    _, Lg = make_launches(rng_g)
    grid = []
    for xs in (0.002, 0.005, 0.01):
        for xp in (0.1, 0.4, 0.8):
            for yp in (0.01, 0.03, 0.06):
                _, gx, gy, go = run(rng_g, Lg, xs, xp, yp)
                for w in WINDOWS:
                    r = measures(Lg, gx, gy, go, w)
                    grid.append({"x_users_pct": xs * 100, "x_prob_per_launch": xp, "y_prob_first_launch": yp, "days": w,
                                 "X_per10k_launches": r["X_per10k_launches"], "Y_per10k_launches": r["Y_per10k_launches"],
                                 "X_users_pct": r["X_users_pct"], "Y_users_pct": r["Y_users_pct"],
                                 "worse_by_launch": r["worse_by_launch"], "worse_by_user": r["worse_by_user"]})
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid.csv", index=False)
    g["disagree"] = g.worse_by_launch != g.worse_by_user
    combos = g.groupby(["x_users_pct", "x_prob_per_launch", "y_prob_first_launch"])
    flip_by_days = combos.apply(lambda s: s.sort_values("days").worse_by_launch.nunique() > 1, include_groups=False)
    gs = {"rows": len(g), "combos": int(len(flip_by_days)),
          "disagree_rows": int(g.disagree.sum()),
          "disagree_by_days": {int(k): int(v.sum()) for k, v in g.groupby("days").disagree},
          "worse_by_user_Y_rows": int((g.worse_by_user == "Y").sum()),
          "worse_by_launch_X_rows_by_days": {int(k): int((v == "X").sum()) for k, v in g.groupby("days").worse_by_launch},
          "combos_launch_verdict_changes_with_days": int(flip_by_days.sum()),
          "combos_user_verdict_changes_with_days": int(combos.apply(lambda s: s.worse_by_user.nunique() > 1, include_groups=False).sum())}

    main_res = {"settings": {"users_in_10pct_stage": N, "mean_launch_per_day": MEAN_LAUNCH, "x_users_pct": 0.5, "x_prob_per_launch": 0.4,
                             "y_prob_first_launch": 0.03, "other_per10k": OTHER},
                "x_users_n": int(is_x.sum()), "x_users_launch_share_7days_pct": round(xl_share, 3),
                "base": base, "expect": expect,
                "launch_view_X_worse_from_day": int(cross.min()) if len(cross) else None,
                "grid_summary": gs}
    with open(RES / "a1490_main.json", "w", encoding="utf-8") as fo:
        json.dump(main_res, fo, ensure_ascii=False, indent=1)
    pd.DataFrame({"user_id": np.arange(3000), "mean_launches_per_day": np.round(m[:3000], 4), "hit_by_X": is_x[:3000].astype(int),
                  "launches_7days": L[:3000, :7].sum(1), "X_crashes_7days": cx[:3000, :7].sum(1),
                  "Y_crashes_7days": cy[:3000, :7].sum(1), "other_crashes_7days": co[:3000, :7].sum(1)}).to_csv(DATA / "users_head.csv", index=False)

    # 図1：7日での2つの数え方
    b = base["7days"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.0))
    for a, key, tt, fmt in ((axs[0], "per10k_launches", "起動1万回あたりの落ちた件数", "{:.3f}"),
                            (axs[1], "users_pct", "1回でも落ちた利用者の割合（%）", "{:.3f}%")):
        vals = [b[f"X_{key}"], b[f"Y_{key}"]]
        a.bar(["X 一部の人が\n何度も", "Y 多くの人が\n1回ずつ"], vals, color=[ORANGE, BLUE])
        for i, v in enumerate(vals): a.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=10)
        a.set_ylim(0, max(vals) * 1.25); a.set_title(tt, fontsize=11)
    fig.suptitle("10%の段を7日見たとき、起動で数えるとX、利用者で数えるとYが悪く見えた", fontsize=12, y=1.04)
    save(fig, "a1490_two_measures.png", SRC)

    # 図2：見る日数を延ばしたとき
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))
    axs[0].plot(curve.days, curve.X_per10k_launches, "-o", color=ORANGE, label="X")
    axs[0].plot(curve.days, curve.Y_per10k_launches, "-o", color=BLUE, label="Y")
    axs[0].set_ylim(0, curve[["X_per10k_launches", "Y_per10k_launches"]].values.max() * 1.1)
    axs[0].set_title("起動1万回あたりの落ちた件数", fontsize=11)
    axs[1].plot(curve.days, curve.X_users_pct, "-o", color=ORANGE, label="X")
    axs[1].plot(curve.days, curve.Y_users_pct, "-o", color=BLUE, label="Y")
    axs[1].set_ylim(0, curve[["X_users_pct", "Y_users_pct"]].values.max() * 1.15)
    axs[1].set_title("1回でも落ちた利用者の割合（%）", fontsize=11)
    for a in axs: a.set_xlabel("配ってから数えた日数"); a.legend(frameon=False); a.set_xticks([1, 3, 5, 7, 9, 11, 13])
    fig.suptitle("起動で数えると、どちらが悪いかは数える日数でも入れかわった", fontsize=12, y=1.04)
    save(fig, "a1490_by_days.png", SRC)

    # 図3：確かめ（2つの数え方が食い違った置き方の数、日数ごと）
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    dd = gs["disagree_by_days"]
    ax.bar([f"{k}日" for k in dd], list(dd.values()), color=GREEN)
    for i, v in enumerate(dd.values()): ax.text(i, v, f"{v}", ha="center", va="bottom", fontsize=10)
    ax.set_ylim(0, 27); ax.set_ylabel("27通りのうち、食い違った数")
    ax.set_xlabel("配ってから数えた日数")
    ax.set_title("起動で数えたときと利用者で数えたときで、悪く見える側が違った置き方")
    save(fig, "a1490_grid.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
