"""1613 合図から0.1秒より早く動いたら不正なスタートとする線は、合図を聞いてから動いた人を何%引っかけ、合図の前に動き出した人を何%見逃すのか？

企画68の共通の場：架空の地域の大人の記録会、参加者200人（番号だけ）。1,000mを10人ずつの組（20組、くじ）で走る。
この場面では、1,000mのスタート（1つの記録会で200回のスタート）だけを使い、タイムは使わない。
この場面で足したもの（作成者が置いた値）：
  ・合図を聞いてから動いた人：合図から本当に動き出すまでの時間 R（中央値0.10秒、対数で標準偏差0.25の右に長い分布）
  ・合図の前に動き出した人：本当に動き出した時刻 a は合図の0.10秒前〜合図ちょうど（一様）。スタートの1%
  ・機械が動きを拾うまでの遅れ D（中央値0.05秒、対数で標準偏差0.30）。どちらの人にも同じようにかかる
  ・記録される「動いた時刻」＝本当に動き出した時刻＋D。これが0.1秒より早ければ不正なスタートとする
正しい答え：本当に動き出したのが合図の前か後か（作成者が置いたもの）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import save, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT

T0 = time.time()
SEED = 1613
N = 200
SRC = "出典：架空の地域の記録会の1,000mのスタート（作成者が置いた動き出しと機械の遅れからの乱数、seed 1613）"
BASE = dict(r_med=0.10, r_sig=0.25, d_med=0.05, d_sig=0.30, a_lo=-0.10, early_share=0.01, line=0.10)


def draw(rng, n, p):
    """n回のスタート。early は合図の前に動き出したか、rec は記録される動いた時刻"""
    early = rng.random(n) < p["early_share"]
    r = p["r_med"] * np.exp(rng.normal(0, p["r_sig"], n))
    a = rng.uniform(p["a_lo"], 0.0, n)
    d = p["d_med"] * np.exp(rng.normal(0, p["d_sig"], n))
    move = np.where(early, a, r)
    rec = move + d
    return early, move, d, rec


def rates(early, rec, line):
    flag = rec < line
    return dict(
        listener_flagged_pct=round(float(flag[~early].mean() * 100), 3),
        early_missed_pct=round(float((~flag[early]).mean() * 100), 3),
    )


rng = np.random.default_rng(SEED)
# 2つの誤りの割合：聞いてから動いた人・合図の前に動き出した人を、それぞれ100万回ずつ作って数える
BIG = 1_000_000
ee = np.r_[np.zeros(BIG, bool), np.ones(BIG, bool)]
pp_l = dict(BASE, early_share=0.0)
pp_e = dict(BASE, early_share=1.0)
_, mv_l, d_l, rec_l = draw(rng, BIG, pp_l)
_, mv_e, d_e, rec_e = draw(rng, BIG, pp_e)
rec_big = np.r_[rec_l, rec_e]
base = rates(ee, rec_big, BASE["line"])
fl_l = rec_l < BASE["line"]
fl_e = rec_e < BASE["line"]
r_listen_median = float(np.median(mv_l))
base.update(
    n_listener_starts=BIG, n_early_starts=BIG,
    listener_rec_median_sec=round(float(np.median(rec_l)), 4),
    listener_move_q01_sec=round(float(np.quantile(mv_l, 0.01)), 4),
    early_rec_median_sec=round(float(np.median(rec_e)), 4),
    all_mean_lag_sec=round(float(np.r_[d_l, d_e].mean()), 4),
    flagged_listener_mean_lag_sec=round(float(d_l[fl_l].mean()), 4),
    flagged_listener_mean_move_sec=round(float(mv_l[fl_l].mean()), 4),
    missed_early_mean_lag_sec=round(float(d_e[~fl_e].mean()), 4),
    missed_early_mean_move_sec=round(float(mv_e[~fl_e].mean()), 4),
    missed_early_head_start_vs_listener_median_sec=round(float((r_listen_median - mv_e[~fl_e]).mean()), 4),
)
# 線に引っかかった人のうち、本当に合図の前に動き出した人の割合（式：割合×見つけた率 ÷ 線に引っかかった全体）
fl_rate, miss_rate = base["listener_flagged_pct"] / 100, base["early_missed_pct"] / 100
share_rows = []
for sh in [0.005, 0.01, 0.02, 0.05]:
    caught = sh * (1 - miss_rate)
    share_rows.append(dict(early_share_pct=sh * 100,
                           flagged_share_truly_early_pct=round(caught / (caught + (1 - sh) * fl_rate) * 100, 2),
                           per_meet_listener_flagged=round(N * (1 - sh) * fl_rate, 3),
                           per_meet_early_caught=round(N * caught, 3)))

# 記録会ごとの数：1,000回の記録会（各200回のスタート、合図の前に動き出すのは1%）
n_meet = 1000
early, move, d, rec = draw(rng, n_meet * N, BASE)
flag = rec < BASE["line"]
E = early.reshape(n_meet, N)
F = flag.reshape(n_meet, N)
wrong_flag = (F & ~E).sum(1)
missed = (~F & E).sum(1)
meets = dict(
    n_meets=n_meet, n_starts=int(early.size), n_early=int(early.sum()),
    per_meet_early_mean=round(float(E.sum(1).mean()), 3),
    per_meet_listener_flagged_mean=round(float(wrong_flag.mean()), 3),
    per_meet_early_missed_mean=round(float(missed.mean()), 3),
    p_meet_any_listener_flagged_pct=round(float((wrong_flag > 0).mean() * 100), 2),
    p_meet_any_early_missed_pct=round(float((missed > 0).mean() * 100), 2),
    flagged_share_truly_early_pct=round(float(E[F].mean() * 100), 2),
)

# 最初の記録会（data）
first = pd.DataFrame(dict(
    start_no=np.arange(1, N + 1),
    heat=np.repeat(np.arange(1, 21), 10),
    truly_before_gun=early[:N].astype(int),
    true_move_sec=move[:N].round(4),
    machine_lag_sec=d[:N].round(4),
    recorded_move_sec=rec[:N].round(4),
    flagged=flag[:N].astype(int),
))
first.to_csv(DATA / "first_meet_starts.csv", index=False)

# 線を動かす（同じ乱数で）
line_rows = []
for line in [0.08, 0.09, 0.10, 0.11, 0.12]:
    rr = rates(ee, rec_big, line)
    rr.update(line_sec=line,
              per_meet_listener_flagged=round(N * (1 - BASE["early_share"]) * rr["listener_flagged_pct"] / 100, 3),
              per_meet_early_missed=round(N * BASE["early_share"] * rr["early_missed_pct"] / 100, 4))
    line_rows.append(rr)
line_df = pd.DataFrame(line_rows)[["line_sec", "listener_flagged_pct", "early_missed_pct",
                                   "per_meet_listener_flagged", "per_meet_early_missed"]]
line_df.to_csv(RES / "by_line.csv", index=False)

# 確かめ：機械の遅れ×動き出しのばらつき×合図の前に動き出す早さ（各40万回のスタート、割合を数えるため早い人を半分にして数える）
rows = []
for d_med in [0.03, 0.05, 0.08]:
    for r_sig in [0.15, 0.25, 0.35]:
        for a_lo in [-0.05, -0.10, -0.20]:
            p = dict(BASE, d_med=d_med, r_sig=r_sig, a_lo=a_lo, early_share=0.5)
            e2, _, _, rec2 = draw(rng, 400000, p)
            rr = rates(e2, rec2, 0.10)
            rows.append(dict(lag_median_sec=d_med, move_log_sd=r_sig, early_from_sec=a_lo, **rr))
rob = pd.DataFrame(rows)
rob.to_csv(RES / "robust.csv", index=False)

main = dict(
    setting=dict(BASE, n_starts_per_meet=N, heats=20, per_heat=10, seed=SEED,
                 note="r は合図を聞いてから動き出すまで（中央値と対数の標準偏差）、d は機械が動きを拾うまでの遅れ、a_lo は合図の前に動き出す早さの下限"),
    base=base,
    meets=meets,
    by_early_share=share_rows,
    first_meet=dict(n_early=int(first.truly_before_gun.sum()), n_flagged=int(first.flagged.sum()),
                    n_listener_flagged=int(((first.flagged == 1) & (first.truly_before_gun == 0)).sum()),
                    n_early_missed=int(((first.flagged == 0) & (first.truly_before_gun == 1)).sum())),
    robust_listener_flagged_pct_range=[float(rob.listener_flagged_pct.min()), float(rob.listener_flagged_pct.max())],
    robust_early_missed_pct_range=[float(rob.early_missed_pct.min()), float(rob.early_missed_pct.max())],
)
with open(RES / "a1613_main.json", "w", encoding="utf-8") as f:
    json.dump(main, f, ensure_ascii=False, indent=1)

# 図1：記録される動いた時刻の分布
fig, ax = plt.subplots(figsize=(7.6, 4.3))
bins = np.arange(-0.10, 0.40, 0.005)
ax.set_ylim(0, 8.5)
ax.hist(rec_l, bins=bins, color=BLUE, alpha=0.75, weights=np.full(BIG, 100 / BIG),
        label=f"合図を聞いてから動いた人（{BIG:,}回）")
ax.hist(rec_e, bins=bins, color=ORANGE, alpha=0.8, weights=np.full(BIG, 100 / BIG),
        label=f"合図の前に動き出した人（{BIG:,}回）")
ax.axvline(0.10, color=INK, lw=1.2, ls="--")
ax.text(0.097, 8.0, "0.1秒の線", fontsize=9, ha="right")
ax.axvline(0.0, color=GRAY, lw=0.8)
ax.set_xlabel("記録される動いた時刻（合図から、秒）")
ax.set_ylabel("それぞれの人のうちの割合（%）")
ax.set_title("線の左は不正なスタート、右は正しいスタートと扱われる")
ax.legend(fontsize=9, frameon=False, loc="upper right")
save(fig, "a1613_recorded_time_hist.png", SRC + "。それぞれ100万回、0.005秒ごと")

# 図2：線の位置ごとの2つの誤り
fig, ax = plt.subplots(figsize=(7.2, 4.2))
xs = np.arange(len(line_df))
w = 0.38
ax.bar(xs - w / 2, line_df.listener_flagged_pct, w, color=BLUE, label="聞いてから動いた人を引っかけた割合")
ax.bar(xs + w / 2, line_df.early_missed_pct, w, color=ORANGE, label="合図の前に動き出した人を見逃した割合")
for x, a, b in zip(xs, line_df.listener_flagged_pct, line_df.early_missed_pct):
    ax.text(x - w / 2, a + 0.3, f"{a:g}", ha="center", fontsize=7.5)
    ax.text(x + w / 2, b + 0.3, f"{b:g}", ha="center", fontsize=7.5)
ax.set_xticks(xs)
ax.set_xticklabels([f"{v:.2f}秒" for v in line_df.line_sec])
ax.set_xlabel("不正なスタートとする線（合図から）")
ax.set_ylabel("割合（%）")
ax.set_ylim(0, max(line_df.listener_flagged_pct.max(), line_df.early_missed_pct.max()) * 1.2)
ax.set_title("線を動かすと、2つの誤りが引きかわる")
ax.legend(fontsize=9, frameon=False, loc="upper center")
save(fig, "a1613_errors_by_line.png", SRC + "。それぞれ100万回、同じ乱数で線だけ動かした")

# 図3：機械の遅れごとの2つの誤り（動き出しのばらつき・前に動き出す早さは基本の値）
fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0))
for ax, col, title, c in [(axes[0], "listener_flagged_pct", "聞いてから動いた人を引っかけた割合", BLUE),
                          (axes[1], "early_missed_pct", "合図の前に動き出した人を見逃した割合", BLUE)]:
    for k, (rs, cc) in enumerate(zip([0.15, 0.25, 0.35], [LIGHT, c, INK])):
        sub = rob[(rob.move_log_sd == rs) & (rob.early_from_sec == -0.10)]
        xs = np.arange(3) + (k - 1) * 0.26
        ax.bar(xs, sub[col], 0.26, color=cc, label=f"動き出しのばらつき {rs}")
        for x, v in zip(xs, sub[col]):
            ax.text(x, v + 0.4, f"{v:g}", ha="center", fontsize=6.5, rotation=90, va="bottom")
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(["0.03秒", "0.05秒", "0.08秒"])
    ax.set_xlabel("機械が動きを拾うまでの遅れ（中央値）")
    ax.set_ylabel("割合（%）")
    ax.set_title(title, fontsize=11)
    ax.set_ylim(0, rob[col].max() * 1.3 + 1)
axes[0].legend(fontsize=8, frameon=False, loc="upper right")
fig.suptitle("機械の遅れで、どちらの誤りが大きいかが入れかわる", fontsize=13)
fig.tight_layout()
save(fig, "a1613_errors_by_lag.png", SRC + "。各40万回のスタート、線0.1秒、合図の前に動き出すのは0.10秒前まで")

print(json.dumps(main, ensure_ascii=False, indent=1))
print(line_df.to_string())
print(rob.to_string())
print("sec", round(time.time() - T0, 1))
