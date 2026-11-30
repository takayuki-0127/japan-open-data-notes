"""1729 空の行の足し・消しがまざると、行の番号で指した編集が別の行に当たるのは何件か（同時編集）"""
import json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import common as c

SCENE_SEED = 1729
OPS_PER_DAY = 20
SETS = 200
SRC = "出典：架空の共有の表と端末20台（作成者が置いた企画78の共通の場 種1725、場面の乱数 種1729）"

t0 = time.time()
f = c.make_field()
fc = c.field_check(f)
assert fc == c.FIELD_EXPECTED, fc
c.write_field_data(f)
e = f["edits"]; term = e.term.values; t = e.t.values; row = e.row.values; dix = e.day.values - 1
N = len(e)


def draw_ops(rng, n_ops=OPS_PER_DAY, days=c.DAYS):
    """日ごとに 時刻 → 端末 → 位置 → 足すか消すか の順に引く（それぞれ n_ops 個ずつまとめて）"""
    T = np.empty((days, n_ops)); K = np.empty((days, n_ops), int); P = np.empty((days, n_ops), int); A = np.empty((days, n_ops), bool)
    for d in range(days):
        T[d] = np.floor(rng.random(n_ops) * 28800000) / 1000
        K[d] = rng.integers(0, c.N_TERM, n_ops)
        P[d] = rng.integers(1, c.N_ROWS + 1, n_ops)
        A[d] = rng.random(n_ops) < 0.5
    return T, K, P, A


def hit_matrix(ops, phase, interval=c.INTERVAL):
    """編集×その日の足し・消しの行列：編集が別の行に当たる原因になったか
    （ほかの端末の足し・消しで、位置が編集の行の番号以下、編集より先にサーバーに着き、
      編集を書いた時刻にはまだ受け取っていない）"""
    T, K, P, A = ops
    arr_o = c.send_time(phase[K], T, interval) + c.DELAY                       # (日, 回)
    arr_e = c.send_time(phase[term], t, interval) + c.DELAY                    # (編集)
    ao = arr_o[dix]; ko = K[dix]
    before = (ao < arr_e[:, None]) | ((ao == arr_e[:, None]) & (ko < term[:, None]))
    recv = c.send_time(phase[term][:, None], ao, interval)
    return (ko != term[:, None]) & (P[dix] <= row[:, None]) & before & (t[:, None] < recv)


def conflicts_per_day(phase, interval=c.INTERVAL):
    a, b, arr = c.conflict_pairs(e, phase, interval)
    return len(c.components(a, b, term)) / c.DAYS, len(c.lost_edits(a, b, arr, term)) / c.DAYS


rng = np.random.default_rng(SCENE_SEED)
ops = draw_ops(rng)
H = hit_matrix(ops, f["phi"])
hit_any = H.any(1)
n_hit = int(hit_any.sum())
sign = np.where(ops[3], 1, -1)[dix]
net = (H * sign).sum(1)
n_net = int((net != 0).sum())
ei, oj = np.nonzero(H)
op_t = ops[0][dix[ei], oj]
pair_later = int((op_t > t[ei]).sum())
n_pairs = int(len(ei))
conf_day, lost_day = conflicts_per_day(f["phi"])
per_day = np.bincount(dix[hit_any], minlength=c.DAYS)

# 式の目安：受け取っていない足し・消しが着く窓（前の送る時刻から自分が着くまで＝間隔＋0.2秒）×ほかの端末の足し・消しの速さ×（行の番号÷2,000）
win = c.INTERVAL + c.DELAY
lam = win * OPS_PER_DAY * (c.N_TERM - 1) / c.N_TERM / c.DAY_SEC * row / c.N_ROWS
approx_pct = 100 * float((1 - np.exp(-lam)).mean())

# 行の番号の帯ごと
band = (row - 1) // 200
bt = pd.DataFrame({"band": band, "hit": hit_any, "lam": 1 - np.exp(-lam)}).groupby("band").agg(edits=("hit", "size"), hits=("hit", "sum"), approx=("lam", "mean")).reset_index()
bt["rows"] = [f"{200 * b + 1}〜{200 * b + 200}" for b in bt.band]
bt["hit_pct"] = (100 * bt.hits / bt.edits).round(4); bt["approx_pct"] = (100 * bt.approx).round(4)
bt[["rows", "edits", "hits", "hit_pct", "approx_pct"]].to_csv(c.RES / "by_row_band.csv", index=False)

main = {"ops_per_day": OPS_PER_DAY, "ops_total": int(ops[0].size), "ops_add": int(ops[3].sum()), "ops_delete": int((~ops[3]).sum()),
        "edits": N, "hit_edits": n_hit, "hit_pct": round(100 * n_hit / N, 4), "hit_per_day": round(n_hit / c.DAYS, 3),
        "hit_day_max": int(per_day.max()), "hit_day_min": int(per_day.min()),
        "hit_edits_net_shift_nonzero": n_net, "hit_edits_add_delete_cancel": n_hit - n_net,
        "hit_pairs": n_pairs, "hit_pairs_op_later_in_true_time": pair_later, "hit_pairs_op_later_pct": round(100 * pair_later / n_pairs, 4),
        "conflicts_per_day": conf_day, "lost_per_day": lost_day,
        "hit_vs_conflicts": round(n_hit / c.DAYS / conf_day, 4), "hit_vs_lost": round(n_hit / c.DAYS / lost_day, 4),
        "approx_hit_pct": round(approx_pct, 4), "row_mean": round(float(row.mean()), 3)}

# 確かめ1：1日の足し・消しの回数（回数ごとに種1729で生成器を作り直す。20回は主な結果と同じ）
by_n = []
for n_ops in [5, 10, 20, 40]:
    o = draw_ops(np.random.default_rng(SCENE_SEED), n_ops)
    h = int(hit_matrix(o, f["phi"]).any(1).sum())
    lam_n = win * n_ops * (c.N_TERM - 1) / c.N_TERM / c.DAY_SEC * row / c.N_ROWS
    by_n.append({"ops_per_day": n_ops, "hit_edits": h, "hit_pct": round(100 * h / N, 4), "hit_per_day": round(h / c.DAYS, 3),
                 "approx_hit_pct": round(100 * float((1 - np.exp(-lam_n)).mean()), 4), "hit_vs_conflicts": round(h / c.DAYS / conf_day, 4)})
pd.DataFrame(by_n).to_csv(c.RES / "by_ops_per_day.csv", index=False)

# 確かめ2：送る間隔 10・60・300秒（送る時刻のずれは φ×間隔÷60。足し・消しと編集は主な結果のまま）
by_iv = []
for iv in [10.0, 60.0, 300.0]:
    ph = f["phi"] * iv / 60
    h = int(hit_matrix(ops, ph, iv).any(1).sum())
    cd, ld = conflicts_per_day(ph, iv)
    lam_i = (iv + c.DELAY) * OPS_PER_DAY * (c.N_TERM - 1) / c.N_TERM / c.DAY_SEC * row / c.N_ROWS
    by_iv.append({"interval_sec": iv, "hit_edits": h, "hit_pct": round(100 * h / N, 4), "hit_per_day": round(h / c.DAYS, 3),
                  "approx_hit_pct": round(100 * float((1 - np.exp(-lam_i)).mean()), 4),
                  "conflicts_per_day": cd, "lost_per_day": ld, "hit_vs_conflicts": round(h / c.DAYS / cd, 4)})
pd.DataFrame(by_iv).to_csv(c.RES / "by_interval.csv", index=False)

# 確かめ3：足し・消しの置き方を200組（1組目が主な結果。同じ生成器から続けて引く）
sets = [{"set": 1, "hit_edits": n_hit}]
for s in range(2, SETS + 1):
    o = draw_ops(rng)
    sets.append({"set": s, "hit_edits": int(hit_matrix(o, f["phi"]).any(1).sum())})
sd = pd.DataFrame(sets); sd["hit_pct"] = (100 * sd.hit_edits / N).round(4); sd["hit_per_day"] = (sd.hit_edits / c.DAYS).round(3)
sd.to_csv(c.RES / "ops_sets_200.csv", index=False)
q = lambda x, p: float(c.quantile_step(x, p))
sets_sum = {"sets": SETS, "hit_pct_mean": round(float(sd.hit_pct.mean()), 4), "hit_pct_p10": q(sd.hit_pct, 0.1), "hit_pct_p50": q(sd.hit_pct, 0.5),
            "hit_pct_p90": q(sd.hit_pct, 0.9), "hit_pct_min": float(sd.hit_pct.min()), "hit_pct_max": float(sd.hit_pct.max()),
            "hit_per_day_mean": round(float(sd.hit_per_day.mean()), 3), "hit_per_day_min": float(sd.hit_per_day.min()), "hit_per_day_max": float(sd.hit_per_day.max()),
            "ratio_vs_conflicts_min": round(float(sd.hit_per_day.min()) / conf_day, 4), "ratio_vs_conflicts_max": round(float(sd.hit_per_day.max()) / conf_day, 4),
            "sets_ge_2_05pct": int((sd.hit_pct >= 2.05).sum()), "rank_of_main_pct": round(100 * float((sd.hit_edits <= n_hit).mean()), 1)}

# 確かめ4：読み方の違い（企画の確かめの値 2.05% と合わなかったので、ほかの読み方でも数える）
def draw_ops_each(rng, n_ops=OPS_PER_DAY, days=c.DAYS):
    """日ごとに、1回ずつ 時刻 → 端末 → 位置 → 足すか消すか の順に引く読み方"""
    T = np.empty((days, n_ops)); K = np.empty((days, n_ops), int); P = np.empty((days, n_ops), int); A = np.empty((days, n_ops), bool)
    for d in range(days):
        for i in range(n_ops):
            T[d, i] = np.floor(rng.random() * 28800000) / 1000; K[d, i] = rng.integers(0, c.N_TERM)
            P[d, i] = rng.integers(1, c.N_ROWS + 1); A[d, i] = rng.random() < 0.5
    return T, K, P, A


ops_each = draw_ops_each(np.random.default_rng(SCENE_SEED))
h_each = int(hit_matrix(ops_each, f["phi"]).any(1).sum())
readings = [{"reading": "この記事（20回分ずつまとめて引く。ほかの端末の足し・消しだけ）", "hit_edits": n_hit},
            {"reading": "1回ずつ 時刻→端末→位置→足すか消すか の順に引く", "hit_edits": h_each},
            {"reading": "足しと消しが打ち消し合う（上の足し−消しが0）編集を除く", "hit_edits": n_net}]
for r_ in readings:
    r_["hit_pct"] = round(100 * r_["hit_edits"] / N, 4); r_["hit_per_day"] = round(r_["hit_edits"] / c.DAYS, 3)
pd.DataFrame(readings).to_csv(c.RES / "readings.csv", index=False)

# data：場面で足した足し・消し（主な結果の1組）
T, K, P, A = ops
od = pd.DataFrame({"day": np.repeat(np.arange(1, c.DAYS + 1), OPS_PER_DAY), "t": T.ravel(), "time": [c.clock_str(x) for x in T.ravel()],
                   "term": [c.TERM_NAMES[k] for k in K.ravel()], "position": P.ravel(), "op": np.where(A.ravel(), "add", "delete")})
od.to_csv(c.DATA / "row_ops.csv", index=False)

res = {"field_check": fc, "field_check_matches": True, "main": main, "by_ops_per_day": by_n, "by_interval": by_iv, "ops_sets": sets_sum,
       "readings": readings, "author_value_note": "企画の確かめの値（作成者の手元で種1729）は2.05%（1日平均16.4件）"}

# ---- 図 ----
fig, ax = plt.subplots(figsize=(7.2, 4.0))
labs = ["衝突（つながりで1件）", "上書きで消えた編集", "別の行に当たった編集"]
vals = [conf_day, lost_day, n_hit / c.DAYS]
ax.bar(labs, vals, color=[c.GRAY, c.LIGHT, c.ORANGE])
for i, v in enumerate(vals):
    ax.text(i, v + 0.3, f"1日{v:.3f}件", ha="center", va="bottom", fontsize=10)
ax.set_ylim(0, max(vals) * 1.2); ax.set_ylabel("1日あたりの件数（250日の平均）")
ax.set_title("同じ250日で、衝突・消えた編集と、別の行に当たった編集（足し・消し1日20回）")
c.save(fig, "a1729_compare.png", SRC)

fig, ax = plt.subplots(figsize=(7.2, 4.0))
x = np.arange(len(bt))
ax.bar(x, bt.hit_pct, color=c.BLUE, label="数えた割合")
ax.plot(x, bt.approx_pct, color=c.ORANGE, marker="o", lw=1.5, label="式の目安")
ax.set_xticks(x, [r.replace("〜", "〜\n") for r in bt.rows], fontsize=8)
ax.set_ylim(0, max(bt.hit_pct.max(), bt.approx_pct.max()) * 1.2)
ax.set_xlabel("編集した行の番号（200行ずつ）"); ax.set_ylabel("別の行に当たった割合（%）")
ax.set_title("行の番号が大きいほど、上の足し・消しの影響を受けやすい"); ax.legend(frameon=False, loc="upper left")
c.save(fig, "a1729_by_row.png", SRC, y=-0.07)

fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))
bn = pd.DataFrame(by_n)
axs[0].bar(bn.ops_per_day.astype(str), bn.hit_per_day, color=c.ORANGE, label="別の行に当たった編集")
axs[0].axhline(conf_day, color=c.INK, ls="--", lw=1.2, label=f"衝突 1日{conf_day:.3f}件")
for i, v in enumerate(bn.hit_per_day):
    axs[0].text(i, v + 0.5, f"{v:.3f}", ha="center", fontsize=9)
axs[0].set_ylim(0, bn.hit_per_day.max() * 1.2)
axs[0].set_xlabel("1日の足し・消しの回数"); axs[0].set_ylabel("1日あたりの件数"); axs[0].legend(frameon=False, fontsize=8.5, loc="upper left")
axs[0].set_title("足し・消しの回数を変える", fontsize=11)
axs[1].hist(sd.hit_pct, bins=20, color=c.BLUE)
axs[1].axvline(main["hit_pct"], color=c.ORANGE, lw=1.5, label=f"主な結果 {main['hit_pct']:.2f}%")
axs[1].set_xlabel("別の行に当たった編集の割合（%）"); axs[1].set_ylabel("組の数"); axs[1].legend(frameon=False, fontsize=8.5)
axs[1].set_title("足し・消しの置き方を200組引いたとき", fontsize=11)
c.save(fig, "a1729_robust.png", SRC)

run_sec = round(time.time() - t0, 1)  # 所要時間は results に入れない（流し直しで一致させるため）
(c.RES / "a1729_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
print(json.dumps(res, ensure_ascii=False, indent=1, default=float)); print(bt); print(run_sec)
