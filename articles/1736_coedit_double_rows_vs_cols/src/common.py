"""共通：フォント・保存先"""
from pathlib import Path
import logging, warnings
import matplotlib.pyplot as plt
from matplotlib import font_manager
warnings.filterwarnings("ignore")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSans-CJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "IPAexGothic", "Yu Gothic", "Meiryo", "sans-serif"],
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 13,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ROOT = Path(__file__).resolve().parents[1]
DATA, SQL, FIG, RES = ROOT / "data", ROOT / "src", ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
BLUE, ORANGE, GRAY, INK, LIGHT, GREEN = "#2a78d6", "#eb6834", "#a3a29c", "#0b0b0b", "#a9c9ef", "#3aa07a"


def save(fig, name, source, y=-0.02):
    fig.text(0.01, y, source, fontsize=7.5, color=GRAY, ha="left", va="top")
    fig.savefig(FIG / name)
    plt.close(fig)


# ---- 企画78「同時編集の落とし穴」の共通の場（KBRIEF_ALL.md の決まりどおり） ----
import numpy as np

FIELD_SEED = 1725            # 共通の場の種（企画の最初の記事番号）
N_ROWS, N_COLS = 2000, 10    # 表：2,000行×10列
N_TERM = 20                  # 端末 P01〜P20
DAY_SEC = 28800.0            # 9:00〜17:00（9:00 からの秒）
N_DAYS = 250                 # 1組＝250日
EDITS_MEAN = 40              # 端末1台の1日の編集の回数（平均）
INTERVAL = 60.0              # 送る間隔（秒）
DELAY = 0.2                  # 届くまでの時間（秒、一定）
CLOCK_SD = 2.0               # 時計のずれの標準偏差（秒）


def rank_probs(n_rows=N_ROWS, expo=1.0):
    """順位 r（1〜n_rows）の行が r の −expo 乗に比例して選ばれる割合"""
    w = np.arange(1, n_rows + 1, dtype=float) ** (-expo)
    return w / w.sum()


def make_edits(rng, n_term=N_TERM, n_days=N_DAYS, n_rows=N_ROWS, n_cols=N_COLS, expo=1.0, lam=EDITS_MEAN):
    """場の引く順：並べかえ → ずれ φ → 時計のずれ → 250日分の編集（日ごとに端末の順に 回数→時刻→順位→列）。
    日ごとに時刻の順に並べる（同じ時刻なら端末の記号の小さい順）"""
    p = rank_probs(n_rows, expo)
    cdf = p.cumsum(); cdf /= cdf[-1]   # rng.choice(n_rows, m, p=p) と同じ引き方（同じ乱数で同じ値。場の確かめで一致）
    perm = rng.permutation(n_rows)
    phi = rng.random(n_term) * 60
    clock = rng.normal(0, CLOCK_SD, n_term)
    D, K, TMS, R, C = [], [], [], [], []
    for d in range(n_days):
        dk, dt, dr, dc = [], [], [], []
        for k in range(n_term):
            m = int(rng.poisson(lam))
            tms = np.floor(rng.random(m) * 28800000).astype(np.int64)
            rk = cdf.searchsorted(rng.random(m), side="right")   # ＝ rng.choice(n_rows, m, p=p)
            col = rng.integers(0, n_cols, m)
            dk.append(np.full(m, k)); dt.append(tms); dr.append(perm[rk] + 1); dc.append(col)
        dk, dt, dr, dc = map(np.concatenate, (dk, dt, dr, dc))
        o = np.argsort(dt, kind="stable")      # 端末の順につないだので、同じ時刻は端末の記号の小さい順
        D.append(np.full(o.size, d)); K.append(dk[o]); TMS.append(dt[o]); R.append(dr[o]); C.append(dc[o])
    ed = {"day": np.concatenate(D), "term": np.concatenate(K), "tms": np.concatenate(TMS),
          "row": np.concatenate(R), "col": np.concatenate(C)}
    ed["t"] = ed["tms"] / 1000.0
    return {"perm": perm, "phi": phi, "clock": clock, "edits": ed, "n_term": n_term,
            "n_rows": n_rows, "n_cols": n_cols}


def make_field():
    """共通の場（種1725）"""
    return make_edits(np.random.default_rng(FIELD_SEED))


def send_times(phase, interval=INTERVAL):
    """端末の送る時刻：phase、phase＋間隔、…（17:00 より前）と 17:00:00 ちょうど"""
    n = int(np.ceil((DAY_SEC - phase) / interval))
    s = phase + interval * np.arange(n)
    s = s[s < DAY_SEC]
    return np.append(s, DAY_SEC)


def conflicts(fd, interval=INTERVAL, phases=None):
    """衝突の数え方（共通の場の決まり）。返すもの：衝突の組・まとまり（つながりで1件）・消えた編集"""
    ed = fd["edits"]; nt = fd["n_term"]
    if phases is None:
        phases = fd["phi"] * interval / 60.0     # 送る時刻のずれは φk×間隔÷60
    S = [send_times(phases[k], interval) for k in range(nt)]
    # 端末ごとの送る時刻を1列につなぐ（端末 k の時刻に k×10万を足す。1日は 28,800.2 秒より短いので混ざらない）
    flat = np.concatenate([S[k] + k * 1e5 for k in range(nt)])
    raw = np.concatenate(S)
    ends = np.cumsum([s.size for s in S])
    t, term = ed["t"], ed["term"]
    send = raw[np.searchsorted(flat, t + term * 1e5, "left")]   # 送る時刻ちょうどの編集はその回に送る
    arr = send + DELAY
    # 同じセル（同じ日）の編集を本当の時刻の順に（同じ時刻なら端末の記号の小さい順を先）
    key = (ed["day"].astype(np.int64) * fd["n_rows"] + (ed["row"] - 1)) * fd["n_cols"] + ed["col"]
    o = np.argsort(key * 2 ** 31 + ed["tms"] * 64 + term)   # セル→本当の時刻→端末の記号の順（重ならない1つの数にして並べる）
    ks = key[o]
    A, B = [], []
    idx = np.arange(ks.size - 1)
    d = 1
    while idx.size:
        idx = idx[idx + d < ks.size]
        idx = idx[ks[idx + d] == ks[idx]]   # 並んでいるので、d 個先が同じセルなら d−1 個先も同じ
        A.append(o[idx]); B.append(o[idx + d]); d += 1
    a = np.concatenate(A) if A else np.zeros(0, np.int64)
    b = np.concatenate(B) if B else np.zeros(0, np.int64)
    # 別の端末どうしで、時刻の差が 2×間隔＋0.2秒 より小さい組だけを残す（受け取るまでは長くても
    # 送るまでの間隔＋0.2秒＋次に送るまでの間隔なので、これより離れた組は衝突にならない。数を減らすだけ）
    n_same_cell = int((term[a] != term[b]).sum())   # 同じセル・別の端末の編集の組の数（衝突かどうかを問わない）
    keep = (term[a] != term[b]) & (t[b] - t[a] < 2 * interval + DELAY + 1e-6)
    a, b = a[keep], b[keep]
    # b の端末が a を受け取る時刻：b の端末の送る時刻のうち、a が着いた時刻以上で最初のもの（17:00:00 を過ぎれば受け取らない）
    tb = term[b]
    j = np.searchsorted(flat, arr[a] + tb * 1e5, "left")
    ok = j < ends[tb]
    recv = np.full(a.size, np.inf)
    recv[ok] = raw[j[ok]]
    c = t[b] < recv
    a, b = a[c], b[c]
    # 消えた編集：組のうちサーバーに先に着いた方（同じ時刻に着いたら端末の記号の大きい方を後とする）
    a_first = (arr[a] < arr[b]) | ((arr[a] == arr[b]) & (term[a] < term[b]))
    lost_idx = np.unique(np.where(a_first, a, b))
    # つながりで1件（まとまり）
    nodes = np.unique(np.concatenate([a, b]))
    pos = {int(v): i for i, v in enumerate(nodes)}
    par = list(range(nodes.size))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for x, y in zip(a.tolist(), b.tolist()):
        rx, ry = find(pos[x]), find(pos[y])
        if rx != ry:
            par[ry] = rx
    roots = np.array([find(i) for i in range(nodes.size)], dtype=np.int64)
    return {"pair_a": a, "pair_b": b, "nodes": nodes, "roots": roots, "lost": lost_idx,
            "arr": arr, "send": send, "same_cell_pairs": n_same_cell}


def cluster_table(fd, cf):
    """まとまりごと：日・編集の数・端末の数・消えた編集の数・組の数"""
    ed = fd["edits"]
    nodes, roots = cf["nodes"], cf["roots"]
    lost = set(cf["lost"].tolist())
    rows = {}
    for nd, rt in zip(nodes.tolist(), roots.tolist()):
        r = rows.setdefault(rt, {"day": int(ed["day"][nd]), "edits": 0, "terms": set(), "lost": 0, "pairs": 0})
        r["edits"] += 1; r["terms"].add(int(ed["term"][nd])); r["lost"] += nd in lost
    pos = {v: i for i, v in enumerate(nodes.tolist())}
    for x in cf["pair_a"].tolist():
        rows[int(roots[pos[x]])]["pairs"] += 1
    out = sorted(rows.values(), key=lambda r: (r["day"], min(r["terms"])))
    for r in out:
        r["terms"] = len(r["terms"])
    return out


def summarize(fd, cf, n_days=N_DAYS):
    """1日あたりの衝突の件数（まとまり）・組・消えた編集"""
    ed = fd["edits"]
    cl = cluster_table(fd, cf)
    per_day = np.bincount([r["day"] for r in cl], minlength=n_days)
    return {"conflicts": len(cl), "conflicts_per_day": len(cl) / n_days,
            "pairs": int(cf["pair_a"].size), "pairs_per_day": cf["pair_a"].size / n_days,
            "lost": int(cf["lost"].size), "lost_per_day": cf["lost"].size / n_days,
            "per_day": per_day, "clusters": cl, "edits": int(ed["t"].size),
            "same_cell_pairs": cf["same_cell_pairs"], "same_cell_pairs_per_day": cf["same_cell_pairs"] / n_days}


def qpoint(x, q):
    """分位点：小さい順に並べて累積の割合が初めて q 以上になる値"""
    s = np.sort(np.asarray(x))
    i = int(np.ceil(q * s.size)) - 1
    return s[max(i, 0)]


def field_check(fd):
    """共通の場の確かめの値と合うか（合わなければ止める）"""
    ed = fd["edits"]
    cf = conflicts(fd)
    sm = summarize(fd, cf)
    by_terms = {}
    for r in sm["clusters"]:
        by_terms[r["terms"]] = by_terms.get(r["terms"], 0) + 1
    d0 = ed["day"] == 0
    i0 = int(np.nonzero(d0)[0][0])
    chk = {
        "rank1_3_rows": [int(fd["perm"][i] + 1) for i in range(3)],
        "phi_P01_P03": [round(float(x), 4) for x in fd["phi"][:3]],
        "clock_P01_P03": [round(float(x), 4) for x in fd["clock"][:3]],
        "day1_edits": int(d0.sum()),
        "day1_first": {"tms": int(ed["tms"][i0]), "term": f"P{ed['term'][i0] + 1:02d}",
                       "row": int(ed["row"][i0]), "col": int(ed["col"][i0]) + 1},
        "edits_total": sm["edits"], "edits_per_day": sm["edits"] / N_DAYS,
        "conflicts_total": sm["conflicts"], "conflicts_per_day": sm["conflicts_per_day"],
        "lost_per_day": sm["lost_per_day"], "by_terms": {str(k): v for k, v in sorted(by_terms.items())},
        "max_day": int(sm["per_day"].max()), "q90_day": int(qpoint(sm["per_day"], 0.9)),
        "top20_share": float(rank_probs()[:20].sum()),
        "sum_sq_rank_probs": float((rank_probs() ** 2).sum()),
    }
    exp = {"rank1_3_rows": [575, 1886, 400], "phi_P01_P03": [47.6398, 37.4504, 39.8361],
           "clock_P01_P03": [3.0631, -2.4665, 0.086], "day1_edits": 782,
           "day1_first": {"tms": 84033, "term": "P10", "row": 250, "col": 3},
           "edits_total": 199747, "conflicts_total": 733, "by_terms": {"2": 720, "3": 13},
           "max_day": 12, "q90_day": 5}
    ok = all(chk[k] == v for k, v in exp.items()) and round(chk["lost_per_day"], 3) == 2.984 \
        and round(chk["conflicts_per_day"], 3) == 2.932 and round(chk["sum_sq_rank_probs"], 5) == 0.02459
    chk["matches_field_values"] = bool(ok)
    return chk, cf, sm
