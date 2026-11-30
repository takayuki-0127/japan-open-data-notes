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
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

FIELD_SEED = 1725          # 共通の場を作る乱数の種（企画の最初の記事番号）
N_ROWS, N_COLS, N_TERM = 2000, 10, 20
DAY_SEC = 28800.0          # 9:00〜17:00 の秒（中では 9:00 からの秒）
INTERVAL = 60.0            # 送る間隔（秒）
DELAY = 0.2                # 届くまでの時間（秒、一定）
DAYS = 250                 # 1組＝250日
EDIT_MEAN = 40             # 1台・1日の編集の回数の平均（分散が平均と等しい数え上げの分布）
CLOCK_SD = 2.0             # 時計のずれの標準偏差（秒）
TERM_NAMES = [f"P{k + 1:02d}" for k in range(N_TERM)]


def rank_share(n_rows=N_ROWS, a=1.0):
    """よく書き換えられる順位 r の行が選ばれる割合（r の −a 乗に比例）"""
    w = np.arange(1, n_rows + 1, dtype=float) ** (-a)
    return w / w.sum()


def make_field(seed=FIELD_SEED, n_term=N_TERM, n_rows=N_ROWS, a=1.0, days=DAYS, n_cols=N_COLS):
    """場（種1725）：並べかえ → 送る時刻のずれ φ → 時計のずれ → 250日分の編集（日ごとに P01→P20 の順に
    回数 → 時刻 → 行の順位 → 列）。日ごとに時刻の順に並べる（同じ時刻なら端末の記号の小さい順）"""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_rows)
    phi = rng.random(n_term) * 60
    clock = rng.normal(0, CLOCK_SD, n_term)
    p = rank_share(n_rows, a)
    D, K, T, R, C = [], [], [], [], []
    for d in range(days):
        dk, dt, dr, dc = [], [], [], []
        for k in range(n_term):
            m = rng.poisson(EDIT_MEAN)
            dt.append(np.floor(rng.random(m) * 28800000) / 1000)
            dr.append(rng.choice(n_rows, m, p=p))
            dc.append(rng.integers(0, n_cols, m))
            dk.append(np.full(m, k))
        dk, dt, dr, dc = map(np.concatenate, (dk, dt, dr, dc))
        o = np.lexsort((dk, dt))
        D.append(np.full(len(o), d + 1)); K.append(dk[o]); T.append(dt[o]); R.append(dr[o]); C.append(dc[o])
    D, K, T, R, C = map(np.concatenate, (D, K, T, R, C))
    e = pd.DataFrame({"day": D, "term": K, "t": T, "rank": R + 1, "row": perm[R] + 1, "col": C + 1})
    return {"perm": perm, "phi": phi, "clock": clock, "edits": e, "a": a, "n_rows": n_rows, "n_cols": n_cols}


def send_time(phase, x, interval=INTERVAL):
    """x 以上でいちばん早い送る時刻（φ＋間隔×j、または 17:00:00）。x が 17:00 より後なら inf（その日は受け取らない）"""
    j = np.maximum(0, np.ceil((x - phase) / interval))
    s = phase + interval * j
    s = np.where(s >= DAY_SEC, DAY_SEC, s)
    return np.where(x > DAY_SEC, np.inf, s)


def cell_of(e, n_cols=N_COLS):
    return (e.row.values - 1) * n_cols + (e.col.values - 1)


def same_cell_pairs(day, cell):
    """同じ日・同じセルの編集の組（a が日の中の並びで先）。編集の添字の組を返す"""
    key = day.astype(np.int64) * 10**8 + cell
    o = np.argsort(key, kind="stable")
    ks = key[o]
    start = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]
    size = np.diff(np.r_[start, len(ks)])
    gid = np.repeat(np.arange(len(start)), size)
    pos = np.arange(len(ks))
    later = start[gid] + size[gid] - pos - 1
    a_pos = np.repeat(pos, later)
    first = np.repeat(np.cumsum(later) - later, later)
    b_pos = a_pos + 1 + (np.arange(len(a_pos)) - first)
    return o[a_pos], o[b_pos]


def arrival(e, phase, interval=INTERVAL):
    """サーバーに着く時刻＝送った時刻＋0.2秒"""
    return send_time(phase[e.term.values], e.t.values, interval) + DELAY


def conflict_pairs(e, phase, interval=INTERVAL, n_cols=N_COLS, pairs=None):
    """衝突の組：同じセルの別の端末の編集 a（先）・b（後）で、b の端末が a を受け取った時刻より前に b を書き換えたもの"""
    term = e.term.values; t = e.t.values
    arr = arrival(e, phase, interval)
    a, b = same_cell_pairs(e.day.values, cell_of(e, n_cols)) if pairs is None else pairs
    keep = term[a] != term[b]
    a, b = a[keep], b[keep]
    recv = send_time(phase[term[b]], arr[a], interval)
    hit = t[b] < recv
    return a[hit], b[hit], arr


def components(a, b, term):
    """衝突の組でつながる編集のまとまり（1件）。まとまりごとの編集の数・端末の数"""
    nodes = np.unique(np.r_[a, b])
    ia = np.searchsorted(nodes, a); ib = np.searchsorted(nodes, b)
    g = coo_matrix((np.ones(len(a)), (ia, ib)), shape=(len(nodes), len(nodes)))
    _, lab = connected_components(g, directed=False)
    df = pd.DataFrame({"idx": nodes, "comp": lab, "term": term[nodes]})
    return df.groupby("comp").agg(first=("idx", "min"), n_edits=("idx", "size"), n_term=("term", "nunique")).reset_index(drop=True)


def lost_edits(a, b, arr, term):
    """衝突の組のうち、サーバーに先に着いた方（同じ時刻なら端末の記号の小さい方）が消える。1つの編集は1件"""
    a_first = (arr[a] < arr[b]) | ((arr[a] == arr[b]) & (term[a] < term[b]))
    return np.unique(np.where(a_first, a, b))


FIELD_EXPECTED = {"rank1_3_rows": [575, 1886, 400], "phi_1_3": [47.6398, 37.4504, 39.8361],
                  "clock_1_3": [3.0631, -2.4665, 0.086], "day1_edits": 782,
                  "first_edit": {"time": "9:01:24.033", "term": "P10", "row": 250, "col": 3},
                  "edits_total": 199747, "edits_per_day": 798.99,
                  "conflicts_total": 733, "conflicts_per_day": 2.932, "lost_per_day": 2.984,
                  "overlap_terms": {"2": 720, "3": 13}, "conflicts_max_day": 12, "conflicts_p90_day": 5}


def clock_str(sec):
    h = 9 + int(sec // 3600); m = int(sec % 3600 // 60); s = sec - 3600 * (h - 9) - 60 * m
    return f"{h}:{m:02d}:{s:06.3f}"


def quantile_step(x, q):
    """小さい順に並べて累積の割合が初めて q 以上になる値（補間しない）"""
    x = np.sort(np.asarray(x)); return x[int(np.ceil(q * len(x))) - 1]


def field_check(f):
    e = f["edits"]; term = e.term.values
    a, b, arr = conflict_pairs(e, f["phi"])
    comp = components(a, b, term)
    per_day = np.bincount(e.day.values[comp["first"].values], minlength=DAYS + 1)[1:]
    d1 = e[e.day == 1]; e0 = d1.iloc[0]
    return {"rank1_3_rows": [int(x) + 1 for x in f["perm"][:3]],
            "phi_1_3": [round(float(x), 4) for x in f["phi"][:3]],
            "clock_1_3": [round(float(x), 4) for x in f["clock"][:3]],
            "day1_edits": int(len(d1)),
            "first_edit": {"time": clock_str(float(e0.t)), "term": TERM_NAMES[int(e0.term)], "row": int(e0.row), "col": int(e0.col)},
            "edits_total": int(len(e)), "edits_per_day": round(len(e) / DAYS, 2),
            "conflicts_total": int(len(comp)), "conflicts_per_day": round(len(comp) / DAYS, 3),
            "lost_per_day": round(len(lost_edits(a, b, arr, term)) / DAYS, 3),
            "overlap_terms": {str(k): int(v) for k, v in comp.n_term.value_counts().sort_index().items()},
            "conflicts_max_day": int(per_day.max()), "conflicts_p90_day": int(quantile_step(per_day, 0.9))}


def write_field_data(f):
    """data/：端末（φ・時計のずれ）、行の順位と割合、1日目の編集"""
    pd.DataFrame({"term": TERM_NAMES, "send_phase_sec": f["phi"].round(6), "clock_offset_sec": f["clock"].round(6)}).to_csv(DATA / "terminals.csv", index=False)
    pd.DataFrame({"rank": np.arange(1, N_ROWS + 1), "row": f["perm"] + 1, "share": rank_share().round(10)}).to_csv(DATA / "rows_by_rank.csv", index=False)
    d1 = f["edits"][f["edits"].day == 1].copy()
    d1["term"] = [TERM_NAMES[k] for k in d1.term]; d1["time"] = [clock_str(x) for x in d1.t]
    d1[["day", "time", "t", "term", "rank", "row", "col"]].to_csv(DATA / "edits_day001.csv", index=False)
