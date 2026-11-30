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


# ---- 企画74「重さで数える個数の落とし穴」の共通の場（KBRIEF_ALL.md の決まりどおり） ----
import numpy as np

FIELD_SEED = 1677          # 共通の場を作る乱数の種（企画の最初の記事番号）
SD_A = 0.06                # 部品Aの1個の個体差（g）
N_DEFAULT, M_DEFAULT = 5000, 10
U_TOTAL, U_SAMPLE = 1.0, 0.01   # 全体は1g、見本は0.01g単位で読む


def make_field():
    """共通の場：部品Aのロット20個の平均 → 容器100個 → 部品Bのロット20個 → 部品Cのロット20個（この順）"""
    rng = np.random.default_rng(FIELD_SEED)
    lots_a = 2.00 + 0.02 * rng.standard_normal(20)
    tares = 500 + 5 * rng.standard_normal(100)
    lots_b = 0.50 + 0.005 * rng.standard_normal(20)
    lots_c = 8.00 + 0.08 * rng.standard_normal(20)
    return {"lots_a": lots_a, "tares": tares, "lots_b": lots_b, "lots_c": lots_c}


def field_check(f):
    a = f["lots_a"]
    return {"lots_a_mean": round(float(a.mean()), 6),
            "lightest_lot_1based": int(a.argmin()) + 1, "lightest_lot_g": round(float(a.min()), 6),
            "heaviest_lot_1based": int(a.argmax()) + 1, "heaviest_lot_g": round(float(a.max()), 6),
            "tares_mean": round(float(f["tares"].mean()), 4), "tares_sd_ddof1": round(float(f["tares"].std(ddof=1)), 4),
            "lots_b_mean": round(float(f["lots_b"].mean()), 6), "lots_c_mean": round(float(f["lots_c"].mean()), 6)}


FIELD_EXPECTED = {"lots_a_mean": 1.999633, "lightest_lot_1based": 4, "lightest_lot_g": 1.955359,
                  "heaviest_lot_1based": 5, "heaviest_lot_g": 2.046943, "tares_mean": 499.2621,
                  "tares_sd_ddof1": 5.1817, "lots_b_mean": 0.499831, "lots_c_mean": 8.01257}


def read(x, u):
    """はかりの読み：四捨五入、ちょうど半分はいつも上へ"""
    return np.floor(np.asarray(x) / u + 0.5) * u


def count_from(total_read, tare_label, sample_read, m):
    """個数＝（全体の読み−容器の表示）÷（見本の読み÷m）を、小数第1位で四捨五入した整数（半分は上へ）"""
    return np.floor((np.asarray(total_read) - tare_label) / (np.asarray(sample_read) / m) + 0.5).astype(np.int64)


def metrics(dev, n):
    """ずれの平均・標準偏差（n−1で割る）、|ずれ| の中央値と90%点、|ずれ| が n の1% を超えた回の割合 など"""
    dev = np.asarray(dev, dtype=float)
    a = np.abs(dev)
    return {"mean": float(dev.mean()), "sd": float(dev.std(ddof=1)),
            "abs_median": float(np.quantile(a, 0.5)), "abs_q90": float(np.quantile(a, 0.9)),
            "share_over_1pct": float((a > 0.01 * n).mean()),
            "share_plus_over_1pct": float((dev > 0.01 * n).mean()),
            "share_minus_over_1pct": float((dev < -0.01 * n).mean()),
            "q01": float(np.quantile(dev, 0.01)), "q05": float(np.quantile(dev, 0.05)),
            "q95": float(np.quantile(dev, 0.95)), "q99": float(np.quantile(dev, 0.99)),
            "min": float(dev.min()), "max": float(dev.max()), "reps": int(dev.size)}


def trial_default(rng, lots, n=N_DEFAULT, m=M_DEFAULT, sd=SD_A):
    """1回ごとの既定の流れ：ロット → n個の重さ → 見本m個（重ならない）。容器なし"""
    k = int(rng.integers(0, len(lots)))
    mu = lots[k]
    w = rng.normal(mu, sd, n)
    idx = rng.choice(n, m, replace=False)
    total_r = float(read(w.sum(), U_TOTAL))
    samp_r = float(read(w[idx].sum(), U_SAMPLE))
    c = int(count_from(total_r, 0.0, samp_r, m))
    return {"lot": k + 1, "mu": float(mu), "true_sum": float(w.sum()), "sample_true": float(w[idx].sum()),
            "total_read": total_r, "sample_read": samp_r, "count": c, "dev": c - n}
