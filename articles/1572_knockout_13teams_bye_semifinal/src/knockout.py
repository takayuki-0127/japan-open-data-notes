"""1回負けたら終わりの組み合わせ表を、大会をまとめて流す（企画65の共通の場）"""
import numpy as np


def play_bracket(slots, strength, rng):
    """slots: (大会の数, 枠の数) のチームの番号（空きの枠は -1）。strength: (大会の数, チームの数)。
    返すもの：回ごとの (a, b, 勝ったチーム, 試合をしたか) のリスト。
    1試合は、強さの差 d から強い方が 1/(1+exp(-d)) で勝つ。相手が空きの枠なら試合をせずに進む。"""
    n = slots.shape[0]
    rows = np.arange(n)[:, None]
    cur = slots.copy()
    rounds = []
    while cur.shape[1] > 1:
        a, b = cur[:, 0::2], cur[:, 1::2]
        sa = np.where(a >= 0, strength[rows, np.maximum(a, 0)], 0.0)
        sb = np.where(b >= 0, strength[rows, np.maximum(b, 0)], 0.0)
        p_a = 1.0 / (1.0 + np.exp(-(sa - sb)))
        u = rng.random(a.shape)
        win = np.where(a < 0, b, np.where(b < 0, a, np.where(u < p_a, a, b)))
        played = (a >= 0) & (b >= 0)
        rounds.append((a, b, win, played))
        cur = win
    return rounds


def true_rank(strength):
    """強さの順位（1がいちばん強い）"""
    order = np.argsort(-strength, axis=1)
    rank = np.empty_like(order)
    n, t = strength.shape
    rank[np.arange(n)[:, None], order] = np.arange(1, t + 1)[None, :]
    return rank
