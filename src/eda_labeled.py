"""학습 데이터(라벨 데이터) EDA 그래프 (보고서 5단계용).

사용법:  python src/eda_labeled.py
입력:    data/labeled/labeled_all.csv
출력:    images/train_*.png (300dpi), data/labeled/eda_labeled_summary.json

게임별 분포 비교는 무작위 표본(sample_source='random', 2,200문장)만 쓴다.
과금 보충 표본 200문장은 단어로 미리 고른 것이라 분포 비교에 넣으면 과금 비율이 부풀려진다.
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from kiwipiepy import Kiwi
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "images"
GAMES = ["ow2", "apex"]
NAME = {"ow2": "오버워치 2", "apex": "에이펙스 레전드"}
COLOR = {"ow2": "#257de0", "apex": "#f47230"}
NEUTRAL = "#6a6a6a"
ASPECTS = ["과금·수익모델", "게임 시스템·밸런스", "매칭·유저", "서버·기술", "운영·정책", "재미·콘텐츠·기타"]
SHORT = ["과금", "시스템·밸런스", "매칭·유저", "서버·기술", "운영·정책", "재미·기타"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False,
    "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(IMG / name, facecolor="white")
    plt.close(fig)
    print("saved", name)


def labels_on(ax, bars, fmt, inside=False):
    for b in bars:
        h = b.get_height()
        if h <= 0:
            continue
        ax.annotate(fmt(h), (b.get_x() + b.get_width() / 2, h), ha="center", va="bottom",
                    fontsize=9, color=INK, xytext=(0, 2), textcoords="offset points")


def grouped(ax, table, fmt, ylabel, title):
    """table: index=측면(0~5), columns=게임. 게임별 막대를 나란히."""
    x = np.arange(len(table.index))
    w = 0.38
    for i, g in enumerate(GAMES):
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), table[g].values, width=w, color=COLOR[g], label=NAME[g])
        labels_on(ax, bars, fmt)
    ax.set_xticks(x, [SHORT[i] for i in table.index])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)


df = pd.read_csv(ROOT / "data/labeled/labeled_all.csv", dtype={"sentence_id": str})
rnd = df[df.sample_source == "random"]
S = {"n_all": int(len(df)), "n_random": int(len(rnd))}

# 1. 측면 클래스 분포 (전체 2,400: 무작위 + 과금 보충)
fig, ax = plt.subplots(figsize=(10, 4.2))
cnt_r = rnd.aspect.value_counts().reindex(range(6), fill_value=0)
cnt_t = df[df.sample_source == "targeted"].aspect.value_counts().reindex(range(6), fill_value=0)
x = np.arange(6)
ax.bar(x, cnt_r, color=NEUTRAL, width=0.6, label="무작위 층화 표본")
b = ax.bar(x, cnt_t, bottom=cnt_r, color="#b9b9b9", width=0.6, label="과금 보충 표본", edgecolor="white", linewidth=1)
for xi, tot in zip(x, cnt_r + cnt_t):
    ax.annotate(f"{tot:,}", (xi, tot), ha="center", va="bottom", fontsize=10, xytext=(0, 3), textcoords="offset points")
ax.set_xticks(x, SHORT)
ax.set_ylabel("문장 수")
ax.set_title(f"측면 라벨 분포 (학습 데이터 전체 {len(df):,}문장)")
ax.grid(axis="x", visible=False)
ax.legend()
save(fig, "train_01_aspect_dist.png")
S["aspect_counts_all"] = {ASPECTS[i]: int(v) for i, v in (cnt_r + cnt_t).items()}

# 2. 게임별 측면 비율: 전체 문장 vs 불만 문장 (무작위 표본) ─ RQ1 미리보기
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
pct_all = pd.crosstab(rnd.aspect, rnd.game, normalize="columns")[GAMES] * 100
cmp_ = rnd[rnd.complaint == 1]
pct_cmp = pd.crosstab(cmp_.aspect, cmp_.game, normalize="columns")[GAMES] * 100
grouped(axes[0], pct_all, lambda v: f"{v:.0f}", "게임 안에서의 비율 (%)", "전체 문장의 측면 비율")
grouped(axes[1], pct_cmp, lambda v: f"{v:.0f}", "", "불만 문장만의 측면 비율")
axes[0].legend()
for ax in axes:
    ax.tick_params(axis="x", labelsize=10)
save(fig, "train_02_game_aspect.png")
S["aspect_pct_all"] = pct_all.round(1).rename(index=dict(enumerate(ASPECTS))).to_dict()
S["aspect_pct_complaint"] = pct_cmp.round(1).rename(index=dict(enumerate(ASPECTS))).to_dict()

# 3. 리뷰 추천 여부별 '불만 문장' 비율 (무작위 표본)
fig, ax = plt.subplots(figsize=(8, 4.2))
t = rnd.groupby(["game", "voted_up"]).complaint.mean().unstack() * 100
x = np.arange(2)
w = 0.38
for i, g in enumerate(GAMES):
    bars = ax.bar(x + (i - 0.5) * (w + 0.02), t.loc[g, [True, False]].values, width=w, color=COLOR[g], label=NAME[g])
    labels_on(ax, bars, lambda v: f"{v:.0f}%")
ax.set_xticks(x, ["추천 리뷰의 문장", "비추천 리뷰의 문장"])
ax.set_ylim(0, 100)
ax.set_ylabel("불만 문장 비율 (%)")
ax.set_title("추천 리뷰에도 불만 문장이 많다")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left")
save(fig, "train_03_vote_vs_complaint.png")
S["complaint_pct_by_vote"] = {g: {("추천" if k else "비추천"): round(float(v), 1) for k, v in t.loc[g].items()} for g in GAMES}

# 4. 측면별 불만 비율 (무작위 표본)
fig, ax = plt.subplots(figsize=(11, 4.2))
cr = rnd.groupby(["aspect", "game"]).complaint.mean().unstack()[GAMES] * 100
grouped(ax, cr, lambda v: f"{v:.0f}%", "불만 문장 비율 (%)", "측면별 불만 문장 비율")
ax.set_ylim(0, 110)
ax.legend(loc="upper left", ncol=2)
save(fig, "train_04_complaint_by_aspect.png")
S["complaint_pct_by_aspect"] = cr.round(1).rename(index=dict(enumerate(ASPECTS))).to_dict()

# 5. KoELECTRA 토큰 수 분포 → max_length 근거
tok = AutoTokenizer.from_pretrained("monologg/koelectra-base-v3-discriminator")
df["n_tokens"] = df.sentence.map(lambda s: len(tok.tokenize(s)) + 2)   # [CLS], [SEP] 포함
p95, p99, mx = np.percentile(df.n_tokens, 95), np.percentile(df.n_tokens, 99), df.n_tokens.max()
fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(df.n_tokens, bins=range(0, int(mx) + 4, 2), color=NEUTRAL)
for v, lab in [(p95, "95%"), (p99, "99%")]:
    ax.axvline(v, color=INK2, ls="--", lw=1)
    ax.annotate(f"{lab} = {v:.0f}토큰", (v, ax.get_ylim()[1] * (0.9 if lab == "95%" else 0.75)),
                xytext=(4, 0), textcoords="offset points", fontsize=10, color=INK)
over128 = (df.n_tokens > 128).mean() * 100
ax.set_xlabel("문장당 토큰 수 (KoELECTRA 토크나이저, [CLS]·[SEP] 포함)")
ax.set_ylabel("문장 수")
ax.set_title(f"토큰 수 분포 ─ 128토큰을 넘는 문장 {over128:.1f}%")
ax.grid(axis="x", visible=False)
save(fig, "train_05_token_length.png")
S["tokens"] = {"median": float(df.n_tokens.median()), "p95": float(p95), "p99": float(p99), "max": int(mx),
               "over_64_pct": round(float((df.n_tokens > 64).mean() * 100), 1),
               "over_128_pct": round(float(over128), 1)}
S["tokens_by_aspect_median"] = df.groupby("aspect_name").n_tokens.median().to_dict()

# 6. 측면별 상위 키워드 (명사, TF-IDF) ─ 라벨 정의가 지켜졌는지 점검
kiwi = Kiwi()
STOP = {"게임", "겜", "것", "거", "수", "때", "이거", "진짜", "정말", "그냥", "사람", "생각", "좀", "더", "오버워치", "에이펙스",
        "에펙", "옵치", "오버", "워치", "레전드", "에이", "펙스", "저", "나", "너", "우리", "이", "그", "뭐", "왜", "말", "번"}


def nouns(s):
    return " ".join(t.form for t in kiwi.tokenize(s) if t.tag in ("NNG", "NNP", "SL") and len(t.form) > 1
                    and t.form.lower() not in STOP)


df["nouns"] = df.sentence.map(nouns)
# 점수 = (그 측면에서 단어가 나온 문장 수) × (그 단어가 나온 전체 문장 중 그 측면의 비율)
#      = 측면 안에서 자주 나오면서, 그 측면에 몰려 있는 단어일수록 높다.
# 한 문장 안의 반복(도배)은 1번으로 세고, 전체에서 5문장 미만에 나온 단어는 뺀다.
sets = df.nouns.str.split().map(set)
rows_ = [(a, w) for a, ws in zip(df.aspect, sets) for w in ws]
dfw = pd.DataFrame(rows_, columns=["aspect", "word"])
cnt = pd.crosstab(dfw.word, dfw.aspect).reindex(columns=range(6), fill_value=0)
cnt = cnt[cnt.sum(axis=1) >= 5]
score = cnt * cnt.div(cnt.sum(axis=1), axis=0)
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
top = {}
for i, ax in enumerate(axes.flat):
    s = score[i].sort_values(ascending=False).head(8)[::-1]
    ax.barh(s.index, cnt.loc[s.index, i], color=NEUTRAL, height=0.6)
    for yy, (w, v) in enumerate(cnt.loc[s.index, i].items()):
        share = cnt.loc[w, i] / cnt.loc[w].sum() * 100
        ax.annotate(f"{v} ({share:.0f}%)", (v, yy), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set_title(ASPECTS[i], fontsize=12)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlim(0, cnt.loc[s.index, i].max() * 1.35)
    top[ASPECTS[i]] = list(s.index[::-1])
fig.suptitle("측면별 상위 키워드 ─ 막대 = 그 단어가 나온 문장 수, 괄호 = 그 단어가 이 측면에 몰린 비율",
             x=0.01, y=1.02, ha="left", fontweight="bold")
fig.tight_layout()
save(fig, "train_06_keywords.png")
S["top_keywords"] = top

(ROOT / "data/labeled/eda_labeled_summary.json").write_text(
    json.dumps(S, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps(S, ensure_ascii=False, indent=1, default=float))
