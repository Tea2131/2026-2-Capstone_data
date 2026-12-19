"""원본·정제 데이터 EDA 그래프 (보고서 2-3, 3단계용).

사용법:  python src/eda_raw.py
출력:    images/eda_*.png (300dpi), data/cleaned/eda_summary.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "images"
IMG.mkdir(exist_ok=True)

# ── 스타일: 게임 색은 모든 그래프에서 고정 (색은 게임을 따라간다) ──
GAMES = ["ow2", "apex"]
NAME = {"ow2": "오버워치 2", "apex": "에이펙스 레전드"}
COLOR = {"ow2": "#257de0", "apex": "#f47230"}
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


def bar_labels(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=10, color=INK, xytext=(0, 3), textcoords="offset points")


raw = pd.concat([pd.read_csv(ROOT / f"data/raw/{g}_reviews_raw.csv") for g in GAMES], ignore_index=True)
raw["review"] = raw["review"].fillna("").astype(str)
raw["created_at"] = pd.to_datetime(raw["timestamp_created"], unit="s")
raw["month"] = raw["created_at"].dt.to_period("M").dt.to_timestamp()
raw["n_chars"] = raw["review"].str.replace(r"\s", "", regex=True).str.len()
raw["playtime_h"] = raw["playtime_at_review"] / 60
clean = pd.read_csv(ROOT / "data/cleaned/reviews_clean.csv", parse_dates=["created_at"])
sent = pd.read_csv(ROOT / "data/cleaned/sentences.csv")
log = json.loads((ROOT / "data/cleaned/cleaning_log.json").read_text(encoding="utf-8"))
lang = json.loads((ROOT / "data/raw/language_stats.json").read_text(encoding="utf-8"))
summary = {}

# 1. 게임별 리뷰 수와 추천 비율 (원본) ─ 서로 다른 척도라 두 패널로
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
cnt = raw.groupby("game").size().reindex(GAMES)
rec = raw.groupby("game").voted_up.mean().reindex(GAMES) * 100
b = axes[0].bar([NAME[g] for g in GAMES], cnt, color=[COLOR[g] for g in GAMES], width=0.5)
bar_labels(axes[0], b, lambda v: f"{int(v):,}건")
axes[0].set_title("원본 리뷰 수 (스팀 한국어)")
b = axes[1].bar([NAME[g] for g in GAMES], rec, color=[COLOR[g] for g in GAMES], width=0.5)
bar_labels(axes[1], b, lambda v: f"{v:.1f}%")
axes[1].set_ylim(0, 100)
axes[1].set_title("추천 비율")
for ax in axes:
    ax.grid(axis="x", visible=False)
save(fig, "eda_01_counts_recommend.png")
summary["raw_count"] = cnt.to_dict()
summary["raw_recommend_pct"] = rec.round(1).to_dict()

# 2. 월별 리뷰 수 (원본) ─ 게임별 작은 다중 그래프
fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
for ax, g in zip(axes, GAMES):
    m = raw[raw.game == g].groupby("month").size()
    ax.plot(m.index, m.values, color=COLOR[g], lw=2)
    ax.set_title(f"{NAME[g]} 월별 리뷰 수")
    top = m.idxmax()
    ax.annotate(f"{top:%Y-%m} {m.max():,}건", (top, m.max()), xytext=(8, -4),
                textcoords="offset points", fontsize=10, color=INK)
axes[0].axvspan(pd.Timestamp("2023-08-01"), pd.Timestamp("2023-09-01"), color="#e7e7e7", zorder=0)
axes[0].annotate("스팀 출시·리뷰 폭탄", (pd.Timestamp("2023-09-01"), axes[0].get_ylim()[1] * 0.55),
                 xytext=(6, 0), textcoords="offset points", fontsize=10, color=INK2)
save(fig, "eda_02_monthly_reviews.png")

# 3. 월별 비추천 비율 (리뷰 30건 이상인 달만)
fig, ax = plt.subplots(figsize=(11, 4))
for g in GAMES:
    x = raw[raw.game == g].groupby("month").agg(n=("voted_up", "size"), neg=("voted_up", lambda v: 100 * (1 - v.mean())))
    x = x[x.n >= 30]
    ax.plot(x.index, x.neg, color=COLOR[g], lw=2, marker="o", ms=3)
    ax.annotate(NAME[g], (x.index[-1], x.neg.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                color=INK, fontsize=10, va="center")
ax.set_ylim(0, 100)
ax.set_ylabel("비추천 비율 (%)")
ax.set_title("월별 비추천 비율 (리뷰 30건 이상인 달)")
save(fig, "eda_03_monthly_negative.png")

# 4. 리뷰 길이 분포 (공백 제외 글자 수, 로그 축)
fig, ax = plt.subplots(figsize=(10, 4))
bins = np.logspace(0, np.log10(raw.n_chars.max() + 1), 50)
for g in GAMES:
    ax.hist(raw[raw.game == g].n_chars.clip(lower=1), bins=bins, histtype="step", lw=2, color=COLOR[g],
            label=NAME[g], density=True)
ax.set_xscale("log")
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
ax.axvline(10.5, color=INK2, lw=1, ls="--")
short = raw.groupby("game").apply(lambda x: 100 * (x.n_chars <= 10).mean(), include_groups=False)
ax.annotate(f"10자 이하 제거 기준\n(원본의 오버워치 {short['ow2']:.0f}%, 에이펙스 {short['apex']:.0f}%)",
            (11, ax.get_ylim()[1] * 0.8), fontsize=10, color=INK2)
ax.set_xlabel("공백 제외 글자 수 (로그 축)")
ax.set_ylabel("밀도")
ax.set_title("리뷰 길이 분포 (원본)")
ax.legend()
save(fig, "eda_04_length.png")
summary["raw_len_median"] = raw.groupby("game").n_chars.median().to_dict()
summary["raw_le10_pct"] = short.round(1).to_dict()

# 5. 리뷰 작성 시점 플레이 시간 구간별 비율 (RQ3 이용자 구간과 같은 기준)
groups = ["<10h", "10-100h", "100-500h", "500h+"]
gname = {"<10h": "10시간 미만", "10-100h": "10~100시간", "100-500h": "100~500시간", "500h+": "500시간 이상"}
raw["playtime_group"] = pd.cut(raw.playtime_h, [-1, 10, 100, 500, np.inf], right=False, labels=groups)
fig, ax = plt.subplots(figsize=(10, 4))
x = np.arange(len(groups))
w = 0.38
for i, g in enumerate(GAMES):
    share = raw[raw.game == g].playtime_group.value_counts(normalize=True).reindex(groups) * 100
    bars = ax.bar(x + (i - 0.5) * (w + 0.02), share, width=w, color=COLOR[g], label=NAME[g])
    bar_labels(ax, bars, lambda v: f"{v:.0f}%")
ax.set_xticks(x, [gname[g] for g in groups])
ax.set_ylabel("리뷰 비율 (%)")
ax.set_title("리뷰 작성 시점 플레이 시간 구간 (원본)")
ax.grid(axis="x", visible=False)
ax.legend()
save(fig, "eda_05_playtime.png")
summary["raw_playtime_group_pct"] = {g: (raw[raw.game == g].playtime_group.value_counts(normalize=True)
                                          .reindex(groups) * 100).round(1).to_dict() for g in GAMES}
summary["raw_playtime_median_h"] = raw.groupby("game").playtime_h.median().round(1).to_dict()

# 6. 정제 단계별 남은 건수
steps = [k for k in log if k[0].isdigit()]
labels = [s.split("_", 1)[1].replace("_", " ") for s in steps]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, g in zip(axes, GAMES):
    vals = [log[s][g] for s in steps]
    y = np.arange(len(steps))[::-1]
    bars = ax.barh(y, vals, color=COLOR[g], height=0.6)
    for yy, v in zip(y, vals):
        ax.annotate(f"{v:,}", (v, yy), xytext=(4, 0), textcoords="offset points", va="center", fontsize=10)
    ax.set_yticks(y, labels)
    ax.set_title(NAME[g])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.2)
fig.suptitle("정제 단계별 남은 건수 (마지막 줄은 문장 수)", x=0.01, y=1.06, ha="left", fontweight="bold")
save(fig, "eda_06_cleaning_funnel.png")

# 7. 언어 편향: 오버워치 2 언어별 리뷰 수와 부정 비율 / 간체자 리뷰의 월별 집중
bl = lang["by_language"]["ow2"]
langs = ["schinese", "english", "russian", "tchinese", "koreana", "japanese"]
lname = {"schinese": "중국어\n(간체)", "english": "영어", "russian": "러시아어", "tchinese": "중국어\n(번체)",
         "koreana": "한국어", "japanese": "일본어"}
fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
tot = [bl[l]["total"] for l in langs]
neg = [100 * bl[l]["negative"] / bl[l]["total"] for l in langs]
cols = ["#257de0" if l == "koreana" else "#9c9c9c" for l in langs]
b = axes[0].bar([lname[l] for l in langs], tot, color=cols, width=0.6)
bar_labels(axes[0], b, lambda v: f"{int(v):,}")
axes[0].set_title("오버워치 2 언어별 스팀 리뷰 수")
b = axes[1].bar([lname[l] for l in langs], neg, color=cols, width=0.6)
bar_labels(axes[1], b, lambda v: f"{v:.0f}%")
axes[1].set_ylim(0, 100)
axes[1].set_title("언어별 비추천 비율")
for ax in axes:
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="x", labelsize=10)
save(fig, "eda_07_ow2_language_bias.png")

mon = pd.DataFrame({k: {l: v[l]["total"] for l in v} for k, v in lang["ow2_monthly"].items()}).T
mon.index = pd.to_datetime(mon.index)
share = 100 * mon["schinese"] / mon["schinese"].sum()
fig, ax = plt.subplots(figsize=(11, 3.8))
ax.bar(mon.index, share, width=25, color="#9c9c9c")
ax.annotate(f"2023-08 한 달에 간체자 리뷰의 {share.iloc[0]:.0f}%\n({mon['schinese'].iloc[0]:,}건, 비추천 "
            f"{100 * lang['ow2_monthly']['2023-08']['schinese']['negative'] / mon['schinese'].iloc[0]:.0f}%)",
            (mon.index[0], share.iloc[0]), xytext=(14, -30), textcoords="offset points", fontsize=10, color=INK)
ax.set_ylabel("전체 간체자 리뷰 중 비율 (%)")
ax.set_title("오버워치 2 간체자 리뷰의 월별 분포 ─ 출시 직후 리뷰 폭탄에 집중")
ax.grid(axis="x", visible=False)
save(fig, "eda_08_ow2_schinese_monthly.png")
summary["ow2_schinese_2023_08_share_pct"] = round(float(share.iloc[0]), 1)

# 9. 추천 여부와 본문 표현이 어긋나는 리뷰 비율 (정제 후)
fig, ax = plt.subplots(figsize=(7, 4))
mm = clean.groupby("game").vote_text_mismatch.mean().reindex(GAMES) * 100
b = ax.bar([NAME[g] for g in GAMES], mm, color=[COLOR[g] for g in GAMES], width=0.5)
bar_labels(ax, b, lambda v: f"{v:.1f}%")
ax.set_title("추천 여부와 본문 표현이 어긋나는 리뷰 비율")
ax.set_ylabel("정제 후 리뷰 중 비율 (%)")
ax.grid(axis="x", visible=False)
save(fig, "eda_09_vote_text_mismatch.png")
summary["vote_text_mismatch_pct"] = mm.round(1).to_dict()
summary["clean_reviews"] = clean.groupby("game").size().to_dict()
summary["sentences"] = sent.groupby("game").size().to_dict()
summary["sentences_per_review"] = (sent.groupby("game").size() / clean.groupby("game").size()).round(2).to_dict()

(ROOT / "data/cleaned/eda_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float),
                                                    encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=1, default=float))
