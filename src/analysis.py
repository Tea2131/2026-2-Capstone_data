"""결과 분석 (보고서 7단계용). KoELECTRA 예측 결과로 두 게임의 불만을 비교한다.

사용법:  python src/analysis.py
입력:    data/predicted/sentences_predicted.csv
출력:    images/res_01~07.png (300dpi), results/analysis_summary.json

분석 질문
  RQ1  두 게임의 불만은 어떤 측면에 몰려 있는가? (전체 기간 / 두 게임 공통 기간)
  RQ2  불만 측면은 시기에 따라 어떻게 바뀌었는가? (반기별)
  RQ3  오버워치 2 출시 직후 리뷰폭탄 기간을 빼도 결론이 같은가?
  RQ4  플레이 시간이 긴 이용자는 무엇에 불만인가?
  RQ5  '추천' 리뷰 안의 불만은 무엇인가?
  + 키워드 네트워크: 게임별 불만 문장의 명사 동시출현

모든 분석 단위는 '문장'이다. 불만 = 불만 모델 예측이 1인 문장.
"""
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from kiwipiepy import Kiwi
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[1]
IMG = ROOT / "images"
GAMES = ["ow2", "apex"]
NAME = {"ow2": "오버워치 2", "apex": "에이펙스 레전드"}
COLOR = {"ow2": "#257de0", "apex": "#f47230"}
ASPECTS = ["과금·수익모델", "게임 시스템·밸런스", "매칭·유저", "서버·기술", "운영·정책", "재미·콘텐츠·기타"]
SHORT = ["과금", "시스템·밸런스", "매칭·유저", "서버·기술", "운영·정책", "재미·기타"]
INK, INK2 = "#191919", "#666666"
COMMON_START = "2023-08-10"   # 오버워치 2 스팀 출시일 = 두 게임 공통 기간 시작
plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": "#e7e7e7", "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
S = {}


def save(fig, name):
    fig.savefig(IMG / name, facecolor="white")
    plt.close(fig)
    print("saved", name)


def share(d):
    """게임별 불만 문장의 측면 비율(%) 표. index=측면 0~5, columns=게임"""
    return (pd.crosstab(d.pred_aspect, d.game, normalize="columns").reindex(index=range(6), columns=GAMES, fill_value=0) * 100)


def grouped_bars(ax, table, title, fmt=lambda v: f"{v:.0f}", ylabel="불만 문장 중 비율 (%)"):
    x = np.arange(len(table.index))
    w = 0.38
    for i, g in enumerate(GAMES):
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), table[g].values, width=w, color=COLOR[g], label=NAME[g])
        for b in bars:
            ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center",
                        va="bottom", fontsize=9, color=INK, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x, [SHORT[i] for i in table.index])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="x", visible=False)


def chi2(d):
    ct = pd.crosstab(d.pred_aspect, d.game)
    c, p, dof, _ = chi2_contingency(ct)
    n = ct.values.sum()
    v = np.sqrt(c / (n * (min(ct.shape) - 1)))   # Cramér's V: 0~1, 클수록 두 게임 분포 차이가 큼
    return {"chi2": round(float(c), 1), "dof": int(dof), "p": float(p), "cramers_v": round(float(v), 3), "n": int(n)}


df = pd.read_csv(ROOT / "data/predicted/sentences_predicted.csv", dtype={"sentence_id": str})
df["created_at"] = pd.to_datetime(df["created_at"])
df["half"] = df.created_at.dt.year.astype(str) + np.where(df.created_at.dt.month <= 6, "-H1", "-H2")
cmp_ = df[df.pred_complaint == 1]
common = cmp_[cmp_.created_at >= COMMON_START]
S["n_sentences"] = df.game.value_counts().to_dict()
S["n_complaint_sentences"] = cmp_.game.value_counts().to_dict()
S["complaint_rate"] = (df.groupby("game").pred_complaint.mean() * 100).round(1).to_dict()

# ── RQ1. 불만 측면 비교: 전체 기간 vs 공통 기간 ─────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
t_all, t_common = share(cmp_), share(common)
grouped_bars(axes[0], t_all, f"전체 기간 (에이펙스 2020-11~, 오버워치 2023-08~)")
grouped_bars(axes[1], t_common, "공통 기간만 (2023-08-10 이후)", ylabel="")
axes[0].legend(loc="upper left")
for ax in axes:
    ax.tick_params(axis="x", labelsize=10)
fig.suptitle("RQ1. 불만 문장은 어떤 측면에 몰려 있나", x=0.01, y=1.04, ha="left", fontweight="bold", fontsize=14)
save(fig, "res_01_complaint_aspect.png")
S["rq1_share_all"] = t_all.round(1).rename(index=dict(enumerate(ASPECTS))).to_dict()
S["rq1_share_common"] = t_common.round(1).rename(index=dict(enumerate(ASPECTS))).to_dict()
S["rq1_chi2_all"], S["rq1_chi2_common"] = chi2(cmp_), chi2(common)

# ── RQ2. 반기별 불만 측면 비율 ───────────────────────────────────
KEY = [3, 4, 2, 0]   # 서버, 운영, 매칭, 과금
LS = {3: ("-", "o"), 4: ("--", "s"), 2: (":", "^"), 0: ("-.", "D")}
GRAYS = {3: "#191919", 4: "#4a4a4a", 2: "#7a7a7a", 0: "#a8a8a8"}
fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharey=True)
trend = {}
for ax, g in zip(axes, ["apex", "ow2"]):
    d = cmp_[cmp_.game == g]
    tab = pd.crosstab(d.half, d.pred_aspect, normalize="index").reindex(columns=range(6), fill_value=0) * 100
    n = d.half.value_counts().reindex(tab.index)
    tab, n = tab[n >= 80], n[n >= 80]          # 불만 문장 80개 미만 반기는 비율이 불안정해 뺌
    x = np.arange(len(tab))
    for a in KEY:
        ls, mk = LS[a]
        ax.plot(x, tab[a], ls, marker=mk, color=COLOR[g] if a == 3 else GRAYS[a], lw=2, ms=6, label=SHORT[a])
    ax.set_xticks(x, [f"{h}\n(n={v})" for h, v in zip(tab.index, n)], fontsize=8)
    ax.set_ylim(0, 45)
    ax.legend(ncol=4, loc="upper right", fontsize=9)
    ax.set_ylabel("불만 문장 중 비율 (%)")
    ax.set_title(NAME[g])
    trend[g] = tab[KEY].round(1).rename(columns=dict(enumerate(ASPECTS))).to_dict(orient="index")
fig.suptitle("RQ2. 반기별 불만 측면 비율 (불만 문장 80개 이상인 반기만)", x=0.01, y=1.01, ha="left", fontweight="bold", fontsize=14)
fig.tight_layout()
save(fig, "res_02_trend.png")
S["rq2_trend"] = trend

# ── RQ3. 리뷰폭탄 기간 민감도 (오버워치 2) ─────────────────────────
o = cmp_[cmp_.game == "ow2"]
o_all, o_nobomb = o, o[~o.review_bomb_period]
fig, ax = plt.subplots(figsize=(11, 4.4))
tab = pd.DataFrame({
    "포함": o_all.pred_aspect.value_counts(normalize=True).reindex(range(6), fill_value=0) * 100,
    "제외": o_nobomb.pred_aspect.value_counts(normalize=True).reindex(range(6), fill_value=0) * 100,
})
x = np.arange(6)
w = 0.38
for i, (col, c) in enumerate([("포함", COLOR["ow2"]), ("제외", "#9cc3f0")]):
    n = len(o_all) if col == "포함" else len(o_nobomb)
    bars = ax.bar(x + (i - 0.5) * (w + 0.02), tab[col], width=w, color=c, label=f"리뷰폭탄 기간 {col} (불만 {n:,}문장)")
    for b in bars:
        ax.annotate(f"{b.get_height():.1f}", (b.get_x() + b.get_width() / 2, b.get_height()), ha="center",
                    va="bottom", fontsize=9, xytext=(0, 2), textcoords="offset points")
ax.set_xticks(x, SHORT)
ax.set_ylabel("불만 문장 중 비율 (%)")
ax.set_title("RQ3. 오버워치 2 ─ 출시 직후 리뷰폭탄 기간(2023-08-10~08-31)을 빼도 분포가 같은가")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left")
save(fig, "res_03_bomb_sensitivity.png")
bomb = df[(df.game == "ow2")]
S["rq3"] = {
    "share_with": tab["포함"].round(1).rename(index=dict(enumerate(ASPECTS))).to_dict(),
    "share_without": tab["제외"].round(1).rename(index=dict(enumerate(ASPECTS))).to_dict(),
    "complaint_rate_bomb_period": round(float(bomb[bomb.review_bomb_period].pred_complaint.mean() * 100), 1),
    "complaint_rate_other": round(float(bomb[~bomb.review_bomb_period].pred_complaint.mean() * 100), 1),
    "n_sent_bomb_period": int(bomb.review_bomb_period.sum()),
    "max_abs_diff_pp": round(float((tab["포함"] - tab["제외"]).abs().max()), 1),
}

# ── RQ4. 플레이 시간 그룹별 ────────────────────────────────────
PG = ["<10h", "10-100h", "100-500h", "500h+"]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
rq4 = {}
for ax, g in zip(axes, ["apex", "ow2"]):
    d = cmp_[cmp_.game == g]
    tab = pd.crosstab(d.pred_aspect, d.playtime_group, normalize="columns").reindex(index=range(6), columns=PG, fill_value=0) * 100
    n = d.playtime_group.value_counts().reindex(PG, fill_value=0)
    shades = ["#d0d0d0", "#a0a0a0", "#6a6a6a", "#2a2a2a"]
    x = np.arange(6)
    w = 0.2
    for i, pg in enumerate(PG):
        ax.bar(x + (i - 1.5) * (w + 0.01), tab[pg], width=w, color=shades[i], label=f"{pg} (n={n[pg]:,})")
    ax.set_xticks(x, SHORT, fontsize=10)
    ax.set_title(NAME[g])
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=9, title="리뷰 작성 시점 플레이 시간", title_fontsize=9)
    rq4[g] = tab.round(1).rename(index=dict(enumerate(ASPECTS))).to_dict()
    rq4[g + "_complaint_rate"] = (df[df.game == g].groupby("playtime_group").pred_complaint.mean().reindex(PG) * 100).round(1).to_dict()
axes[0].set_ylabel("불만 문장 중 비율 (%)")
fig.suptitle("RQ4. 플레이 시간 그룹별 불만 측면", x=0.01, y=1.04, ha="left", fontweight="bold", fontsize=14)
save(fig, "res_04_playtime.png")
S["rq4"] = rq4

# ── RQ5. 추천 리뷰 안의 불만 ───────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
rq5 = {}
for ax, (vote, title) in zip(axes, [(True, "추천 리뷰 속 불만 문장"), (False, "비추천 리뷰 속 불만 문장")]):
    d = cmp_[cmp_.voted_up == vote]
    t = share(d)
    grouped_bars(ax, t, title + f"  (오버워치 {int((d.game=='ow2').sum()):,} / 에이펙스 {int((d.game=='apex').sum()):,})",
                 ylabel="불만 문장 중 비율 (%)" if vote else "")
    ax.tick_params(axis="x", labelsize=10)
    rq5["추천" if vote else "비추천"] = t.round(1).rename(index=dict(enumerate(ASPECTS))).to_dict()
axes[0].legend(loc="upper left")
fig.suptitle("RQ5. 추천을 누른 이용자는 무엇에 불만인가", x=0.01, y=1.04, ha="left", fontweight="bold", fontsize=14)
save(fig, "res_05_recommended_complaints.png")
rq5["추천_리뷰_불만문장비율"] = (df[df.voted_up].groupby("game").pred_complaint.mean() * 100).round(1).to_dict()
S["rq5"] = rq5

# ── 키워드 네트워크 (불만 문장, 게임별) ─────────────────────────
kiwi = Kiwi()
STOP = {"게임", "겜", "것", "거", "수", "때", "이거", "진짜", "정말", "그냥", "사람", "생각", "좀", "더", "오버워치", "에이펙스",
        "에펙", "옵치", "오버", "워치", "레전드", "에이", "펙스", "저", "나", "너", "우리", "이", "그", "뭐", "왜", "말", "번",
        "정도", "하나", "시간", "지금", "이게", "때문", "자체", "부분", "그거", "이번", "요즘", "개", "판", "중", "등", "안", "제",
        "apex", "legends", "ㅋㅋ", "ㅋㅋㅋ", "문제", "이상", "플레이", "수준", "추천", "시작", "단점", "갓겜"}
# 욕설은 빈도는 높지만 '무엇에' 불만인지 알려 주지 않아 네트워크에서 뺀다 (빈도표 aspect_keywords에는 남김)
PROFANITY = {"새끼", "병신", "시발", "씨발", "쓰레기", "좆", "좆망", "개새끼", "미친", "지랄", "애미", "느금"}


def nouns(s):
    return sorted({t.form.lower() for t in kiwi.tokenize(s) if t.tag in ("NNG", "NNP", "SL")
                   and len(t.form) > 1 and t.form.lower() not in STOP})


TOP_N, TOP_E = 30, 45
fig, axes = plt.subplots(1, 2, figsize=(18, 9))
net = {}
for ax, g in zip(axes, GAMES):
    docs = cmp_[cmp_.game == g].sentence.map(lambda s: [w for w in nouns(s) if w not in PROFANITY])
    freq = pd.Series([w for ws in docs for w in ws]).value_counts()
    top = set(freq.head(TOP_N).index)
    edges = pd.Series([pair for ws in docs for pair in combinations([w for w in ws if w in top], 2)]).value_counts()
    edges = edges.head(TOP_E)   # 게임마다 문장 수가 달라, 고정 임계값 대신 동시출현 상위 45쌍만 연결
    G = nx.Graph()
    G.add_nodes_from(top)
    for (a, b), wgt in edges.items():
        G.add_edge(a, b, weight=int(wgt))
    G.remove_nodes_from([n for n in list(G) if G.degree(n) == 0])
    pos = nx.spring_layout(G, k=1.1, seed=7, weight="weight", iterations=200)
    ew = np.array([G[u][v]["weight"] for u, v in G.edges()])
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.6 + 3.5 * ew / ew.max(), edge_color="#bdbdbd", alpha=0.8)
    sizes = np.array([freq[n] for n in G.nodes()])
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=150 + 2600 * sizes / sizes.max(), node_color=COLOR[g],
                           alpha=0.85, edgecolors="white", linewidths=1.5)
    nx.draw_networkx_labels(G, pos, ax=ax, font_family="Malgun Gothic", font_size=10, font_color=INK)
    ax.set_title(f"{NAME[g]} ─ 불만 문장 {len(docs):,}개", fontsize=14)
    ax.axis("off")
    deg = nx.degree_centrality(G)
    net[g] = {"top_freq": freq.head(15).to_dict(),
              "top_edges": {f"{a}-{b}": int(w) for (a, b), w in edges.head(15).items()},
              "top_degree_centrality": dict(sorted(((k, round(v, 3)) for k, v in deg.items()), key=lambda kv: -kv[1])[:10])}
fig.suptitle(f"불만 문장 키워드 네트워크 ─ 빈도 상위 {TOP_N}개 명사 중 한 문장에 함께 나온 상위 {TOP_E}쌍을 연결 "
             "(원 크기 = 빈도, 선 굵기 = 동시출현 횟수, 욕설 제외)", x=0.01, y=0.98, ha="left", fontweight="bold", fontsize=13)
save(fig, "res_06_keyword_network.png")
S["network"] = net

# ── 측면별 게임 대표 키워드 (불만 문장) ───────────────────────────
rows = []
for a in [0, 2, 3, 4]:
    for g in GAMES:
        d = cmp_[(cmp_.game == g) & (cmp_.pred_aspect == a)].sentence.map(nouns)
        f = pd.Series([w for ws in d for w in ws]).value_counts().head(8)
        rows.append({"측면": ASPECTS[a], "게임": NAME[g], "문장 수": len(d), "상위 명사": ", ".join(f"{w}({c})" for w, c in f.items())})
kw = pd.DataFrame(rows)
kw.to_csv(ROOT / "results" / "aspect_keywords_by_game.csv", index=False, encoding="utf-8-sig")
S["aspect_keywords"] = rows

(ROOT / "results" / "analysis_summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print(json.dumps({k: S[k] for k in ["complaint_rate", "rq1_share_common", "rq1_chi2_all", "rq1_chi2_common", "rq3", "rq5"]},
                 ensure_ascii=False, indent=1, default=str))
print(kw.to_string())
print(json.dumps(S["rq2_trend"], ensure_ascii=False))
print(json.dumps(S["rq4"], ensure_ascii=False))
