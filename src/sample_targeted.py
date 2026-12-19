"""소수 클래스(과금·수익모델) 보충 표본 추출.

1차 무작위 층화 표본 2,200문장에서 과금 라벨이 79문장(3.6%)뿐이라, 모델이 이 클래스를
배우기 어렵다. 과금 관련 단어가 들어간 문장을 게임별 100개씩 추가로 뽑아 AI 라벨링한다.

주의: 단어로 미리 골랐으므로 이 문장들은 모집단 분포를 대표하지 않는다.
      sample_source='targeted'로 표시해, 학습에는 쓰고 '라벨 분포 비교(학습 데이터 EDA)'에서는 뺀다.
      단어가 들어갔다고 라벨이 과금으로 정해지는 것은 아니다(라벨은 문장을 읽고 판단).

출력: data/labeled/targeted_200.csv, data/labeled/ai_chunks/chunk_10.tsv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "data" / "labeled"
SEED = 42
PER_GAME = 100
MONEY = r"스킨|현질|과금|배틀 ?패스|시즌 ?패스|가격|결제|코인|상점|가챠|뽑기|상자|번들|유료|돈|원짜리|만원|창렬"


def main():
    s = pd.read_csv(ROOT / "data/cleaned/sentences.csv", dtype={"recommendationid": str})
    used = pd.concat([pd.read_csv(LAB / f, dtype={"sentence_id": str}) for f in ["human_200.csv", "ai_2000.csv"]])
    pool = s[~s.sentence_id.isin(used.sentence_id) & ~s.sentence.isin(used.sentence)].drop_duplicates("sentence")
    pool = pool[pool.sentence.str.contains(MONEY, regex=True)]
    pool = pool.sample(frac=1, random_state=SEED).groupby("recommendationid", group_keys=False).head(1)
    part = pool.groupby("game", group_keys=False).apply(lambda g: g.sample(PER_GAME, random_state=SEED))
    cols = ["sentence_id", "recommendationid", "game", "sentence", "voted_up", "created_at",
            "playtime_group", "review_bomb_period", "vote_text_mismatch"]
    out = part[cols].copy()
    print("후보 문장:", pool.groupby("game").size().to_dict(), "→ 추출:", out.groupby("game").size().to_dict())
    out.to_csv(LAB / "targeted_200.csv", index=False, encoding="utf-8-sig")
    t = out[["sentence_id", "game", "sentence"]].sample(frac=1, random_state=SEED)
    t["sentence"] = t["sentence"].str.replace(r"[\t\r\n]+", " ", regex=True)
    t.to_csv(LAB / "ai_chunks" / "chunk_10.tsv", sep="\t", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
