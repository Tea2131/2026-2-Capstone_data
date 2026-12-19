"""라벨링 표본 추출 (층화 추출).

사용법:  python src/sample_for_labeling.py

- 게임 2개 × 추천 여부 2개 = 4개 층에서 같은 수(550문장)씩 뽑아 총 2,200문장.
  게임별 데이터 양이 3배 가까이 차이 나므로, 그대로 무작위 추출하면 오버워치 문장이 너무 적어진다.
- 반어·애증형 리뷰(vote_text_mismatch) 문장을 층마다 15%까지 우선 포함한다.
  일반 무작위 추출이면 6~7%라서 모델이 이런 문장을 배울 기회가 적다.
- 한 리뷰에서 최대 2문장까지만 뽑는다 (특정 리뷰에 표본이 쏠리지 않게).
- 표본 안에서 문장이 완전히 같은 것은 1개만 남긴다.
- 각 층에서 50문장씩 총 200문장을 '직접 라벨링'용으로 떼어 둔다. 나머지 2,000문장은 AI 1차 라벨링용.

출력:
    data/labeled/human_200.csv    직접 라벨링할 200문장 (aspect, complaint, memo 칸이 비어 있음)
    data/labeled/ai_2000.csv      AI 1차 라벨링할 2,000문장
    data/labeled/sample_info.json 층별 건수
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "labeled"
SEED = 42
PER_STRATUM = 550
HUMAN_PER_STRATUM = 50
MISMATCH_SHARE = 0.15
MAX_PER_REVIEW = 2

COLS = ["sentence_id", "recommendationid", "game", "sentence", "voted_up", "created_at",
        "playtime_group", "review_bomb_period", "vote_text_mismatch"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(ROOT / "data/cleaned/sentences.csv", dtype={"recommendationid": str})
    s = s.drop_duplicates("sentence")                                    # 같은 문장은 1개만
    s = s.sample(frac=1, random_state=SEED)                              # 섞은 뒤
    s = s.groupby("recommendationid", group_keys=False).head(MAX_PER_REVIEW)  # 리뷰당 최대 2문장

    picked, info = [], {}
    for (game, up), grp in s.groupby(["game", "voted_up"]):
        n_mis = int(PER_STRATUM * MISMATCH_SHARE)
        mis = grp[grp.vote_text_mismatch]
        mis = mis.sample(min(n_mis, len(mis)), random_state=SEED)
        rest = grp.drop(mis.index).sample(PER_STRATUM - len(mis), random_state=SEED)
        part = pd.concat([mis, rest]).sample(frac=1, random_state=SEED)
        part["split"] = "ai"
        part.iloc[:HUMAN_PER_STRATUM, part.columns.get_loc("split")] = "human"
        picked.append(part)
        key = f"{game}_{'추천' if up else '비추천'}"
        info[key] = {"모집단_문장": int(len(grp)), "표본": int(len(part)), "그중_불일치리뷰_문장": int(len(mis))}

    sample = pd.concat(picked)[COLS + ["split"]]
    for c in ["aspect", "complaint", "memo"]:
        sample[c] = ""
    human = sample[sample.split == "human"].sample(frac=1, random_state=SEED).drop(columns="split")
    ai = sample[sample.split == "ai"].sample(frac=1, random_state=SEED).drop(columns="split")
    human.to_csv(OUT / "human_200.csv", index=False, encoding="utf-8-sig")
    ai.to_csv(OUT / "ai_2000.csv", index=False, encoding="utf-8-sig")
    info["합계"] = {"human": int(len(human)), "ai": int(len(ai))}
    (OUT / "sample_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
