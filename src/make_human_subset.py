"""직접 라벨링 대상을 human_200에서 20문장으로 줄인다.

사용법:  python src/make_human_subset.py

- 게임 2개 × 추천 여부 2개 = 4개 층에서 5문장씩 무작위로 뽑는다.
- 나머지 180문장은 AI 라벨(ai_on_human_200.csv)만 갖는다. 학습 데이터에는 AI 라벨로 들어간다.
- 20문장은 일치도를 보기에는 작은 표본이다. kappa의 신뢰구간이 넓다는 점을 보고서 한계에 적을 것.

출력: data/labeled/human_20.csv (aspect, complaint, memo 칸이 비어 있음)
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "data" / "labeled"
SEED = 42
PER_STRATUM = 5


def main():
    h = pd.read_csv(LAB / "human_200.csv", dtype={"sentence_id": str})
    sub = (h.groupby(["game", "voted_up"], group_keys=False)
            .apply(lambda g: g.sample(PER_STRATUM, random_state=SEED), include_groups=True)
            .sample(frac=1, random_state=SEED))
    for c in ["aspect", "complaint", "memo"]:
        sub[c] = ""
    sub.to_csv(LAB / "human_20.csv", index=False, encoding="utf-8-sig")
    print(sub.groupby(["game", "voted_up"]).size().to_string())
    print("합계", len(sub))


if __name__ == "__main__":
    main()
