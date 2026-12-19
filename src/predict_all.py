"""학습한 두 KoELECTRA 모델로 정제된 전체 문장(25,306개)의 측면과 불만 여부를 예측한다.

사용법:  python src/predict_all.py
입력:    data/cleaned/sentences.csv, models/koelectra_aspect, models/koelectra_complaint
출력:    data/predicted/sentences_predicted.csv
         (원래 열 + pred_aspect, pred_aspect_name, pred_aspect_prob, pred_complaint, pred_complaint_prob, in_labeled_set)

- 라벨링에 쓴 2,400문장도 예측값을 함께 둔다. in_labeled_set 열로 구분해, 분석할 때 빼거나 넣고 비교할 수 있다.
- prob는 모델이 고른 클래스의 softmax 확률이다. 낮은 문장(예: 0.5 미만)은 애매한 문장으로 볼 수 있다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import ElectraForSequenceClassification, ElectraTokenizer, logging

ROOT = Path(__file__).resolve().parents[1]
ASPECTS = ["과금·수익모델", "게임 시스템·밸런스", "매칭·유저", "서버·기술", "운영·정책", "재미·콘텐츠·기타"]
BATCH = 64


def predict(task, texts, device):
    path = ROOT / "models" / f"koelectra_{task}"
    tok = ElectraTokenizer.from_pretrained(path)
    model = ElectraForSequenceClassification.from_pretrained(path).to(device).eval()
    preds, probs = [], []
    for i in tqdm(range(0, len(texts), BATCH), desc=task):
        enc = tok(texts[i:i + BATCH], truncation=True, max_length=128, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            p = torch.softmax(model(**enc).logits, dim=1).cpu().numpy()
        preds.extend(p.argmax(1))
        probs.extend(p.max(1))
    return np.array(preds), np.array(probs)


def main():
    logging.set_verbosity_error()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(ROOT / "data/cleaned/sentences.csv", dtype={"sentence_id": str, "recommendationid": str})
    texts = df["sentence"].str.replace(r"[\t\r\n]+", " ", regex=True).tolist()
    df["pred_aspect"], df["pred_aspect_prob"] = predict("aspect", texts, device)
    df["pred_aspect_name"] = df["pred_aspect"].map(dict(enumerate(ASPECTS)))
    df["pred_complaint"], df["pred_complaint_prob"] = predict("complaint", texts, device)
    labeled = pd.read_csv(ROOT / "data/labeled/labeled_all.csv", dtype={"sentence_id": str}, usecols=["sentence_id"])
    df["in_labeled_set"] = df["sentence_id"].isin(set(labeled["sentence_id"]))
    out = ROOT / "data" / "predicted"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "sentences_predicted.csv", index=False, encoding="utf-8-sig")
    print(len(df), "문장 예측 완료")
    print(pd.crosstab(df.pred_aspect_name, df.game, normalize="columns").round(3))
    print(df.groupby("game").pred_complaint.mean().round(3))


if __name__ == "__main__":
    main()
