"""KoELECTRA 문장 분류 학습 (수업 코드 MobileBERT-FineTune.py를 바탕으로 수정).

사용법:
    python src/train_koelectra.py aspect        # 측면 6클래스
    python src/train_koelectra.py complaint     # 불만 여부 2클래스
    python src/train_koelectra.py aspect 10 5e-5   # 에폭 수, 학습률 지정 (기본은 수업 코드 값 4, 2e-5)

수업 코드에서 바꾼 점 (나머지 흐름·변수 이름·하이퍼파라미터는 수업 코드 그대로):
    [변경1] 모델: MobileBERT(영어) → KoELECTRA (monologg/koelectra-base-v3-discriminator, 한국어)
    [변경2] 데이터: imdb csv 한 개를 8:2로 나누던 것을 → 미리 나눠 둔 train/dev/test 파일을 읽음
            (src/build_train_data.py, 8:1:1 층화 분할). test는 학습·모델 선택에 쓰지 않고 마지막에 한 번만 평가.
    [변경3] max_length 512 → 128 (학습 데이터 EDA: 128토큰을 넘는 문장 0.2%)
    [변경4] num_labels 2 → 과업에 따라 6 또는 2
    [변경5] 에폭마다 검증 손실(valid loss)도 계산하고, 손실·정확도를 CSV와 그래프로 저장
    [변경6] 학습 후 test 정확도·macro F1·혼동행렬 저장 (클래스 불균형이 있어 정확도만으로는 부족)
    [변경7] torch.nn.utils.clip_grad_norm → clip_grad_norm_ (이름만 바뀐 최신 함수), 재현을 위해 시드 고정

출력:
    models/koelectra_{task}/                   학습된 모델과 토크나이저
    results/train_{task}_epochs.csv            에폭별 학습 손실·검증 손실·학습 정확도·검증 정확도
    results/test_{task}_report.json            test 정확도, macro F1, 클래스별 정밀도·재현율, 혼동행렬
    images/model_{task}_curve.png              에폭별 손실·정확도 그래프
    images/model_{task}_confusion.png          test 혼동행렬
"""
import json
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup, logging
from transformers import ElectraForSequenceClassification, ElectraTokenizer   # [변경1]

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "monologg/koelectra-base-v3-discriminator"
LABEL_NAMES = {
    "aspect": ["과금·수익모델", "게임 시스템·밸런스", "매칭·유저", "서버·기술", "운영·정책", "재미·콘텐츠·기타"],
    "complaint": ["불만 아님", "불만"],
}
SEED = 2026


def make_loader(tokenizer, df, batch_size, train):
    inputs = tokenizer(list(df["document"].values), truncation=True, max_length=128,   # [변경3]
                       add_special_tokens=True, padding="max_length")
    data = TensorDataset(torch.tensor(inputs["input_ids"]), torch.tensor(inputs["attention_mask"]),
                         torch.tensor(df["label"].values))
    sampler = RandomSampler(data) if train else SequentialSampler(data)
    return DataLoader(data, sampler=sampler, batch_size=batch_size)


def evaluate(model, loader, device, desc):
    """정확도와 평균 손실, 예측값을 돌려준다 (수업 코드의 평가 반복문을 함수로 묶음)."""
    model.eval()
    preds_all, true_all, total_loss = [], [], 0.0
    for batch in tqdm(loader, desc=desc, leave=False):
        batch = tuple(t.to(device) for t in batch)
        batch_ids, batch_mask, batch_labels = batch
        with torch.no_grad():
            outputs = model(batch_ids, attention_mask=batch_mask, labels=batch_labels)
        total_loss += outputs.loss.item()
        preds = torch.argmax(outputs.logits, dim=1)
        preds_all.extend(preds.cpu().numpy())
        true_all.extend(batch_labels.cpu().numpy())
    preds_all, true_all = np.array(preds_all), np.array(true_all)
    acc = np.sum(preds_all == true_all) / len(preds_all)
    return acc, total_loss / len(loader), preds_all, true_all


def main(task, epoch=4, lr=2e-5):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)   # [변경7]

    # 0. GPU 설정
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(" 사용하는 장치 : ", device)

    # 1. 학습 시 경고 메세지 제거
    logging.set_verbosity_error()

    # 2. 데이터 확인  [변경2]
    data_dir = ROOT / "data" / "labeled" / task
    train_df = pd.read_csv(data_dir / "train.tsv", sep="\t", dtype={"id": str})
    valid_df = pd.read_csv(data_dir / "dev.tsv", sep="\t", dtype={"id": str})
    test_df = pd.read_csv(data_dir / "test.tsv", sep="\t", dtype={"id": str})
    names = LABEL_NAMES[task]
    print("\n=== 데이터 확인 ===")
    print(f" 학습 {len(train_df)} / 검증 {len(valid_df)} / 평가 {len(test_df)}")
    print(" 문장 : ", list(train_df["document"].values[:5]))
    print(" 라벨 : ", train_df["label"].values[:5])

    # 3. 텍스트 데이터의 토큰화
    tokenizer = ElectraTokenizer.from_pretrained(MODEL_NAME)
    sample = tokenizer(list(train_df["document"].values[:3]), truncation=True, max_length=128,
                       add_special_tokens=True, padding="max_length")
    print("\n=== 토큰화 샘플 ===")
    for j in range(3):
        print(f"\n{j+1}번째 데이터")
        print("토큰: ", tokenizer.convert_ids_to_tokens([t for t in sample["input_ids"][j] if t != 0]))
        print("어텐션 마스크 합(실제 토큰 수): ", sum(sample["attention_mask"][j]))

    # 4~5. torch에 학습 시키기 위한 데이터 설정
    batch_size = 8
    train_dataloader = make_loader(tokenizer, train_df, batch_size, train=True)
    valid_dataloader = make_loader(tokenizer, valid_df, batch_size, train=False)
    test_dataloader = make_loader(tokenizer, test_df, batch_size, train=False)

    # 6. 사전학습 언어모델 설정
    model = ElectraForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(names))   # [변경4]
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-8)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0,
                                                num_training_steps=len(train_dataloader) * epoch)

    # 7. 학습 및 검증
    epoch_result = []
    t0 = time.time()
    for e in range(epoch):
        model.train()
        total_train_loss = 0.0
        process_bar = tqdm(train_dataloader, desc=f"Traning Epoch {e+1}", leave=False)
        for batch in process_bar:
            batch = tuple(t.to(device) for t in batch)
            batch_ids, batch_mask, batch_labels = batch
            # 학습할 때 그레디언트 (모수 업데이트 방향) 초기화
            model.zero_grad()
            # Forward Pass: 데이터를 넣고 라벨과 손실까지 계산한다.
            outputs = model(batch_ids, attention_mask=batch_mask, labels=batch_labels)
            loss = outputs.loss
            total_train_loss += loss.item()
            # Backward Pass : 손실 값을 바탕으로 모델의 모수를 업데이트 한다.
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # [변경7]
            optimizer.step()
            scheduler.step()
            process_bar.set_postfix({"loss": loss.item()})
        avg_train_loss = total_train_loss / len(train_dataloader)

        # --- 학습 정확도 평가 ---
        train_acc, _, _, _ = evaluate(model, train_dataloader, device, f"Evaluation Train Epoch {e+1}")
        # --- 검증 정확도 평가 ---  (+ 검증 손실 [변경5])
        valid_acc, valid_loss, vp, vt = evaluate(model, valid_dataloader, device, f"Evaluation Valid Epoch {e+1}")
        valid_f1 = f1_score(vt, vp, average="macro")
        epoch_result.append((avg_train_loss, valid_loss, train_acc, valid_acc, valid_f1))
        print(f"Epoch {e+1}: 학습오차 {avg_train_loss:.4f}, 검증오차 {valid_loss:.4f}, "
              f"학습 정확도 {train_acc:.4f}, 검증 정확도 {valid_acc:.4f}, 검증 macro F1 {valid_f1:.4f}")

    # 8. 결과 저장  [변경5]
    print(f"\n=== 학습 및 검증 결과 (학습 시간 {time.time() - t0:.0f}초) ===")
    log = pd.DataFrame(epoch_result, columns=["train_loss", "valid_loss", "train_acc", "valid_acc", "valid_macro_f1"])
    log.index = range(1, epoch + 1)
    log.index.name = "epoch"
    (ROOT / "results").mkdir(exist_ok=True)
    log.to_csv(ROOT / "results" / f"train_{task}_epochs.csv", encoding="utf-8-sig")
    print(log.round(4).to_string())
    plot_curve(log, task)

    # 8-1. 평가(test) 데이터로 최종 성능  [변경6]
    test_acc, test_loss, tp, tt = evaluate(model, test_dataloader, device, "Test")
    report = {
        "task": task, "model": MODEL_NAME, "n_train": len(train_df), "n_valid": len(valid_df), "n_test": len(test_df),
        "hyperparameters": {"batch_size": batch_size, "lr": lr, "epochs": epoch, "max_length": 128, "optimizer": "Adam"},
        "test_accuracy": round(float(test_acc), 4), "test_loss": round(float(test_loss), 4),
        "test_macro_f1": round(float(f1_score(tt, tp, average="macro")), 4),
        "majority_baseline_accuracy": round(float((tt == np.bincount(train_df["label"]).argmax()).mean()), 4),
        "per_class": classification_report(tt, tp, labels=range(len(names)), target_names=names,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(tt, tp, labels=range(len(names))).tolist(),
    }
    (ROOT / "results" / f"test_{task}_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n=== 평가 데이터 결과 ===\n 정확도 {test_acc:.4f}, macro F1 {report['test_macro_f1']:.4f} "
          f"(모두 최빈 클래스로 찍을 때 정확도 {report['majority_baseline_accuracy']:.4f})")
    print(classification_report(tt, tp, labels=range(len(names)), target_names=names, zero_division=0))
    plot_confusion(np.array(report["confusion_matrix"]), names, task)

    # 9. 모델 저장
    out = ROOT / "models" / f"koelectra_{task}"
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print("\n=== 모델 저장 완료 ===", out)


# ---------- 그래프 ----------
plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 11,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
    "axes.grid": True, "grid.color": "#e7e7e7", "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
TITLE = {"aspect": "측면 6클래스", "complaint": "불만 여부 2클래스"}


def plot_curve(log, task):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = log.index
    for ax, cols, lab, title in [
        (axes[0], [("train_loss", "학습", "-"), ("valid_loss", "검증", "--")], "손실 (cross-entropy)", "에폭별 손실"),
        (axes[1], [("train_acc", "학습", "-"), ("valid_acc", "검증", "--")], "정확도", "에폭별 정확도"),
    ]:
        for col, name, ls in cols:
            ax.plot(x, log[col], ls, marker="o", lw=2, ms=7, color="#2a2a2a" if name == "학습" else "#8a8a8a", label=name)
            ax.annotate(f"{log[col].iloc[-1]:.3f}", (x[-1], log[col].iloc[-1]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=9)
        ax.set_xticks(x)
        ax.set_xlabel("에폭")
        ax.set_ylabel(lab)
        ax.set_title(title)
        ax.legend()
    fig.suptitle(f"KoELECTRA 학습 곡선 ─ {TITLE[task]}", x=0.01, y=1.04, ha="left", fontweight="bold", fontsize=14)
    fig.savefig(ROOT / "images" / f"model_{task}_curve.png", facecolor="white")
    plt.close(fig)


def plot_confusion(cm, names, task):
    pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1) * 100
    size = 6.5 if len(names) > 2 else 4.2
    fig, ax = plt.subplots(figsize=(size + 1.5, size))
    ax.imshow(pct, cmap="Greys", vmin=0, vmax=100)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.0f}%)", ha="center", va="center", fontsize=9,
                    color="white" if pct[i, j] > 55 else "#191919")
    ax.set_xticks(range(len(names)), names, rotation=30 if len(names) > 2 else 0, ha="right" if len(names) > 2 else "center")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("예측")
    ax.set_ylabel("정답 (AI 라벨)")
    ax.grid(False)
    ax.set_title(f"평가 데이터 혼동행렬 ─ {TITLE[task]} (행 기준 %)")
    fig.savefig(ROOT / "images" / f"model_{task}_confusion.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in LABEL_NAMES:
        raise SystemExit("사용법: python src/train_koelectra.py aspect|complaint [에폭 수] [학습률]")
    main(sys.argv[1], *( [int(sys.argv[2])] if len(sys.argv) > 2 else [] ),
         *( [float(sys.argv[3])] if len(sys.argv) > 3 else [] ))
