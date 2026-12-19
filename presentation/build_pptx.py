"""발표 슬라이드(PPTX) 생성: python presentation/build_pptx.py
결과: presentation/slides.pptx (16:9, 9장, 발표 노트 = 대본)
"""
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
IMG = ROOT / "images"
OUT = ROOT / "presentation" / "slides.pptx"

FONT = "맑은 고딕"  # Windows 기본 한글 글꼴: 발표용 PC에서도 깨지지 않음
DARK = RGBColor(0x1B, 0x22, 0x30)
INK = RGBColor(0x1B, 0x22, 0x30)
MUTED = RGBColor(0x5B, 0x64, 0x73)
SOFT = RGBColor(0xC9, 0xCF, 0xDA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ALT = RGBColor(0xF2, 0xF4, 0xF7)
CARD = RGBColor(0xF2, 0xF4, 0xF7)
CARD_ON_ALT = RGBColor(0xFF, 0xFF, 0xFF)
CARD_DARK = RGBColor(0x26, 0x30, 0x42)
OW = RGBColor(0x1D, 0x6C, 0xC4)
AP = RGBColor(0xC2, 0x54, 0x1C)
OW_L = RGBColor(0x5F, 0xA2, 0xEC)  # 어두운 배경용
AP_L = RGBColor(0xF4, 0x8A, 0x52)

W, H = Inches(13.333), Inches(7.5)
MX = 0.7  # 좌우 여백 (inch)

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]


def bg(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = color


def text(slide, x, y, w, h, runs, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.15, name=None):
    """runs: str | list[paragraph]; paragraph = str | list[(text, {opts})]"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        segs = para if isinstance(para, list) else [(para, {})]
        for seg, o in segs:
            r = p.add_run()
            r.text = seg
            r.font.name = FONT
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = o.get("color", color)
    return tb


def card(slide, x, y, w, h, fill, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.06
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line:
        s.line.color.rgb = line
        s.line.width = Pt(1.5)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def header(slide, eyebrow, title, dark=False):
    text(slide, MX, 0.55, 12, 0.4, eyebrow, size=16, bold=True, color=SOFT if dark else MUTED)
    t = title if isinstance(title, list) else [[(title, {})]]
    text(slide, MX, 0.95, 12, 0.9, t, size=34, bold=True, color=WHITE if dark else INK)


def takeaway(slide, s, y=6.45):
    text(slide, MX, y, 12, 0.5, s, size=22, bold=True)


def picture(slide, path, x, y, max_w, max_h, frame=None):
    iw, ih = Image.open(path).size
    scale = min(max_w / iw, max_h / ih)
    w, h = iw * scale, ih * scale
    px, py = x + (max_w - w) / 2, y + (max_h - h) / 2
    if frame is not None:
        card(slide, px - 0.12, py - 0.12, w + 0.24, h + 0.24, frame)
    slide.shapes.add_picture(str(path), Inches(px), Inches(py), Inches(w), Inches(h))


def stat_cards(slide, items, y=2.2, h=3.4, fill=CARD):
    """items: (big_runs, title, body[, big_size])"""
    gap = 0.4
    cw = (13.333 - 2 * MX - gap * (len(items) - 1)) / len(items)
    for i, item in enumerate(items):
        big, title, body = item[:3]
        x = MX + i * (cw + gap)
        card(slide, x, y, cw, h, fill)
        text(slide, x + 0.35, y + 0.35, cw - 0.7, 1.1, [big], size=item[3] if len(item) > 3 else 54, bold=True,
             anchor=MSO_ANCHOR.BOTTOM)
        text(slide, x + 0.35, y + 1.6, cw - 0.7, 0.5, title, size=20, bold=True)
        text(slide, x + 0.35, y + 2.15, cw - 0.7, 1.1, body, size=16, color=MUTED)


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


# 1. 표지 ---------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, DARK)
text(s, MX, 0.9, 12, 0.4, "2026-2 캡스톤 · 데이터 분석", size=18, bold=True, color=SOFT)
text(s, MX, 1.6, 12, 2.4, ["무료 FPS 게임 리뷰의", "불만은 어디에 있나"], size=60, bold=True, color=WHITE, spacing=1.1)
text(s, MX, 4.25, 12, 0.6, [[("오버워치", {"color": OW_L, "bold": True}), (" vs ", {}),
                            ("에이펙스 레전드", {"color": AP_L, "bold": True}),
                            (" · 스팀 한국어 리뷰 KoELECTRA 분석", {})]], size=24, color=SOFT)
text(s, MX, 6.4, 12, 0.5, "이우진 · 2023143034", size=20, color=SOFT)
notes(s, "안녕하세요, 이우진입니다. 제 주제는 무료 FPS 게임 두 개, 오버워치와 에이펙스 레전드의 스팀 한국어 리뷰를 분석해서, 이용자들이 실제로 어떤 점에 불만을 갖는지 비교한 것입니다.")

# 2. 문제 제기 -----------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
header(s, "문제 제기", "추천 비율만으로는 ‘무엇’이 불만인지 알 수 없다")
stat_cards(s, [
    ([("71.8%", {"color": AP})], "에이펙스 추천 비율", "한국어 리뷰 18,226건"),
    ([("49.0%", {"color": OW})], "오버워치 추천 비율", "한국어 리뷰 6,042건"),
    ([("43～49%", {})], "추천 리뷰 속 불만 문장", "추천을 눌러도 본문 절반 가까이는 불만", 42),
])
takeaway(s, "→ 리뷰를 문장으로 나눠, 문장마다 불만인지 · 어떤 측면인지 분류한다")
notes(s, "두 게임 모두 무료이고 수익 구조도 비슷한데, 추천 비율은 에이펙스 71.8%, 오버워치 49%로 크게 다릅니다. 그런데 추천 여부는 리뷰 전체에 한 번 붙는 표시일 뿐이라, 무엇이 불만인지는 알려 주지 않습니다. 실제로 추천을 누른 리뷰에서도 문장의 절반 가까이가 불만이었습니다. 그래서 리뷰를 문장 단위로 나누고, 문장마다 불만인지, 그리고 어떤 측면에 대한 이야기인지를 분류했습니다.")

# 3. 데이터와 방법 --------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, ALT)
header(s, "데이터와 방법", "스팀 리뷰 25,306문장을 KoELECTRA로 분류")
steps = [("24,268", "스팀 API로 수집한\n한국어 리뷰"),
         ("25,306", "정제 후 문장\n(번역투 리뷰폭탄·중국어 제거)"),
         ("2,400", "라벨링 문장\n측면 6종 + 불만 여부"),
         ("2개", "KoELECTRA 모델 학습\n→ 전체 문장 예측")]
gap, cw = 0.55, (13.333 - 2 * MX - 0.55 * 3) / 4
for i, (num, lab) in enumerate(steps):
    x = MX + i * (cw + gap)
    card(s, x, 2.2, cw, 2.3, CARD_ON_ALT)
    text(s, x + 0.3, 2.45, cw - 0.6, 0.8, num, size=40, bold=True)
    text(s, x + 0.3, 3.35, cw - 0.6, 1.0, lab.split("\n"), size=16, color=MUTED)
    if i < 3:
        text(s, x + cw, 3.0, gap, 0.6, "→", size=28, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
card(s, MX, 4.95, 13.333 - 2 * MX, 1.6, CARD_ON_ALT)
text(s, MX + 0.35, 5.2, 11, 0.5, "측면 6종", size=20, bold=True)
text(s, MX + 0.35, 5.75, 11.5, 0.6,
     "과금·수익모델 · 게임 시스템·밸런스 · 매칭·유저 · 서버·기술 · 운영·정책 · 재미·콘텐츠·기타", size=18, color=MUTED)
notes(s, "데이터는 스팀 공식 API로 두 게임의 한국어 리뷰를 모았습니다. 오버워치 출시 직후의 번역투 리뷰폭탄과 중국어 리뷰를 지우고 문장으로 나눠 2만 5천여 문장을 만들었습니다. 그중 2,400문장에 측면 여섯 가지와 불만 여부를 라벨링했고, 이 데이터로 한국어 언어모델 KoELECTRA를 두 개 학습시켜 전체 문장을 예측했습니다.")

# 4. 모델 성능 -----------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
header(s, "모델 성능 (test 240문장)", "불만 여부는 잘 맞히고, 측면은 시스템·밸런스가 약하다")
cw = (13.333 - 2 * MX - 0.8) / 3
for i, (title, big, body) in enumerate([
        ("불만 여부 (2종)", "87.5%", ["정확도 · macro F1 0.86", "다수 클래스 기준선 64.2%"]),
        ("측면 (6종)", "65.4%", ["정확도 · macro F1 0.58", "다수 클래스 기준선 42.9%"])]):
    x = MX + i * (cw + 0.4)
    card(s, x, 2.2, cw, 3.4, CARD)
    text(s, x + 0.35, 2.55, cw - 0.7, 0.5, title, size=20, bold=True)
    text(s, x + 0.35, 3.15, cw - 0.7, 1.0, big, size=54, bold=True)
    text(s, x + 0.35, 4.35, cw - 0.7, 1.0, body, size=16, color=MUTED)
x = MX + 2 * (cw + 0.4)
card(s, x, 2.2, cw, 3.4, CARD)
text(s, x + 0.35, 2.55, cw - 0.7, 0.5, "측면별 F1", size=20, bold=True)
text(s, x + 0.35, 3.2, cw - 0.7, 2.2,
     ["서버·기술 0.79", "재미·기타 0.77", "과금 0.67", [("시스템·밸런스 0.20", {"bold": True, "color": INK})]],
     size=18, color=MUTED, spacing=1.35)
takeaway(s, "→ 결과는 측면 비율의 큰 차이 위주로 해석했다")
notes(s, "모델 성능입니다. 불만 여부 모델은 정확도 87.5%로, 모든 문장을 불만이라고 찍는 기준선 64%보다 확실히 높습니다. 측면 모델은 65.4%로 기준선보다는 높지만, 시스템·밸런스 측면은 매칭이나 재미 측면과 자주 헷갈려 F1이 0.2에 그쳤습니다. 그래서 이후 결과는 측면별 비율의 큰 차이 위주로 해석했습니다.")

# 5. RQ1 ---------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
header(s, "결과 ① 무엇에 불만인가",
       [[("에이펙스는 서버", {"color": AP}), (", ", {}), ("오버워치는 운영·매칭", {"color": OW})]])
picture(s, IMG / "res_01_complaint_aspect.png", MX, 1.85, 13.333 - 2 * MX, 4.15)
blocks = [("서버·기술 (약 4배)", AP, "에이펙스 22.6% vs 오버워치 5.9%"),
          ("운영·정책", OW, "오버워치 19.6% vs 에이펙스 12.8%"),
          ("과금", INK, "두 게임 모두 5% 안팎")]
cw = (13.333 - 2 * MX - 0.8) / 3
for i, (k, c, v) in enumerate(blocks):
    x = MX + i * (cw + 0.4)
    text(s, x, 6.15, cw, 0.4, k, size=20, bold=True, color=c)
    text(s, x, 6.6, cw, 0.4, v, size=15, color=MUTED)
notes(s, "첫 번째 결과입니다. 오버워치가 스팀에 나온 2023년 8월 이후의 공통 기간만 보면, 에이펙스는 불만 문장의 22.6%가 서버와 기술 문제로, 오버워치의 약 네 배입니다. 반대로 오버워치는 운영과 정책, 그리고 매칭과 다른 유저에 대한 불만 비중이 더 큽니다. 무료 게임이라 과금 불만이 클 거라고 예상했는데, 두 게임 모두 5% 안팎으로 작았습니다. 이 차이는 카이제곱 검정에서도 유의했습니다.")

# 6. 시간 변화 ------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, ALT)
header(s, "결과 ② 시간에 따른 변화", "불만의 중심은 시기마다 옮겨 간다")
picture(s, IMG / "res_02_trend.png", MX + 0.12, 2.05, 7.4, 4.9, frame=WHITE)
rx = MX + 8.1
text(s, rx, 2.2, 4.4, 0.45, "에이펙스", size=22, bold=True, color=AP)
text(s, rx, 2.75, 4.4, 1.9, ["서버 불만 2021년 하반기 36%", "→ 최근 15% 안팎",
                             "2024년 7～8월 리뷰 급증: 배틀패스 결제 방식 변경 언급, 운영·과금 불만 동반"],
     size=16, color=MUTED)
text(s, rx, 4.85, 4.4, 0.45, "오버워치", size=22, bold=True, color=OW)
text(s, rx, 5.4, 4.4, 1.2, ["운영 불만 25% → 15%", "매칭 불만 20% → 40% (2026년 상반기)"], size=16, color=MUTED)
notes(s, "시간에 따라 보면 불만의 중심이 옮겨 갑니다. 에이펙스는 2021년 하반기에 서버 불만이 36%까지 올랐다가 최근에는 15% 안팎으로 줄었습니다. 2024년 7, 8월에는 리뷰가 갑자기 늘었는데, 리뷰에서 배틀패스 결제 방식 변경이 많이 언급되고 운영과 과금 불만이 함께 늘었습니다. 오버워치는 운영 불만이 줄어든 대신 매칭 불만이 40%까지 커졌습니다.")

# 7. 추천 리뷰 / 플레이 시간 ---------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, WHITE)
header(s, "결과 ③ 추천 리뷰와 플레이 시간", "추천을 눌러도, 오래 해도 불만은 남는다")
cw = (13.333 - 2 * MX - 0.8) / 3
x0 = MX
card(s, x0, 2.2, cw, 3.4, CARD)
text(s, x0 + 0.35, 2.55, cw - 0.7, 0.5, "추천 리뷰 속 불만 문장", size=20, bold=True)
text(s, x0 + 0.35, 3.15, cw - 0.7, 1.0, [[("48.9", {"color": AP}), (" / ", {"color": MUTED, "size": 24}),
                                          ("43.5", {"color": OW}), ("%", {"size": 24})]], size=32, bold=True)
text(s, x0 + 0.35, 4.35, cw - 0.7, 0.5, "에이펙스 / 오버워치", size=16, color=MUTED)
x1 = MX + cw + 0.4
card(s, x1, 2.2, cw, 3.4, CARD)
text(s, x1 + 0.35, 2.55, cw - 0.7, 0.5, "추천 리뷰 속 불만 측면", size=20, bold=True)
text(s, x1 + 0.35, 3.2, cw - 0.7, 2.0, [[("에이펙스", {"bold": True, "color": AP}), (": 서버 24.1%", {})],
                                         [("오버워치", {"bold": True, "color": OW}), (": 운영 12.7%", {})],
                                         "(비추천 리뷰는 21.4%)"], size=18, color=MUTED, spacing=1.35)
x2 = MX + 2 * (cw + 0.4)
card(s, x2, 2.2, cw, 3.4, CARD)
text(s, x2 + 0.35, 2.55, cw - 0.7, 0.5, "500시간 이상 이용자", size=20, bold=True)
text(s, x2 + 0.35, 3.15, cw - 0.7, 1.0, [[("69.6", {"color": AP}), (" / ", {"color": MUTED, "size": 24}),
                                          ("75.2", {"color": OW}), ("%", {"size": 24})]], size=32, bold=True)
text(s, x2 + 0.35, 4.35, cw - 0.7, 1.0, ["문장 중 불만 비율", "가장 높은 그룹"], size=16, color=MUTED)
takeaway(s, "→ 추천은 ‘불만이 없다’가 아니라 ‘그래도 한다’에 가깝다")
notes(s, "추천을 누른 리뷰에서도 불만 문장이 에이펙스 48.9%, 오버워치 43.5%였습니다. 에이펙스는 추천 리뷰에서도 서버 이야기가 24%나 나왔습니다. 또 플레이 시간이 500시간 넘는 이용자의 불만 비율이 가장 높았습니다. 오래 즐긴 사람일수록 문제를 더 구체적으로 지적한다는 뜻으로, 추천은 불만이 없다는 뜻이 아니라 그래도 계속 한다는 뜻에 가깝습니다.")

# 8. 키워드 네트워크 ------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, ALT)
header(s, "결과 ④ 불만 문장 키워드 네트워크", "한 점에 몰린 에이펙스, 흩어진 오버워치")
picture(s, IMG / "res_06_keyword_network.png", MX + 0.12, 2.05, 8.2, 4.9, frame=WHITE)
rx = MX + 8.85
text(s, rx, 2.4, 3.7, 0.45, "에이펙스", size=22, bold=True, color=AP)
text(s, rx, 2.95, 3.7, 1.4, ["‘서버’가 거의 모든 단어와 연결", "서버–관리, 서버–한국, vpn"], size=16, color=MUTED)
text(s, rx, 4.5, 3.7, 0.45, "오버워치", size=22, bold=True, color=OW)
text(s, rx, 5.05, 3.7, 1.6, ["매칭·티어 / 블리자드·운영·정지", "딜러·힐러·탱커 / pve·스토리"], size=16, color=MUTED)
notes(s, "불만 문장에서 함께 나오는 단어를 네트워크로 그렸습니다. 에이펙스는 서버라는 단어가 거의 모든 단어와 연결되어 있고, 서버 관리, 한국 서버, VPN 같은 조합이 많았습니다. 오버워치는 매칭과 티어, 회사와 운영, 역할군, PvE와 스토리처럼 여러 묶음으로 흩어져 있었습니다. 앞에서 본 측면 비율 결과와 같은 모습입니다.")

# 9. 결론 --------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s, DARK)
header(s, "결론과 한계", "같은 무료 FPS라도, 불만의 구조는 다르다", dark=True)
cw = (13.333 - 2 * MX - 0.4) / 2
for i, (k, c, lines) in enumerate([
        ("에이펙스", AP_L, ["하나의 기술 문제(서버)에 불만이 집중", "→ 서버 안정화가 가장 효과적"]),
        ("오버워치", OW_L, ["매칭 · 운영 · 콘텐츠로 분산", "→ 한 가지 개선만으로는 부족"])]):
    x = MX + i * (cw + 0.4)
    card(s, x, 2.15, cw, 1.85, CARD_DARK)
    text(s, x + 0.35, 2.4, cw - 0.7, 0.45, k, size=22, bold=True, color=c)
    text(s, x + 0.35, 2.95, cw - 0.7, 0.9, lines, size=18, color=SOFT)
card(s, MX, 4.3, 13.333 - 2 * MX, 1.6, DARK, line=RGBColor(0x3A, 0x44, 0x58))
text(s, MX + 0.35, 4.5, 11, 0.45, "한계", size=20, bold=True, color=WHITE)
text(s, MX + 0.35, 5.0, 11.6, 1.0,
     ["라벨 2,400문장이 모두 AI 라벨 (사람 대조는 20문장)",
      "측면 모델 정확도 65%, 시스템·밸런스 약함 · 스팀 한국어 리뷰만 분석"],
     size=16, color=SOFT)
text(s, MX, 6.55, 12, 0.5, "감사합니다 · github.com/Tea2131/2026-2-Capstone", size=22, bold=True, color=WHITE)
notes(s, "정리하면, 같은 무료 FPS라도 불만의 구조가 달랐습니다. 에이펙스는 서버라는 한 가지 기술 문제에 불만이 몰려 있어 서버 안정화가 가장 효과적일 것이고, 오버워치는 매칭, 운영, 콘텐츠로 불만이 흩어져 있어 한 가지 개선만으로는 부족합니다. 한계로는 학습 라벨이 모두 AI 라벨이고 사람과 대조한 문장이 20개뿐이라는 점, 측면 모델 정확도가 65%라는 점, 스팀 한국어 리뷰만 봤다는 점이 있습니다. 들어 주셔서 감사합니다.")

# 발표자 노트를 script.md 대본(## 1. ～ ## 9.)과 맞춘다
import re
script = (ROOT / "presentation" / "script.md").read_text(encoding="utf-8").split("\n---")[0]
parts = re.findall(r"^## \d+\. .*?\n\n(.*?)(?=\n## |\Z)", script, re.S | re.M)
assert len(parts) == len(prs.slides), (len(parts), len(prs.slides))
for sl, body in zip(prs.slides, parts):
    notes(sl, body.strip())

prs.core_properties.title = "오버워치 vs 에이펙스 리뷰 분석 발표"
prs.core_properties.author = "이우진"
prs.save(OUT)
print("saved", OUT)
