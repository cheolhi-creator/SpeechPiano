"""Korean evaluation sentences (24 per set; numbers spelled out so CER is unambiguous).

  normal  everyday sentences
  sus     semantically unpredictable sentences: grammatical nonsense, so the
          recognizer can't repair words from context
  rules   sentences dense in pronunciation rules (liaison, nasalization, tensing,
          palatalization, ㅎ aspiration, lateralization); scored mainly by PER
  kss     held-out KSS clips (with --backend real, the human ceiling)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KSS = ROOT / "data" / "kss"
KO_FEATURES = ROOT / "data" / "ko" / "features"
N_KSS = 24
N_VAL = 64  # same rule as tools/neural/data.py split()

NORMAL = [
    "오늘은 날씨가 정말 좋네요.",
    "저는 아침마다 공원에서 산책을 해요.",
    "이 버스는 시청 앞에서 멈춥니다.",
    "내일 오후에 친구와 영화를 보기로 했어요.",
    "냉장고에 우유가 하나도 남지 않았어요.",
    "도서관은 저녁 아홉 시에 문을 닫습니다.",
    "할머니께서 맛있는 김치찌개를 끓여 주셨어요.",
    "창문을 열면 시원한 바람이 들어와요.",
    "회의는 다음 주 월요일로 미뤄졌습니다.",
    "아이들이 운동장에서 축구를 하고 있어요.",
    "이 책은 생각보다 훨씬 재미있었어요.",
    "지하철역까지 걸어서 십 분쯤 걸려요.",
    "감기에 걸려서 오늘은 일찍 자려고 해요.",
    "우리 집 강아지는 산책을 무척 좋아해요.",
    "커피 한 잔 마시면서 이야기 좀 할까요?",
    "비행기가 예정보다 삼십 분 늦게 도착했어요.",
    "시장에서 사과와 배를 몇 개 샀어요.",
    "그 식당은 주말마다 손님으로 가득 차요.",
    "동생은 요즘 피아노를 열심히 배우고 있어요.",
    "길을 잃어서 지나가는 사람에게 물어봤어요.",
    "겨울이 되면 산에 하얀 눈이 쌓여요.",
    "선생님께서 숙제를 내일까지 내라고 하셨어요.",
    "전화번호를 다시 한 번 말씀해 주시겠어요?",
    "주말에는 가족과 함께 바닷가에 가요.",
]

SUS = [
    "파란 의자가 조용한 우유를 노래했다.",
    "작은 구름이 뜨거운 연필을 마신다.",
    "늙은 강물이 차가운 창문을 그렸다.",
    "용감한 신발이 따뜻한 돌 뒤에서 잔다.",
    "무거운 시계가 짧은 병을 읽는다.",
    "배고픈 정원이 밝은 모자를 찼다.",
    "나무로 된 목소리가 좁은 설탕을 건넌다.",
    "화난 종이가 부드러운 등불 위로 올라갔다.",
    "조용한 말이 이른 양탄자를 요리한다.",
    "텅 빈 부엌이 아홉 마리 파란 생선을 비웃었다.",
    "보라색 질문이 얇은 길 아래로 뛰어간다.",
    "졸린 냉장고가 둥근 노래를 심었다.",
    "노란 계단이 슬픈 소금을 기다린다.",
    "날카로운 베개가 느린 바다를 접었다.",
    "수줍은 기차가 마른 비누를 껴안는다.",
    "오래된 거울이 시끄러운 꽃잎을 씻었다.",
    "차가운 달력이 행복한 숟가락을 던진다.",
    "붉은 바람이 단단한 우산을 삼켰다.",
    "젖은 책상이 가벼운 산을 빌렸다.",
    "깊은 열쇠가 하얀 구두를 가르친다.",
    "둥근 칠판이 검은 국수를 찾았다.",
    "게으른 다리가 맑은 상자를 흔든다.",
    "좁은 하늘이 젊은 지붕을 팔았다.",
    "끈적한 별이 낡은 가방을 칭찬한다.",
]

RULES = [
    "국물이 끓으면 불을 줄이세요.",
    "같이 밥 먹을 사람 있어요?",
    "신라 시대의 문화를 배웠다.",
    "학교 앞에서 친구를 만났다.",
    "꽃이 피면 봄이 온 거예요.",
    "좋은 책을 많이 읽고 싶어요.",
    "앉아서 기다리면 곧 불러 드릴게요.",
    "종로에서 버스를 타고 왔어요.",
    "그 일은 법률 문제라서 어렵다.",
    "굳이 그렇게까지 할 필요는 없다.",
    "닭을 키우는 농장에 다녀왔다.",
    "값이 싸서 두 개나 샀다.",
    "입학을 진심으로 축하해요.",
    "밝히지 못한 이야기가 많다.",
    "넓은 마당에서 아이들이 논다.",
    "국민의 의견을 듣고 결정했다.",
    "십리 길을 걸어서 갔다.",
    "맑게 갠 하늘이 참 예쁘다.",
    "칼날이 무뎌서 잘 안 잘린다.",
    "붙여 놓은 종이가 떨어졌다.",
    "희망을 잃지 말고 끝까지 해 보자.",
    "옷을 입고 밖으로 나갔다.",
    "젊고 건강한 사람도 조심해야 한다.",
    "할 수 있는 일부터 차근차근 해요.",
]


def load_kss_transcript(root: Path = KSS) -> list[tuple[str, str]]:
    """[(wav path relative to the KSS folder, expanded script)] in transcript order.
    transcript.v.1.4.txt: path|original|expanded|decomposed|seconds|English."""
    path = next(root.rglob("transcript.v.*.txt"), None)
    if path is None:
        raise FileNotFoundError(f"KSS transcript not found under {root}")
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("|")
        if len(parts) >= 3:
            out.append((parts[0], parts[2] or parts[1]))
    return out


def kss_id(rel_path: str) -> str:
    """'1/1_0000.wav' -> '1_0000' (utterance id used by the Korean feature manifest)."""
    return Path(rel_path).stem


def kss_heldout(n: int = N_KSS) -> list[tuple[str, str]]:
    """(wav path, text) for the first ``n`` validation clips. Uses the Korean feature
    manifest when it exists, so these are exactly the clips training holds out."""
    items = load_kss_transcript()
    ids = [kss_id(p) for p, _ in items]
    man = KO_FEATURES / "manifest.json"
    if man.exists():
        ids = [m["id"] for m in json.loads(man.read_text())["utterances"]]
    val = ids[:: max(1, len(ids) // N_VAL)][:N_VAL][:n]
    by_id = {kss_id(p): (p, t) for p, t in items}
    wav_root = next((d for d in [KSS / "kss", KSS] if (d / items[0][0]).exists()), KSS)
    return [(str(wav_root / by_id[i][0]), by_id[i][1]) for i in val]
