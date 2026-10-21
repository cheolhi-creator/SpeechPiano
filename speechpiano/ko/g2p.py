"""Korean grapheme-to-phoneme: Hangul spelling -> pronounced phones.

Applies the standard pronunciation rules (표준 발음법) to each eojeol (space-separated
word), without a morphological analyzer:

  ㅢ/ㅖ reductions, the genitive particle 의 -> 에
  ㅎ deletion before vowels and ㅎ aspiration (좋고 -> 조코, 축하 -> 추카)
  palatalization (같이 -> 가치, 굳이 -> 구지)
  liaison of final consonants and clusters into a following vowel (값이 -> 갑씨)
  cluster simplification and final neutralization (닭 -> 닥, 옷 -> 옫)
  post-obstruent tensing (학교 -> 학꾜) and tensing after stem clusters (앉다 -> 안따)
  nasalization (국물 -> 궁물, 종로 -> 종노, 협력 -> 혐녁)
  lateralization (신라 -> 실라, 칼날 -> 칼랄)

Cases that need morphology are covered by heuristics (Sino-Korean ㄹ + ㄷ/ㅅ/ㅈ
tensing, tensing after the modifier ending -ㄹ) and by ``EXCEPTIONS``, a small
lexicon of spelled word -> pronounced spelling (unwritten 사이시옷, 맛있다, ...).

``pronounce`` returns the pronounced form as Hangul (handy for checking), ``__call__``
the phones of one word, ``phrase`` the phones of a phrase (it also applies tensing
across words).
"""
from __future__ import annotations

from ..lexicon import Pron
from .hangul import is_syllable, join, syllables
from .phones import FINAL_PHONE, INITIAL_PHONE, MEDIAL_PHONES, PHONES

EXCEPTIONS = {
    # unwritten 사이시옷 / compound tensing
    "문법": "문뻡", "물가": "물까", "손가락": "손까락", "눈동자": "눈똥자", "강가": "강까",
    "산새": "산쌔", "길가": "길까", "바람결": "바람껼", "등불": "등뿔", "초점": "초쩜",
    "발바닥": "발빠닥", "술잔": "술짠", "잠자리": "잠짜리", "아침밥": "아침빱",
    "그림자": "그림자", "용돈": "용똔", "안방": "안빵", "보름달": "보름딸",
    "인기": "인끼", "사건": "사껀", "조건": "조껀", "성과": "성꽈", "효과": "효과",
    "점수": "점쑤", "한자": "한짜", "평가": "평까", "가능성": "가능썽", "필수": "필쑤",
    "일시": "일씨", "글자": "글짜",
    # ㄴ insertion (솜이불 -> 솜니불)
    "솜이불": "솜니불", "맨입": "맨닙", "한여름": "한녀름", "색연필": "생년필",
    "식용유": "시굥뉴", "물약": "물략", "서울역": "서울력", "할일": "할릴",
    # lexical exceptions to the rules
    "맛있다": "마싣따", "맛있는": "마신는", "맛있어요": "마시써요", "멋있다": "머싣따",
    "멋있는": "머신는", "멋있어요": "머시써요", "맛없다": "마덥따",
    "의견란": "의견난", "생산량": "생산냥", "결단력": "결딴녁", "입원료": "이붠뇨",
    "밟다": "밥따", "밟고": "밥꼬", "밟는": "밤는", "넓죽하다": "넙쭈카다",
    "여덟": "여덜", "넓다": "널따", "짧다": "짤따", "엷다": "열따",
}

# Tensing after the modifier ending -ㄹ across words: dependent nouns (할 수, 먹을 것),
# alone or followed by a particle or the copula (것이, 거야, 수도).
_DEPENDENT_NOUNS = set("것거게수데적줄바밖듯지")
_PARTICLE_START = set("이가을를은는도에의로야예요다라만")


def _after_modifier_l(word: str) -> bool:
    return word[:1] in _DEPENDENT_NOUNS and (len(word) == 1 or word[1] in _PARTICLE_START)


# Nouns ending in 의 (so a final 의 is not the genitive particle): 주의, 민주주의, 회의
_UI_NOUNS = ("주의", "회의", "정의", "동의", "합의", "논의", "강의", "협의", "의의", "예의",
             "결의", "건의", "신의", "문의", "제의", "모의", "편의", "경의", "본의", "호의")
# Syllables that start a verb ending: no Sino-Korean ㄹ tensing before them (알다, 살자).
_VERB_ENDING_START = set("다지자죠도던든더되돼소세서시셔셨")

_TENSE = {"ㄱ": "ㄲ", "ㄷ": "ㄸ", "ㅂ": "ㅃ", "ㅅ": "ㅆ", "ㅈ": "ㅉ"}
_ASPIRATE = {"ㄱ": "ㅋ", "ㄷ": "ㅌ", "ㅂ": "ㅍ", "ㅈ": "ㅊ"}
_NEUTRAL = {"ㄲ": "ㄱ", "ㅋ": "ㄱ", "ㅅ": "ㄷ", "ㅆ": "ㄷ", "ㅈ": "ㄷ", "ㅊ": "ㄷ", "ㅌ": "ㄷ",
            "ㅎ": "ㄷ", "ㅍ": "ㅂ"}
# Cluster -> (kept, moved into a following vowel)
_CLUSTERS = {"ㄳ": ("ㄱ", "ㅆ"), "ㄵ": ("ㄴ", "ㅈ"), "ㄶ": ("ㄴ", "ㅎ"), "ㄺ": ("ㄹ", "ㄱ"),
             "ㄻ": ("ㄹ", "ㅁ"), "ㄼ": ("ㄹ", "ㅂ"), "ㄽ": ("ㄹ", "ㅆ"), "ㄾ": ("ㄹ", "ㅌ"),
             "ㄿ": ("ㄹ", "ㅍ"), "ㅀ": ("ㄹ", "ㅎ"), "ㅄ": ("ㅂ", "ㅆ")}
# Cluster -> the consonant kept before another consonant or at the end
_CLUSTER_FINAL = {"ㄳ": "ㄱ", "ㄵ": "ㄴ", "ㄶ": "ㄴ", "ㄺ": "ㄱ", "ㄻ": "ㅁ", "ㄼ": "ㄹ",
                  "ㄽ": "ㄹ", "ㄾ": "ㄹ", "ㄿ": "ㅂ", "ㅀ": "ㄹ", "ㅄ": "ㅂ"}
# Stem clusters that tense a following consonant (앉다 -> 안따, 젊고 -> 점꼬)
_TENSING_CLUSTERS = {"ㄵ", "ㄻ", "ㄼ", "ㄾ"}
_OBSTRUENT_FINAL = {"ㄱ", "ㄷ", "ㅂ"}
_PALATAL_ONSET = {"ㅈ", "ㅉ", "ㅊ"}
_Y_MEDIAL = {"ㅑ": "ㅏ", "ㅒ": "ㅐ", "ㅕ": "ㅓ", "ㅖ": "ㅔ", "ㅛ": "ㅗ", "ㅠ": "ㅜ"}


def _vowels(sylls: list[list[str]], word: str) -> None:
    """ㅢ and ㅖ reductions (before liaison, which changes the initials)."""
    n = len(sylls)
    particle = n > 1 and not word.endswith(_UI_NOUNS)
    for i, s in enumerate(sylls):
        if s[1] == "ㅢ":
            if s[0] != "ㅇ":
                s[1] = "ㅣ"  # 희망 -> 히망
            elif i == n - 1 and particle:
                s[1] = "ㅔ"  # genitive particle: 우리의 -> 우리에
            elif i > 0:
                s[1] = "ㅣ"  # 주의 -> 주이
        elif s[1] == "ㅖ" and s[0] not in ("ㅇ", "ㄹ"):
            s[1] = "ㅔ"  # 계속 -> 게속


def _before_vowel(a: list[str], b: list[str]) -> None:
    """Final of ``a`` before a syllable ``b`` that starts with a vowel (initial ㅇ)."""
    f = a[2]
    if not f or f == "ㅇ":
        return
    if f == "ㅎ":
        a[2] = ""  # 좋아 -> 조아
        return
    if f in ("ㄶ", "ㅀ"):
        a[2] = _CLUSTERS[f][0]  # 않아 -> 안아 -> 아나
        f = a[2]
    if (b[1] == "ㅣ" and f in ("ㄷ", "ㅌ", "ㄾ")) or (b[1] == "ㅕ" and f == "ㅌ"):
        a[2] = "ㄹ" if f == "ㄾ" else ""
        b[0] = "ㅊ" if f in ("ㅌ", "ㄾ") else "ㅈ"  # 같이 -> 가치, 굳이 -> 구지, 붙여 -> 부처
        return
    if f in _CLUSTERS:
        a[2], b[0] = _CLUSTERS[f]  # 값이 -> 갑씨, 닭을 -> 달글
    else:
        a[2], b[0] = "", f  # 국어 -> 구거


def _h_aspiration(a: list[str], b: list[str]) -> None:
    f, o = a[2], b[0]
    if f in ("ㅎ", "ㄶ", "ㅀ"):  # final ㅎ + consonant
        keep = "" if f == "ㅎ" else _CLUSTERS[f][0]
        if o in _ASPIRATE:
            a[2], b[0] = keep, _ASPIRATE[o]  # 좋고 -> 조코, 많다 -> 만타
        elif o == "ㅅ":
            a[2], b[0] = keep, "ㅆ"  # 좋소 -> 조쏘
        elif o == "ㄴ":
            a[2] = keep or "ㄴ"  # 놓는 -> 논는, 않는 -> 안는, 뚫는 -> 뚤는 (-> 뚤른)
    elif o == "ㅎ" and f:  # consonant + initial ㅎ
        if f in ("ㄺ", "ㄼ", "ㄵ"):
            kept, moved = _CLUSTERS[f]
            a[2], b[0] = kept, _ASPIRATE.get(moved, moved)  # 밝히다 -> 발키다
            return
        base = _NEUTRAL.get(f, f) if f not in ("ㅈ", "ㅊ") else "ㅈ"
        if base in _ASPIRATE:
            asp = _ASPIRATE[base]
            if base == "ㄷ" and b[1] == "ㅣ":
                asp = "ㅊ"  # 닫히다 -> 다치다
            a[2], b[0] = "", asp  # 축하 -> 추카, 입학 -> 이팍, 꽂히다 -> 꼬치다


def _modifier_l_ending(text: list[str], j: int) -> bool:
    """-ㄹ게, -ㄹ걸, -ㄹ거(야), -ㄹ건(데) at the end of the word: tensed after -ㄹ."""
    if text[j] not in ("게", "걸", "거", "건"):
        return False
    return j == len(text) - 1 or text[j + 1] in ("요", "야", "나", "다", "데", "지")


def _simplify(a: list[str], b: list[str] | None) -> bool:
    """Cluster simplification and neutralization of ``a``'s final. Returns True when
    the final tenses the next consonant (stem clusters like 앉다)."""
    f = a[2]
    tenses = f in _TENSING_CLUSTERS
    if f == "ㄺ" and b is not None and b[0] == "ㄱ":
        a[2] = "ㄹ"  # 맑게 -> 말께
        return True
    if f in _CLUSTER_FINAL:
        f = a[2] = _CLUSTER_FINAL[f]
    if f in _NEUTRAL:
        a[2] = _NEUTRAL[f]
    return tenses


def _tensing(a: list[str], b: list[str], cluster_tenses: bool) -> None:
    f, o = a[2], b[0]
    if o not in _TENSE:
        return
    if f in _OBSTRUENT_FINAL or (cluster_tenses and o != "ㅂ"):
        b[0] = _TENSE[o]  # 학교 -> 학꾜, 앉다 -> 안따


def _sino_l_tensing(a: list[str], b: list[str], b_text: str) -> None:
    """ㄹ + ㄷ/ㅅ/ㅈ inside a word is tense in Sino-Korean words (갈등 -> 갈뜽), but not
    before verb endings (알다, 살자)."""
    if a[2] == "ㄹ" and b[0] in ("ㄷ", "ㅅ", "ㅈ") and b_text not in _VERB_ENDING_START:
        b[0] = _TENSE[b[0]]


def _nasal_lateral(a: list[str], b: list[str]) -> None:
    f, o = a[2], b[0]
    if f == "ㄴ" and o == "ㄹ":
        a[2] = "ㄹ"  # 신라 -> 실라
    elif f == "ㄹ" and o == "ㄴ":
        b[0] = "ㄹ"  # 칼날 -> 칼랄
    elif o == "ㄹ" and f in ("ㅁ", "ㅇ", "ㄱ", "ㅂ"):
        b[0] = "ㄴ"  # 종로 -> 종노, 백로 -> 백노 -> 뱅노
        o = "ㄴ"
    if o in ("ㄴ", "ㅁ") and f in ("ㄱ", "ㄷ", "ㅂ"):
        a[2] = {"ㄱ": "ㅇ", "ㄷ": "ㄴ", "ㅂ": "ㅁ"}[f]  # 국물 -> 궁물


def _palatal_glide(sylls: list[list[str]]) -> None:
    for s in sylls:
        if s[0] in _PALATAL_ONSET and s[1] in _Y_MEDIAL:
            s[1] = _Y_MEDIAL[s[1]]  # 가져 -> 가저


def _apply_rules(word: str) -> list[list[str]]:
    sylls = syllables(word)
    text = [c for c in word if is_syllable(c)]
    _vowels(sylls, word)
    n = len(sylls)
    for i in range(n - 1):
        if sylls[i + 1][0] == "ㅇ":
            _before_vowel(sylls[i], sylls[i + 1])
    for i in range(n - 1):
        _h_aspiration(sylls[i], sylls[i + 1])
    for i in range(n):
        nxt = sylls[i + 1] if i + 1 < n else None
        plain_l = sylls[i][2] == "ㄹ"
        cluster_tenses = _simplify(sylls[i], nxt)
        if nxt is None:
            continue
        if plain_l:
            _sino_l_tensing(sylls[i], nxt, text[i + 1])
            if _modifier_l_ending(text, i + 1):
                nxt[0] = _TENSE.get(nxt[0], nxt[0])  # 할게 -> 할께
        _tensing(sylls[i], nxt, cluster_tenses)
    for i in range(n - 1):
        _nasal_lateral(sylls[i], sylls[i + 1])
    _palatal_glide(sylls)
    return sylls


class KoreanG2P:
    """Korean word/phrase -> ``Pron`` (phones from ``ko.phones``; vowels stress 0,
    consonants -1, as in the English lexicon)."""

    def __init__(self, exceptions: dict[str, str] | None = None):
        self.exceptions = dict(EXCEPTIONS if exceptions is None else exceptions)

    def pronounce_sylls(self, word: str) -> list[list[str]]:
        # Exceptions are pronounced spellings; running the rules over them again is
        # a no-op apart from finishing regular changes they leave implicit.
        return _apply_rules(self.exceptions.get(word, word))

    def pronounce(self, word: str) -> str:
        """Pronounced form as Hangul: pronounce('국물') == '궁물'."""
        return join(self.pronounce_sylls(word))

    def __call__(self, word: str) -> Pron:
        return sylls_to_pron(self.pronounce_sylls(word))

    def phrase(self, words: list[str]) -> list[Pron]:
        """Phones of each word of a phrase, with connected-speech changes across word
        boundaries: liaison of the neutralized final (밥 위에 -> 바 뷔에), nasalization
        (밥 먹어 -> 밤 머거), post-obstruent tensing (책 사요 -> 책 싸요),
        lateralization, and tensing after the modifier -ㄹ (할 수 -> 할 쑤)."""
        words_sylls = [self.pronounce_sylls(w) for w in words]
        for i in range(len(words) - 1):
            a, b = words_sylls[i], words_sylls[i + 1]
            if not a or not b:
                continue
            last, first = a[-1], b[0]
            f = last[2]
            if first[0] == "ㅇ":
                if f and f != "ㅇ":
                    last[2], first[0] = "", f
                    if first[1] == "ㅢ":
                        first[1] = "ㅣ"  # 파란 의자 -> 파라 니자
                continue
            if f == "ㄹ" and first[0] in _TENSE and _after_modifier_l(words[i + 1]):
                first[0] = _TENSE[first[0]]
            _tensing(last, first, False)
            if first[0] in ("ㄴ", "ㅁ") and f in ("ㄱ", "ㄷ", "ㅂ"):
                last[2] = {"ㄱ": "ㅇ", "ㄷ": "ㄴ", "ㅂ": "ㅁ"}[f]  # 밥 먹어 -> 밤 머거
        out = []
        prev_final = ""
        for sylls in words_sylls:
            out.append(sylls_to_pron(sylls, prev_final))
            prev_final = sylls[-1][2] if sylls else ""
        return out


def sylls_to_pron(sylls: list[list[str]], prev_final: str = "") -> Pron:
    """Syllables (after the sound rules) -> phones. ``prev_final`` is the final of the
    preceding word, which decides whether an initial ㄹ is l or r."""
    pron: Pron = []
    for initial, medial, final in sylls:
        p = INITIAL_PHONE[initial]
        if p == "r" and prev_final == "ㄹ":
            p = "l"  # 실라: ㄹㄹ is a long lateral
        if p:
            pron.append((p, -1))
        glide, vowel = MEDIAL_PHONES[medial]
        if glide:
            pron.append((glide, -1))
        pron.append((vowel, 0))
        if final:
            pron.append((FINAL_PHONE[_NEUTRAL.get(final, _CLUSTER_FINAL.get(final, final))], -1))
        prev_final = final
    assert all(p in PHONES for p, _ in pron), pron
    return pron
