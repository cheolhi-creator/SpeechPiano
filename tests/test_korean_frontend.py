import unittest

from speechpiano.ko import KoreanG2P, normalize, text_to_phrases
from speechpiano.ko.hangul import compose, decompose
from speechpiano.ko.normalize import native, sino
from speechpiano.ko.phones import PHONES

# spelled -> pronounced (표준 발음법), grouped by the rule they exercise
RULES = {
    "liaison": "국어>구거 옷이>오시 꽃을>꼬츨 부엌에>부어케 밖에>바께 있어요>이써요",
    "clusters": "값이>갑씨 넋이>넉씨 닭을>달글 읊어>을퍼 핥아>할타 앉아>안자 닭>닥 값>갑 "
                "여덟>여덜 삶>삼 맑게>말께 젊고>점꼬 앉다>안따 넓게>널께",
    "neutralization": "옷>옫 낮>낟 꽃>꼳 부엌>부억 앞>압 밭>받",
    "h": "좋고>조코 많다>만타 좋소>조쏘 좋아>조아 않아>아나 싫어>시러 놓는>논는 않는>안는 "
         "뚫는>뚤른 축하>추카 입학>이팍 맏형>마텽 꽂히다>꼬치다 밝히다>발키다",
    "palatalization": "같이>가치 굳이>구지 닫히다>다치다 붙여>부처 해돋이>해도지",
    "tensing": "학교>학꾜 입술>입쑬 받다>받따 국밥>국빱 옷걸이>옫꺼리 갈등>갈뜽 발전>발쩐 "
               "실수>실쑤 할게>할께 알다>알다 살자>살자 얼굴>얼굴",
    "nasalization": "국물>궁물 받는>반는 밥만>밤만 종로>종노 침략>침냑 백로>뱅노 협력>혐녁 "
                    "십리>심니 앞마당>암마당",
    "lateralization": "신라>실라 칼날>칼랄 난로>날로 설날>설랄",
    "vowels": "희망>히망 우리의>우리에 주의>주이 의사>의사 계속>게속 시계>시게 예절>예절 "
              "가져>가저 민주주의>민주주이",
    "exceptions": "문법>문뻡 물가>물까 맛있다>마싣따 솜이불>솜니불 밟다>밥따",
}


def cases():
    for rule, text in RULES.items():
        for pair in text.split():
            spelled, said = pair.split(">")
            yield rule, spelled, said


class HangulTest(unittest.TestCase):
    def test_round_trip(self):
        for ch in "가각값힣뷁":
            self.assertEqual(compose(*decompose(ch)), ch)
        self.assertEqual(decompose("닭"), ["ㄷ", "ㅏ", "ㄺ"])


class KoreanG2PTest(unittest.TestCase):
    def setUp(self):
        self.g2p = KoreanG2P()

    def test_rules(self):
        wrong = [(r, s, said, self.g2p.pronounce(s)) for r, s, said in cases()
                 if self.g2p.pronounce(s) != said]
        self.assertEqual(wrong, [])

    def test_phones(self):
        self.assertEqual([p for p, _ in self.g2p("강아지")], ["k", "a", "ng", "a", "c", "i"])
        self.assertEqual([p for p, _ in self.g2p("실라")], ["s", "i", "l", "l", "a"])
        self.assertEqual([p for p, _ in self.g2p("나라")], ["n", "a", "r", "a"])
        self.assertEqual([p for p, _ in self.g2p("꽃")], ["kk", "o", "t_"])
        self.assertEqual([p for p, _ in self.g2p("의자")], ["wg", "i", "c", "a"])
        for _, spelled, _ in cases():
            for p, stress in self.g2p(spelled):
                self.assertIn(p, PHONES)
                self.assertEqual(stress, 0 if PHONES[p].is_vowel else -1)

    def test_modifier_tensing_across_words(self):
        prons = self.g2p.phrase(["할", "수", "있어요"])
        self.assertEqual(prons[1][0][0], "ss")
        prons = self.g2p.phrase(["먹을", "것"])
        self.assertEqual(prons[1][0][0], "kk")
        prons = self.g2p.phrase(["밥을", "사요"])  # object particle 을: no tensing
        self.assertEqual(prons[1][0][0], "s")

    def test_connected_speech(self):
        names = lambda ws: [[p for p, _ in pr] for pr in self.g2p.phrase(ws)]  # noqa: E731
        self.assertEqual(names(["밥", "먹어요"])[0], ["p", "a", "m"])  # nasalization
        self.assertEqual(names(["옷", "안"]), [["o"], ["t", "a", "n"]])  # liaison of [ㄷ]
        self.assertEqual(names(["책", "사요"])[1][0], "ss")  # tensing
        self.assertEqual(names(["물", "안"])[1][0], "r")  # ㄹ moves and is flapped


class KoreanNormalizeTest(unittest.TestCase):
    def words(self, text):
        return " ".join(w for p in normalize(text) for w in p.words)

    def test_sino(self):
        self.assertEqual(sino(0), "영")
        self.assertEqual(sino(10), "십")
        self.assertEqual(sino(111), "백십일")
        self.assertEqual(sino(10000), "만")
        self.assertEqual(sino(12345), "만이천삼백사십오")
        self.assertEqual(sino(20030000), "이천삼만")
        self.assertEqual(sino(100000000), "일억")

    def test_native(self):
        self.assertEqual(native(1, attributive=True), "한")
        self.assertEqual(native(20, attributive=True), "스무")
        self.assertEqual(native(21, attributive=True), "스물한")
        self.assertEqual(native(34), "서른넷")

    def test_counters(self):
        self.assertEqual(self.words("사과 3개를 샀어요."), "사과 세 개를 샀어요")
        self.assertEqual(self.words("3시 30분"), "세 시 삼십 분")
        self.assertEqual(self.words("20살"), "스무 살")
        self.assertEqual(self.words("1번째"), "첫 번째")
        self.assertEqual(self.words("2024년 6월 10일"), "이천이십사 년 유월 십 일")
        self.assertEqual(self.words("1,250원"), "천이백오십 원")
        self.assertEqual(self.words("3.14%"), "삼점일사 퍼센트")

    def test_phone_and_latin(self):
        self.assertEqual(self.words("010-1234-5678"), "공일공일이삼사오육칠팔")
        self.assertEqual(self.words("TV를 봐요"), "티브이를 봐요")

    def test_phrases(self):
        phrases = normalize("안녕하세요. 잘 지내요?")
        self.assertEqual([p.words for p in phrases], [["안녕하세요"], ["잘", "지내요"]])
        self.assertEqual([p.punct for p in phrases], [".", "?"])

    def test_text_to_phrases(self):
        out = text_to_phrases("국물이 맛있다.")
        self.assertEqual([w for w, _ in out[0][0]], ["국물이", "맛있다"])
        self.assertEqual(out[0][1], ".")


class KoreanFormantTest(unittest.TestCase):
    def test_synthesizes(self):
        from speechpiano import TTS
        tts = TTS(lang="ko")
        audio = tts.synthesize("안녕하세요. 같이 갈까요?")
        self.assertGreater(len(audio), tts.sample_rate)  # over a second
        self.assertLessEqual(float(abs(audio).max()), 1.0)
        self.assertEqual(tts.phonemize("국물"), "k u ng m u l")

    def test_three_way_stops(self):
        from speechpiano.ko import text_to_phrases
        from speechpiano.ko.formant import plan
        def asp_ms(word):
            utt = plan(text_to_phrases(word))
            return sum(s.dur_ms for s in utt.segments if s.phone == "_asp")
        self.assertGreater(asp_ms("타"), asp_ms("다"))  # aspirated > lax
        self.assertEqual(asp_ms("따"), 0.0)  # tense: no aspiration
        utt = plan(text_to_phrases("바다"))
        self.assertIn("d", [s.phone for s in utt.segments])  # voiced between vowels

    def test_question_rises(self):
        from speechpiano.ko import text_to_phrases
        from speechpiano.ko.formant import plan
        q = plan(text_to_phrases("밥 먹었어요?")).f0
        s = plan(text_to_phrases("밥 먹었어요.")).f0
        self.assertGreater(q[-60:-30].max(), s[-60:-30].max())


if __name__ == "__main__":
    unittest.main()
