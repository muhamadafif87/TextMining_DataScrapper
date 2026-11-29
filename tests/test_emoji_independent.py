import unittest

from svm.auto_labeler import score_emotions
from svm.preprocessing import normalize_for_lexicon, preprocess_text


class EmojiIndependentPreprocessingTests(unittest.TestCase):
    def test_sentiment_preprocessing_discards_emoji(self):
        self.assertEqual(preprocess_text("Saya setuju 👍"), preprocess_text("Saya setuju"))
        self.assertEqual(preprocess_text("Tidak setuju 😡"), preprocess_text("Tidak setuju"))

    def test_lexicon_normalization_discards_emoji(self):
        normalized = normalize_for_lexicon("Dukung penuh kebijakan 😂")

        self.assertEqual(normalized, normalize_for_lexicon("Dukung penuh kebijakan"))
        self.assertNotIn("emo_", normalized)

    def test_rule_based_emotion_scores_ignore_emoji(self):
        with_emoji = score_emotions("Saya mendukung penuh kebijakan ini 👍😊")
        without_emoji = score_emotions("Saya mendukung penuh kebijakan ini")

        self.assertEqual(with_emoji.scores, without_emoji.scores)
        self.assertEqual(with_emoji.label_9class, without_emoji.label_9class)


if __name__ == "__main__":
    unittest.main()
