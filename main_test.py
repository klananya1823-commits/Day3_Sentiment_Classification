
import unittest
from unittest.mock import patch, MagicMock

from main import predict_sentiment


class TestSentimentClassification(unittest.TestCase):

    @patch("main.load_model")
    def test_positive_sentiment(self, mock_load):

        mock_model = MagicMock()
        mock_vectorizer = MagicMock()

        mock_load.return_value = (mock_model, mock_vectorizer)

        mock_vectorizer.transform.return_value = "sample"
        mock_model.predict.return_value = ["Positive"]

        result = predict_sentiment("I love this product")

        self.assertEqual(result, "Positive")

    @patch("main.load_model")
    def test_negative_sentiment(self, mock_load):

        mock_model = MagicMock()
        mock_vectorizer = MagicMock()

        mock_load.return_value = (mock_model, mock_vectorizer)

        mock_vectorizer.transform.return_value = "sample"
        mock_model.predict.return_value = ["Negative"]

        result = predict_sentiment("This is terrible")

        self.assertEqual(result, "Negative")

    def test_empty_input(self):

        with self.assertRaises(ValueError):
            predict_sentiment("")

    def test_invalid_input(self):

        with self.assertRaises(ValueError):
            predict_sentiment(123)


if __name__ == "__main__":
    unittest.main()
