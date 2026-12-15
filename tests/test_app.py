"""Integration tests for the bundled catalog, using the actual language models."""
import json
import re
import unittest

from app import app_instance, display_result, offers


class DarazChatbotTests(unittest.TestCase):
    def setUp(self):
        app_instance.config.update(TESTING=True)
        self.client = app_instance.test_client()

    def ask(self, query):
        response = self.client.post("/chatbot", data={"user_input": query})
        self.assertEqual(response.status_code, 200)
        return response.get_data(as_text=True)

    def test_pages_and_dashboard_data(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        page = self.client.get("/dashboard").get_data(as_text=True)
        payload = re.search(r'<script id="dashboard-data"[^>]*>(.*?)</script>', page, re.S)
        data = json.loads(payload[1])
        self.assertEqual(sum(data["brand_data"]), 100)
        self.assertEqual(len(data["brand_labels"]), 11)
        self.assertEqual(len(offers), 62)
        self.assertEqual(sum(data["rating_data"]), 99)
        self.assertEqual(len(data["scatter_data"]), 99)

    def test_suggested_queries(self):
        cases = {
            "Samsung phones": "Samsung Phones",
            "Phones under 30000": "Phones under Rs. 30,000",
            "Phones above 4 stars": "Phones rated above 4.0",
            "Best phones": "Top 5 Phones by Rating",
            "64MP camera phones": "64MP Camera",
            "What can you do?": "Browse by",
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertIn(expected, self.ask(question))

    def test_prices_are_below_limit(self):
        result = self.ask("phones under 25k")
        prices = [int(p.replace(",", "")) for p in re.findall(r"<td>Rs\. ([\d,]+)</td>", result)]
        self.assertTrue(prices)
        self.assertLess(max(prices), 25000)
        self.assertIn("No phones found", self.ask("price below 1000"))

    def test_typo_and_camera_units(self):
        self.assertIn("Samsung Phones", self.ask("Samsng phones"))
        result = self.ask("64MP camera phones")
        rows = re.findall(r"<tr>(<td>.*?)</tr>", result, re.S)
        self.assertTrue(rows)
        for row in rows:
            self.assertRegex(row.lower(), r"(?<!\d)64\s*mp\b")

    def test_input_limits_and_html_escaping(self):
        for value in ("   ", "a" * 501):
            response = self.client.post("/chatbot", data={"user_input": value})
            self.assertEqual(response.status_code, 400)
        product = offers.head(1).copy()
        product["Name"] = "A < B & C"
        self.assertIn("A &lt; B &amp; C", display_result(product))

    def test_context_is_per_browser(self):
        self.ask("phones under 30000")
        with self.client.session_transaction() as current:
            self.assertEqual(current["intents"], ["price_query"])
        with app_instance.test_client().session_transaction() as other:
            self.assertNotIn("intents", other)


if __name__ == "__main__":
    unittest.main()
