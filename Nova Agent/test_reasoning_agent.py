# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Run with: python -m unittest test_reasoning_agent.py"""
import os
import unittest
from unittest.mock import patch

from reasoning_agent import MarketReasoningAgent


class ReasoningAgentTests(unittest.TestCase):
    def setUp(self):
        self.news_calls = []
        self.agent = MarketReasoningAgent(
            use_llm=False,
            news_fetcher=lambda ticker, limit: self.news_calls.append((ticker, limit)) or [
                {"ticker": ticker, "title": "Company announces quarterly results", "publisher": "Example News",
                 "published_at": "2026-12-11T09:00:00Z", "url": "https://example.com/story"}
            ],
        )
        self.report = {
            "as_of": "2026-12-11",
            "results": [
                {"ticker": "AAA", "date": "2026-12-11", "change_pct": 4.25, "close": 104.25,
                 "previous_close": 100.0, "direction": "Increased", "volatility_pct": 18.0,
                 "max_drawdown_pct": -8.0, "risk": "Low", "unusual": False,
                 "unusual_reasons": [], "volume_ratio": 1.1, "confidence": "High", "confidence_score": 90,
                 "confidence_reasons": []},
                {"ticker": "BBB", "date": "2026-12-11", "change_pct": -6.5, "close": 93.5,
                 "previous_close": 100.0, "direction": "Decreased", "volatility_pct": 55.0,
                 "max_drawdown_pct": -35.0, "risk": "High", "unusual": True,
                 "unusual_reasons": ["volume is 3.0x its average"], "volume_ratio": 3.0,
                 "confidence": "Medium", "confidence_score": 65, "confidence_reasons": []},
            ],
            "summary": {"analyzed": 2, "increased": 1, "decreased": 1, "best": "AAA", "worst": "BBB"},
        }

    def test_agent_selects_tools_for_market_summary_and_movers(self):
        summary = self.agent.answer("Summarize the market", self.report)
        losers = self.agent.answer("Who are today's biggest decliners?", self.report)
        self.assertEqual(summary.tools_used, ["summarize_market"])
        self.assertIn("2 stocks analyzed", summary.answer)
        self.assertEqual(losers.tools_used, ["get_top_losers"])
        self.assertIn("BBB -6.50%", losers.answer)

    def test_agent_routes_risk_and_unusual_queries(self):
        risk = self.agent.answer("Show high risk stocks", self.report)
        unusual = self.agent.answer("Which moves were unusual?", self.report)
        self.assertEqual(risk.tools_used, ["classify_risk"])
        self.assertIn("High: BBB", risk.answer)
        self.assertEqual(unusual.tools_used, ["find_unusual_movements"])
        self.assertIn("volume is 3.0x", unusual.answer)

    def test_agent_compares_named_stocks(self):
        response = self.agent.answer("Compare AAA vs BBB", self.report)
        self.assertEqual(response.tools_used, ["compare_stocks"])
        self.assertIn("AAA +4.25%", response.answer)
        self.assertIn("BBB -6.50%", response.answer)

    def test_why_question_fetches_headlines_but_disclaims_causality(self):
        response = self.agent.answer("Why did BBB fall?", self.report)
        self.assertEqual(response.tools_used, ["get_stock_analysis", "get_recent_news"])
        self.assertEqual(self.news_calls, [("BBB", 5)])
        self.assertIn("quarterly results", response.answer)
        self.assertIn("not proof of cause", response.answer)

    def test_detail_question_does_not_need_network_news(self):
        response = self.agent.answer("Tell me about BBB risk", self.report)
        self.assertEqual(response.tools_used, ["get_stock_analysis"])
        self.assertEqual(self.news_calls, [])
        self.assertIn("55.00%", response.answer)

    def test_gemini_environment_key_takes_precedence(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-gemini", "OPENAI_API_KEY": "test-openai"}, clear=True):
            agent = MarketReasoningAgent(use_llm=False)
        self.assertEqual(agent.provider, "gemini")
        self.assertEqual(agent.model, "gemini-3.5-flash")

    def test_openai_key_remains_supported(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-openai"}, clear=True):
            agent = MarketReasoningAgent(use_llm=False)
        self.assertEqual(agent.provider, "openai")
        self.assertEqual(agent.model, "gpt-4o-mini")

    def test_investment_advice_is_blocked_in_local_mode(self):
        response = self.agent.answer("Should I buy AAA?", self.report)
        self.assertEqual(response.tools_used, ["investment_safety_guard"])
        self.assertIn("cannot recommend buying", response.answer)

    def test_memory_resolves_follow_up_ticker(self):
        history = [{"question": "Tell me about BBB risk", "answer": "BBB is high risk."}]
        response = self.agent.answer("What about it?", self.report, conversation_history=history)
        self.assertEqual(response.tools_used, ["get_stock_analysis"])
        self.assertIn("BBB", response.answer)
        self.assertTrue(response.evidence["memory"]["used"])

    def test_empty_and_missing_report_responses(self):
        self.assertIn("Enter a question", self.agent.answer(" ", self.report).answer)
        empty = self.agent.answer("Summarize", {"as_of": None, "results": []})
        self.assertIn("no current stock results", empty.answer)


if __name__ == "__main__":
    unittest.main()
