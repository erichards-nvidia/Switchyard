"""Integration tests for the HLE benchmark runner.

Mocks AsyncOpenAI and datasets.load_dataset so no credentials or network
access are needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from benchmark.config import BenchmarkConfig, BenchmarkType
from benchmark.runners.hle_runner import (
    _check_answer,
    _extract_answer_from_response,
    _extract_confidence,
    _extract_first_number,
    run_hle,
)


# ---------------------------------------------------------------------------
# Helpers to build mock objects
# ---------------------------------------------------------------------------

HLE_QUESTIONS = [
    {
        "id": "q1",
        "question": "What is 2 + 2?",
        "answer": "4",
        "question_type": "short_answer",
        "choices": [],
    },
    {
        "id": "q2",
        "question": "Capital of France?",
        "answer": "Paris",
        "question_type": "short_answer",
        "choices": [],
    },
    {
        "id": "q3",
        "question": "Which planet is largest?",
        "answer": "1",
        "question_type": "multiple_choice",
        "choices": ["Jupiter", "Saturn", "Earth"],
    },
]


def _make_completion(answer_text: str, confidence: int = 80) -> SimpleNamespace:
    """Build a fake ChatCompletion response."""
    content = (
        f"Explanation: reasoning here\n"
        f"Answer: {answer_text}\n"
        f"Confidence: {confidence}%"
    )
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message)
    return SimpleNamespace(choices=[choice])


class FakeDataset:
    """Minimal stand-in for a HuggingFace Dataset object."""

    def __init__(self, rows: list[dict]):
        self._rows = rows
        self.column_names = list(rows[0].keys()) if rows else []

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, key):
        if isinstance(key, str):
            return [row[key] for row in self._rows]
        return self._rows[key]

    def select(self, indices):
        return FakeDataset([self._rows[i] for i in indices])


def _make_mock_client(answers: dict[str, str]) -> MagicMock:
    """Build a mock AsyncOpenAI client that returns canned answers.

    Args:
        answers: mapping from question substring to answer text.
                 If a question is not matched, returns "I don't know".
    """
    client = MagicMock()

    async def fake_create(**kwargs):
        messages = kwargs.get("messages", [])
        user_msg = ""
        for m in messages:
            if m["role"] == "user":
                user_msg = m["content"]
                break

        for q_substr, answer in answers.items():
            if q_substr.lower() in user_msg.lower():
                return _make_completion(answer)

        return _make_completion("I don't know", confidence=10)

    client.chat.completions.create = AsyncMock(side_effect=fake_create)
    return client


# ---------------------------------------------------------------------------
# Unit tests: answer extraction and scoring helpers
# ---------------------------------------------------------------------------


class TestAnswerExtraction:
    def test_extract_answer_basic(self):
        resp = "Explanation: blah\nAnswer: Paris\nConfidence: 90%"
        assert _extract_answer_from_response(resp) == "Paris"

    def test_extract_answer_missing(self):
        assert _extract_answer_from_response("no answer here") is None

    def test_extract_confidence_percentage(self):
        resp = "Answer: X\nConfidence: 85%"
        assert _extract_confidence(resp) == pytest.approx(0.85)

    def test_extract_confidence_decimal(self):
        resp = "Confidence: 0.7"
        assert _extract_confidence(resp) == pytest.approx(0.7)

    def test_extract_confidence_missing(self):
        assert _extract_confidence("no confidence") is None

    def test_extract_confidence_clamped(self):
        resp = "Confidence: 150%"
        assert _extract_confidence(resp) == 1.0


class TestCheckAnswer:
    def test_exact_match(self):
        assert _check_answer("Paris", "Paris", "short_answer") is True

    def test_case_insensitive(self):
        assert _check_answer("paris", "Paris", "short_answer") is True

    def test_contained_in_prediction(self):
        assert _check_answer("The answer is Paris", "Paris", "short_answer") is True

    def test_numeric_match(self):
        assert _check_answer("The value is 3.14", "3.14", "short_answer") is True

    def test_numeric_close(self):
        assert _check_answer("3.141", "3.14", "short_answer") is True

    def test_wrong_answer(self):
        assert _check_answer("London", "Paris", "short_answer") is False

    def test_multiple_choice_number(self):
        assert _check_answer("1", "1", "multiple_choice") is True

    def test_multiple_choice_letter(self):
        assert _check_answer("a", "a", "multiple_choice") is True


class TestExtractFirstNumber:
    def test_positive(self):
        assert _extract_first_number("value is 42") == pytest.approx(42.0)

    def test_negative(self):
        assert _extract_first_number("temp is -3.5") == pytest.approx(-3.5)

    def test_no_number(self):
        assert _extract_first_number("no numbers") is None


# ---------------------------------------------------------------------------
# Integration tests: full HLE pipeline with mocks
# ---------------------------------------------------------------------------

@pytest.fixture
def hle_config(tmp_path) -> BenchmarkConfig:
    return BenchmarkConfig(
        endpoint_url="http://test:8000/v1",
        model="test-model",
        api_key="test-key",
        results_dir=str(tmp_path / "results"),
    )


class TestHleRunner:
    @patch("benchmark.runners.hle_runner.check_hle_dependencies", return_value=(True, ""))
    def test_scores_correct_answers(self, mock_deps, hle_config):
        """All questions answered correctly -> score = 1.0."""
        answers = {
            "2 + 2": "4",
            "capital of france": "Paris",
            "largest": "1",
        }
        mock_client = _make_mock_client(answers)
        fake_ds = FakeDataset(HLE_QUESTIONS)

        with patch("datasets.load_dataset", return_value=fake_ds), \
             patch("openai.AsyncOpenAI", return_value=mock_client), \
             patch("tqdm.asyncio.tqdm_asyncio"), \
             patch("tqdm.tqdm"):
            result = run_hle(hle_config, max_samples=3, use_cache=False)

        assert result.benchmark == BenchmarkType.HLE
        assert result.model == "test-model"
        assert result.success is True
        assert result.score is not None
        assert result.score == pytest.approx(1.0)
        assert result.metrics["correct"] == 3
        assert result.metrics["total"] == 3

    @patch("benchmark.runners.hle_runner.check_hle_dependencies", return_value=(True, ""))
    def test_scores_incorrect_answers(self, mock_deps, hle_config):
        """All questions answered wrong -> score = 0.0."""
        mock_client = _make_mock_client({})
        fake_ds = FakeDataset(HLE_QUESTIONS)

        with patch("datasets.load_dataset", return_value=fake_ds), \
             patch("openai.AsyncOpenAI", return_value=mock_client), \
             patch("tqdm.asyncio.tqdm_asyncio"), \
             patch("tqdm.tqdm"):
            result = run_hle(hle_config, max_samples=3, use_cache=False)

        assert result.success is True
        assert result.score == pytest.approx(0.0)
        assert result.metrics["correct"] == 0

    @patch("benchmark.runners.hle_runner.check_hle_dependencies", return_value=(True, ""))
    def test_smoke_test_limits_samples(self, mock_deps, hle_config):
        """smoke_test=True should cap at HLE_SMOKE_TEST_MAX_SAMPLES (5)."""
        many_qs = HLE_QUESTIONS * 5  # 15 questions
        for i, q in enumerate(many_qs):
            many_qs[i] = {**q, "id": f"q{i}"}

        mock_client = _make_mock_client({})
        fake_ds = FakeDataset(many_qs)

        with patch("datasets.load_dataset", return_value=fake_ds), \
             patch("openai.AsyncOpenAI", return_value=mock_client), \
             patch("tqdm.asyncio.tqdm_asyncio"), \
             patch("tqdm.tqdm"):
            result = run_hle(hle_config, smoke_test=True, use_cache=False)

        assert result.success is True
        assert result.metrics["total"] == 5

    def test_missing_deps_returns_error(self, hle_config):
        with patch(
            "benchmark.runners.hle_runner.check_hle_dependencies",
            return_value=(False, "Missing dependencies: openai"),
        ):
            result = run_hle(hle_config)

        assert result.success is False
        assert "Missing dependencies" in result.error

    @patch("benchmark.runners.hle_runner.check_hle_dependencies", return_value=(True, ""))
    def test_api_error_returns_error(self, mock_deps, hle_config):
        """An exception from the OpenAI client should be caught."""
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(
            side_effect=Exception("API connection refused")
        )
        fake_ds = FakeDataset(HLE_QUESTIONS[:1])

        with patch("datasets.load_dataset", return_value=fake_ds), \
             patch("openai.AsyncOpenAI", return_value=mock_client), \
             patch("tqdm.asyncio.tqdm_asyncio"), \
             patch("tqdm.tqdm"):
            result = run_hle(hle_config, max_samples=1, use_cache=False)

        assert result.success is True
        assert result.metrics["errors"] == 1
        assert result.metrics["correct"] == 0

    @patch("benchmark.runners.hle_runner.check_hle_dependencies", return_value=(True, ""))
    def test_uses_correct_endpoint_and_model(self, mock_deps, hle_config):
        """Verify the AsyncOpenAI client is created with the right config."""
        mock_client = _make_mock_client({})
        fake_ds = FakeDataset(HLE_QUESTIONS[:1])

        with patch("datasets.load_dataset", return_value=fake_ds), \
             patch("openai.AsyncOpenAI", return_value=mock_client) as mock_cls, \
             patch("tqdm.asyncio.tqdm_asyncio"), \
             patch("tqdm.tqdm"):
            run_hle(hle_config, max_samples=1, use_cache=False)

        mock_cls.assert_called_once_with(
            base_url="http://test:8000/v1",
            api_key="test-key",
            timeout=600.0,
            max_retries=1,
        )
