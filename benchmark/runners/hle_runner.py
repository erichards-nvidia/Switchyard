"""Humanity's Last Exam (HLE) benchmark runner.

HLE is a multi-modal benchmark at the frontier of human knowledge,
designed to test raw model capability with expert-level academic questions.

Installation:
    uv pip install openai datasets

Documentation:
    https://github.com/centerforaisafety/hle
    https://huggingface.co/datasets/cais/hle
"""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

from benchmark.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from benchmark.utils import timed_execution

logger = logging.getLogger(__name__)

# HLE dataset info
HLE_DATASET = "cais/hle"
HLE_SPLIT = "test"
HLE_SMOKE_TEST_MAX_SAMPLES = 5


def check_hle_dependencies() -> tuple[bool, str]:
    """Check if HLE dependencies are installed."""
    missing = []
    
    try:
        import openai
    except ImportError:
        missing.append("openai")
    
    try:
        from datasets import load_dataset
    except ImportError:
        missing.append("datasets")
    
    if missing:
        return False, f"Missing dependencies: {', '.join(missing)}. Run: uv pip install {' '.join(missing)}"
    
    return True, ""


def run_hle(
    config: BenchmarkConfig,
    max_samples: Optional[int] = None,
    via_proxy: bool = True,
    smoke_test: bool = False,
    num_workers: int = 10,
    max_completion_tokens: int = 8192,
) -> BenchmarkResult:
    """Run Humanity's Last Exam benchmark.
    
    Args:
        config: Benchmark configuration
        max_samples: Maximum number of samples to evaluate (None = all)
        via_proxy: Whether to run through the proxy or direct
        smoke_test: If True, run only 5 samples for quick validation
        num_workers: Number of parallel workers for API calls
        max_completion_tokens: Maximum tokens for model responses
        
    Returns:
        BenchmarkResult with score and metrics
    """
    deps_ok, error_msg = check_hle_dependencies()
    if not deps_ok:
        return BenchmarkResult(
            benchmark=BenchmarkType.HLE,
            model=config.model,
            via_proxy=via_proxy,
            error=error_msg,
        )

    if not via_proxy:
        api_key_error = config.direct_api_key_error()
        if api_key_error:
            return BenchmarkResult(
                benchmark=BenchmarkType.HLE,
                model=config.model,
                via_proxy=via_proxy,
                error=api_key_error,
            )
    
    from datasets import load_dataset
    from openai import OpenAI
    
    # Determine sample count
    if smoke_test:
        max_samples = HLE_SMOKE_TEST_MAX_SAMPLES
    
    # Set up OpenAI client pointing to proxy or direct
    base_url = config.proxy_url if via_proxy else config.direct_url
    client = OpenAI(base_url=base_url, api_key=config.api_key)
    
    logger.info(f"Running HLE benchmark (via_proxy={via_proxy}, max_samples={max_samples})")
    
    try:
        # Load dataset
        logger.info(f"Loading HLE dataset from {HLE_DATASET}")
        dataset = load_dataset(HLE_DATASET, split=HLE_SPLIT)
        
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
        
        logger.info(f"Evaluating {len(dataset)} samples")
        
        results = []
        with timed_execution() as timing:
            # Process samples in parallel
            with ThreadPoolExecutor(max_workers=num_workers) as executor:
                futures = {
                    executor.submit(
                        _evaluate_sample,
                        client,
                        config.model,
                        sample,
                        max_completion_tokens,
                    ): i
                    for i, sample in enumerate(dataset)
                }
                
                for future in as_completed(futures):
                    idx = futures[future]
                    try:
                        result = future.result()
                        results.append(result)
                        if (idx + 1) % 10 == 0:
                            logger.info(f"Processed {idx + 1}/{len(dataset)} samples")
                    except Exception as e:
                        logger.warning(f"Sample {idx} failed: {e}")
                        results.append({"correct": False, "error": str(e)})
        
        # Calculate metrics
        correct = sum(1 for r in results if r.get("correct", False))
        total = len(results)
        accuracy = correct / total if total > 0 else 0.0
        
        # Calculate calibration error if confidence scores available
        confidences = [r.get("confidence") for r in results if r.get("confidence") is not None]
        calibration_error = _calculate_calibration_error(results) if confidences else None
        
        metrics = {
            "correct": correct,
            "total": total,
            "accuracy": accuracy,
        }
        if calibration_error is not None:
            metrics["calibration_error"] = calibration_error
        
        return BenchmarkResult(
            benchmark=BenchmarkType.HLE,
            model=config.model,
            score=accuracy,
            metrics=metrics,
            via_proxy=via_proxy,
            duration_seconds=timing["duration_seconds"],
        )
        
    except Exception as e:
        logger.exception("HLE benchmark failed")
        return BenchmarkResult(
            benchmark=BenchmarkType.HLE,
            model=config.model,
            via_proxy=via_proxy,
            error=str(e),
        )


def _evaluate_sample(
    client,
    model: str,
    sample: dict,
    max_completion_tokens: int,
) -> dict:
    """Evaluate a single HLE sample.
    
    Args:
        client: OpenAI client
        model: Model identifier
        sample: HLE dataset sample
        max_completion_tokens: Maximum tokens for response
        
    Returns:
        Dict with 'correct', 'prediction', 'answer', and optionally 'confidence'
    """
    question = sample.get("question", "")
    answer = sample.get("answer", "")
    question_type = sample.get("question_type", "short_answer")
    choices = sample.get("choices", [])
    
    # Build the prompt
    if question_type == "multiple_choice" and choices:
        choices_text = "\n".join(f"{i+1}. {c}" for i, c in enumerate(choices))
        prompt = f"{question}\n\nChoices:\n{choices_text}\n\nProvide your answer as just the number (1, 2, 3, etc.)."
    else:
        prompt = f"{question}\n\nProvide a concise answer."
    
    # Get model response
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_completion_tokens,
        temperature=0,
    )
    
    prediction = response.choices[0].message.content.strip()
    
    # Evaluate correctness
    correct = _check_answer(prediction, answer, question_type)
    
    return {
        "correct": correct,
        "prediction": prediction,
        "answer": answer,
        "question_type": question_type,
    }


def _check_answer(prediction: str, answer: str, question_type: str) -> bool:
    """Check if the prediction matches the expected answer.
    
    Args:
        prediction: Model's prediction
        answer: Expected answer
        question_type: Type of question (multiple_choice, short_answer, etc.)
        
    Returns:
        True if correct, False otherwise
    """
    # Normalize both strings
    pred_norm = prediction.lower().strip()
    ans_norm = answer.lower().strip()
    
    # Direct match
    if pred_norm == ans_norm:
        return True
    
    # For multiple choice, check if the answer letter/number is in the prediction
    if question_type == "multiple_choice":
        # Check for number match (1, 2, 3, etc.)
        pred_numbers = re.findall(r'\d+', pred_norm)
        if pred_numbers and pred_numbers[0] == ans_norm:
            return True
        
        # Check for letter match (A, B, C, etc.)
        pred_letters = re.findall(r'[a-d]', pred_norm)
        if pred_letters and pred_letters[0] == ans_norm:
            return True
    
    # For short answer, check if answer is contained in prediction
    if ans_norm in pred_norm:
        return True
    
    # Numerical comparison for math answers
    pred_num = _extract_first_number(pred_norm)
    ans_num = _extract_first_number(ans_norm)
    if pred_num is not None and ans_num is not None:
        if abs(pred_num - ans_num) < 0.01:
            return True
    
    return False


def _extract_first_number(text: str) -> Optional[float]:
    """Extract the first numeric value from a string, if present."""
    match = re.search(r"-?\d+\.?\d*", text)
    if not match:
        return None
    try:
        return float(match.group())
    except ValueError:
        return None


def _calculate_calibration_error(results: list[dict]) -> Optional[float]:
    """Calculate Expected Calibration Error (ECE).
    
    Args:
        results: List of evaluation results with 'correct' and 'confidence'
        
    Returns:
        ECE score or None if no confidence scores available
    """
    # Filter results with confidence scores
    scored = [(r["correct"], r["confidence"]) for r in results if r.get("confidence") is not None]
    
    if not scored:
        return None
    
    # Bin by confidence
    n_bins = 10
    bins = [[] for _ in range(n_bins)]
    
    for correct, conf in scored:
        bin_idx = min(int(conf * n_bins), n_bins - 1)
        bins[bin_idx].append((correct, conf))
    
    # Calculate ECE
    ece = 0.0
    total = len(scored)
    
    for bin_samples in bins:
        if bin_samples:
            bin_acc = sum(c for c, _ in bin_samples) / len(bin_samples)
            bin_conf = sum(conf for _, conf in bin_samples) / len(bin_samples)
            ece += len(bin_samples) / total * abs(bin_acc - bin_conf)
    
    return ece


def run_hle_comparison(
    config: BenchmarkConfig,
    max_samples: Optional[int] = None,
    smoke_test: bool = False,
) -> tuple[BenchmarkResult, Optional[BenchmarkResult]]:
    """Run HLE through proxy and optionally compare with baseline.
    
    Args:
        config: Benchmark configuration
        max_samples: Maximum number of samples
        smoke_test: If True, run minimal subset
        
    Returns:
        Tuple of (proxy_result, baseline_result or None)
    """
    # Run through proxy
    proxy_result = run_hle(
        config,
        max_samples=max_samples,
        via_proxy=True,
        smoke_test=smoke_test,
    )
    
    # Run baseline if configured
    baseline_result = None
    if config.run_baseline:
        baseline_result = run_hle(
            config,
            max_samples=max_samples,
            via_proxy=False,
            smoke_test=smoke_test,
        )
    
    return proxy_result, baseline_result
