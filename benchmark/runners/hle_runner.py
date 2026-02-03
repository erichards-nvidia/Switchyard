"""Humanity's Last Exam (HLE) benchmark runner.

HLE is a multi-modal benchmark at the frontier of human knowledge,
designed to test raw model capability with expert-level academic questions.

Installation:
    uv pip install openai datasets

Documentation:
    https://github.com/centerforaisafety/hle
    https://huggingface.co/datasets/cais/hle
"""

import asyncio
import json
import logging
import os
import re
from pathlib import Path
from typing import Optional

from benchmark.config import BenchmarkConfig, BenchmarkResult, BenchmarkType
from benchmark.utils import timed_execution

logger = logging.getLogger(__name__)

# HLE dataset info
HLE_DATASET = "cais/hle"
HLE_SPLIT = "test"
HLE_SMOKE_TEST_MAX_SAMPLES = 5

# Default parallelization settings (optimized for speed)
DEFAULT_NUM_WORKERS = 100
DEFAULT_MAX_COMPLETION_TOKENS = 32000
DEFAULT_TIMEOUT = 600.0  # 10 minutes per request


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
    
    try:
        from tqdm.asyncio import tqdm_asyncio
    except ImportError:
        missing.append("tqdm")
    
    if missing:
        return False, f"Missing dependencies: {', '.join(missing)}. Run: uv pip install {' '.join(missing)}"
    
    return True, ""


def _get_cache_path(config: BenchmarkConfig, is_baseline: bool) -> Path:
    """Get the path for caching predictions.
    
    Args:
        config: Benchmark configuration
        is_baseline: Whether this is a baseline run
        
    Returns:
        Path to the cache file
    """
    mode = "baseline" if is_baseline else "primary"
    cache_dir = Path(config.results_dir) / "hle_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"hle_{config.model.replace('/', '_')}_{mode}.json"


def _load_cached_predictions(cache_path: Path) -> dict[str, dict]:
    """Load cached predictions from disk.
    
    Args:
        cache_path: Path to the cache file
        
    Returns:
        Dict mapping question IDs to prediction results
    """
    if cache_path.exists():
        try:
            with open(cache_path, "r") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Failed to load cache from {cache_path}: {e}")
    return {}


def _save_cached_predictions(cache_path: Path, predictions: dict[str, dict]) -> None:
    """Save predictions to cache file.
    
    Args:
        cache_path: Path to the cache file
        predictions: Dict mapping question IDs to prediction results
    """
    try:
        with open(cache_path, "w") as f:
            json.dump(predictions, f, indent=2)
    except IOError as e:
        logger.warning(f"Failed to save cache to {cache_path}: {e}")


def run_hle(
    config: BenchmarkConfig,
    max_samples: Optional[int] = None,
    is_baseline: bool = False,
    smoke_test: bool = False,
    num_workers: int = DEFAULT_NUM_WORKERS,
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
    use_cache: bool = True,
) -> BenchmarkResult:
    """Run Humanity's Last Exam benchmark.
    
    Uses async parallelization for high throughput. Supports checkpointing
    to resume failed runs.
    
    Args:
        config: Benchmark configuration
        max_samples: Maximum number of samples to evaluate (None = all)
        is_baseline: Whether to run against the baseline endpoint
        smoke_test: If True, run only 5 samples for quick validation
        num_workers: Number of parallel async workers (default: 50)
        max_completion_tokens: Maximum tokens for model responses (default: 32000)
        use_cache: Whether to use caching for resume on failure (default: True)
        
    Returns:
        BenchmarkResult with score and metrics
    """
    # Run the async implementation
    return asyncio.run(_run_hle_async(
        config=config,
        max_samples=max_samples,
        is_baseline=is_baseline,
        smoke_test=smoke_test,
        num_workers=num_workers,
        max_completion_tokens=max_completion_tokens,
        use_cache=use_cache,
    ))


async def _run_hle_async(
    config: BenchmarkConfig,
    max_samples: Optional[int] = None,
    is_baseline: bool = False,
    smoke_test: bool = False,
    num_workers: int = DEFAULT_NUM_WORKERS,
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
    use_cache: bool = True,
) -> BenchmarkResult:
    """Async implementation of HLE benchmark runner.
    
    Args:
        config: Benchmark configuration
        max_samples: Maximum number of samples to evaluate (None = all)
        is_baseline: Whether to run against the baseline endpoint
        smoke_test: If True, run only 5 samples for quick validation
        num_workers: Number of parallel async workers
        max_completion_tokens: Maximum tokens for model responses
        use_cache: Whether to use caching for resume on failure
        
    Returns:
        BenchmarkResult with score and metrics
    """
    deps_ok, error_msg = check_hle_dependencies()
    if not deps_ok:
        return BenchmarkResult(
            benchmark=BenchmarkType.HLE,
            model=config.model,
            is_baseline=is_baseline,
            error=error_msg,
        )

    if is_baseline:
        api_key_error = config.baseline_api_key_error()
        if api_key_error:
            return BenchmarkResult(
                benchmark=BenchmarkType.HLE,
                model=config.model,
                is_baseline=is_baseline,
                error=api_key_error,
            )
    
    from datasets import load_dataset
    from openai import AsyncOpenAI
    from tqdm.asyncio import tqdm_asyncio
    
    # Determine sample count
    if smoke_test:
        max_samples = HLE_SMOKE_TEST_MAX_SAMPLES
    
    # Set up async OpenAI client
    base_url = config.baseline_url if is_baseline else config.endpoint_url
    client = AsyncOpenAI(
        base_url=base_url,
        api_key=config.api_key,
        timeout=DEFAULT_TIMEOUT,
        max_retries=1,
    )
    
    mode_str = "baseline" if is_baseline else "primary"
    logger.info(f"Running HLE benchmark (endpoint={mode_str}, max_samples={max_samples}, workers={num_workers})")
    
    try:
        # Load dataset
        logger.info(f"Loading HLE dataset from {HLE_DATASET}")
        dataset = load_dataset(HLE_DATASET, split=HLE_SPLIT)
        
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
        
        # Convert to list for easier handling
        questions = [dict(zip(dataset.column_names, values)) for values in zip(*[dataset[col] for col in dataset.column_names])]
        
        # Load cached predictions if enabled
        cache_path = _get_cache_path(config, is_baseline)
        predictions: dict[str, dict] = {}
        if use_cache:
            predictions = _load_cached_predictions(cache_path)
            cached_count = len(predictions)
            if cached_count > 0:
                logger.info(f"Loaded {cached_count} cached predictions from {cache_path}")
        
        # Filter out already-processed questions
        questions_to_process = [
            q for q in questions 
            if q.get("id", str(questions.index(q))) not in predictions
        ]
        
        logger.info(f"Evaluating {len(questions_to_process)} samples ({len(predictions)} cached)")
        
        # Create semaphore for rate limiting
        semaphore = asyncio.Semaphore(num_workers)
        
        async def evaluate_with_semaphore(question: dict) -> tuple[str, dict]:
            """Evaluate a single question with semaphore-based rate limiting."""
            async with semaphore:
                question_id = question.get("id", str(questions.index(question)))
                try:
                    result = await _evaluate_sample_async(
                        client,
                        config.model,
                        question,
                        max_completion_tokens,
                    )
                    return question_id, result
                except Exception as e:
                    logger.warning(f"Question {question_id} failed: {e}")
                    return question_id, {"correct": False, "error": str(e)}
        
        with timed_execution() as timing:
            if questions_to_process:
                # Create tasks for all questions
                tasks = [
                    asyncio.create_task(evaluate_with_semaphore(q)) 
                    for q in questions_to_process
                ]
                
                # Track accuracy incrementally (starting from cached results)
                correct_so_far = sum(1 for r in predictions.values() if r.get("correct", False))
                total_so_far = len(predictions)
                
                # Process with progress bar that shows accuracy
                from tqdm import tqdm
                pbar = tqdm(
                    total=len(tasks),
                    desc=f"HLE ({mode_str})",
                    unit="sample",
                )
                
                # Update initial accuracy from cache
                if total_so_far > 0:
                    acc_pct = 100 * correct_so_far / total_so_far
                    pbar.set_postfix_str(f"Acc: {acc_pct:.1f}% ({correct_so_far}/{total_so_far})")
                
                # Process tasks as they complete
                for coro in asyncio.as_completed(tasks):
                    question_id, result = await coro
                    predictions[question_id] = result
                    
                    # Update accuracy tracking
                    total_so_far += 1
                    if result.get("correct", False):
                        correct_so_far += 1
                    
                    acc_pct = 100 * correct_so_far / total_so_far
                    pbar.set_postfix_str(f"Acc: {acc_pct:.1f}% ({correct_so_far}/{total_so_far})")
                    pbar.update(1)
                    
                    # Save cache periodically (every 50 samples)
                    if use_cache and total_so_far % 50 == 0:
                        _save_cached_predictions(cache_path, predictions)
                
                pbar.close()
                
                # Save final cache
                if use_cache:
                    _save_cached_predictions(cache_path, predictions)
                    logger.info(f"Saved {len(predictions)} predictions to {cache_path}")
        
        # Calculate metrics from all predictions (cached + new)
        all_results = list(predictions.values())
        correct = sum(1 for r in all_results if r.get("correct", False))
        total = len(all_results)
        errors = sum(1 for r in all_results if r.get("error"))
        accuracy = correct / total if total > 0 else 0.0
        
        # Calculate calibration error if confidence scores available
        confidences = [r.get("confidence") for r in all_results if r.get("confidence") is not None]
        calibration_error = _calculate_calibration_error(all_results) if confidences else None
        
        metrics = {
            "correct": correct,
            "total": total,
            "accuracy": accuracy,
            "errors": errors,
            "cached": len(predictions) - len(questions_to_process),
            "num_workers": num_workers,
        }
        if calibration_error is not None:
            metrics["calibration_error"] = calibration_error
        
        return BenchmarkResult(
            benchmark=BenchmarkType.HLE,
            model=config.model,
            score=accuracy,
            metrics=metrics,
            is_baseline=is_baseline,
            duration_seconds=timing["duration_seconds"],
        )
        
    except Exception as e:
        logger.exception("HLE benchmark failed")
        return BenchmarkResult(
            benchmark=BenchmarkType.HLE,
            model=config.model,
            is_baseline=is_baseline,
            error=str(e),
        )


async def _evaluate_sample_async(
    client,
    model: str,
    sample: dict,
    max_completion_tokens: int,
) -> dict:
    """Evaluate a single HLE sample asynchronously.
    
    Args:
        client: AsyncOpenAI client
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
    
    # Build the prompt (following official HLE format)
    system_prompt = (
        "Your response should be in the following format:\n"
        "Explanation: {your explanation for your answer choice}\n"
        "Answer: {your chosen answer}\n"
        "Confidence: {your confidence score between 0% and 100% for your answer}"
    )
    
    if question_type == "multiple_choice" and choices:
        choices_text = "\n".join(f"{i+1}. {c}" for i, c in enumerate(choices))
        user_prompt = f"{question}\n\nChoices:\n{choices_text}"
    else:
        user_prompt = question
    
    # Get model response
    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_completion_tokens,
        temperature=0,
    )
    
    content = response.choices[0].message.content
    prediction = content.strip() if content else ""
    
    # Extract answer from structured response
    extracted_answer = _extract_answer_from_response(prediction)
    
    # Evaluate correctness
    correct = _check_answer(extracted_answer or prediction, answer, question_type)
    
    # Extract confidence if present
    confidence = _extract_confidence(prediction)
    
    result = {
        "correct": correct,
        "prediction": prediction,
        "extracted_answer": extracted_answer,
        "answer": answer,
        "question_type": question_type,
    }
    if confidence is not None:
        result["confidence"] = confidence
    
    return result


def _extract_answer_from_response(response: str) -> Optional[str]:
    """Extract the answer from a structured response.
    
    Args:
        response: Full model response
        
    Returns:
        Extracted answer or None if not found
    """
    # Look for "Answer: X" pattern
    match = re.search(r"Answer:\s*(.+?)(?:\n|$)", response, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def _extract_confidence(response: str) -> Optional[float]:
    """Extract confidence score from response.
    
    Args:
        response: Full model response
        
    Returns:
        Confidence as float (0-1) or None if not found
    """
    match = re.search(r"Confidence:\s*(\d+(?:\.\d+)?)\s*%?", response, re.IGNORECASE)
    if match:
        value = float(match.group(1))
        # Convert percentage to decimal if > 1
        if value > 1:
            value = value / 100
        return min(max(value, 0.0), 1.0)
    return None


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
    num_workers: int = DEFAULT_NUM_WORKERS,
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
) -> tuple[BenchmarkResult, Optional[BenchmarkResult]]:
    """Run HLE against primary endpoint and optionally compare with baseline.
    
    Args:
        config: Benchmark configuration
        max_samples: Maximum number of samples
        smoke_test: If True, run minimal subset
        num_workers: Number of parallel async workers
        max_completion_tokens: Maximum tokens for model responses
        
    Returns:
        Tuple of (primary_result, baseline_result or None)
    """
    # Run against primary endpoint
    primary_result = run_hle(
        config,
        max_samples=max_samples,
        is_baseline=False,
        smoke_test=smoke_test,
        num_workers=num_workers,
        max_completion_tokens=max_completion_tokens,
    )
    
    # Run baseline if configured
    baseline_result = None
    if config.run_baseline:
        baseline_result = run_hle(
            config,
            max_samples=max_samples,
            is_baseline=True,
            smoke_test=smoke_test,
            num_workers=num_workers,
            max_completion_tokens=max_completion_tokens,
        )
    
    return primary_result, baseline_result


def clear_hle_cache(config: BenchmarkConfig, is_baseline: Optional[bool] = None) -> None:
    """Clear cached HLE predictions.
    
    Args:
        config: Benchmark configuration
        is_baseline: If specified, only clear cache for that mode.
                    If None, clear both primary and baseline caches.
    """
    modes = [is_baseline] if is_baseline is not None else [False, True]
    for mode in modes:
        cache_path = _get_cache_path(config, mode)
        if cache_path.exists():
            cache_path.unlink()
            mode_str = "baseline" if mode else "primary"
            logger.info(f"Cleared HLE cache for {mode_str}: {cache_path}")
