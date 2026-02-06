"""Progress tracking utilities for benchmark runners.

Provides tqdm-based progress bars with live accuracy display for benchmarks.
"""

import sys
import threading
import time
from contextlib import contextmanager
from typing import Iterator, Optional

from tqdm import tqdm


class ProgressTracker:
    """Progress tracker with live accuracy display.
    
    Wraps tqdm to show both progress and running accuracy metrics.
    
    Example:
        tracker = ProgressTracker(total=100, desc="HLE")
        for result in results:
            tracker.update(correct=result["correct"])
        tracker.close()
        
    Output format:
        HLE: 45%|████████          | 45/100 [02:30<03:00] Accuracy: 67.3% (30/45)
    """
    
    def __init__(
        self,
        total: int,
        desc: str = "Progress",
        unit: str = "sample",
        show_accuracy: bool = True,
        leave: bool = True,
    ):
        """Initialize the progress tracker.
        
        Args:
            total: Total number of items to process
            desc: Description prefix for the progress bar
            unit: Unit name for items (e.g., "sample", "instance")
            show_accuracy: Whether to show running accuracy in postfix
            leave: Whether to leave the progress bar visible after completion
        """
        self.total = total
        self.desc = desc
        self.show_accuracy = show_accuracy
        self.correct = 0
        self.processed = 0
        self.errors = 0
        
        self.pbar = tqdm(
            total=total,
            desc=desc,
            unit=unit,
            leave=leave,
            dynamic_ncols=True,
            file=sys.stderr,
        )
        self._update_postfix()
    
    def _update_postfix(self) -> None:
        """Update the postfix with current accuracy."""
        if not self.show_accuracy:
            return
            
        if self.processed > 0:
            accuracy = self.correct / self.processed * 100
            postfix = f"Acc: {accuracy:.1f}% ({self.correct}/{self.processed})"
            if self.errors > 0:
                postfix += f" Err: {self.errors}"
            self.pbar.set_postfix_str(postfix)
        else:
            self.pbar.set_postfix_str("Acc: --")
    
    def update(self, correct: bool = False, error: bool = False) -> None:
        """Update progress with a new result.
        
        Args:
            correct: Whether this sample was answered correctly
            error: Whether this sample had an error
        """
        self.processed += 1
        if correct:
            self.correct += 1
        if error:
            self.errors += 1
        
        self.pbar.update(1)
        self._update_postfix()
    
    def set_description(self, desc: str) -> None:
        """Update the progress bar description."""
        self.pbar.set_description(desc)
    
    @property
    def accuracy(self) -> Optional[float]:
        """Current running accuracy (0-1 scale)."""
        if self.processed == 0:
            return None
        return self.correct / self.processed
    
    def close(self) -> None:
        """Close the progress bar."""
        self.pbar.close()
    
    def __enter__(self) -> "ProgressTracker":
        return self
    
    def __exit__(self, *args) -> None:
        self.close()


class SpinnerProgress:
    """Indeterminate spinner for subprocess operations.
    
    Shows a spinning animation with elapsed time and optional status messages.
    Useful for subprocess-based benchmarks where we don't know total items.
    
    Example:
        with SpinnerProgress("Running SWE-agent") as spinner:
            spinner.update_status("Processing instance 1/10")
            run_subprocess(...)
            
    Output format:
        Running SWE-agent ⠋ [00:45] Processing instance 1/10
    """
    
    SPINNER_CHARS = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    
    def __init__(self, desc: str = "Processing", show_elapsed: bool = True):
        """Initialize the spinner.
        
        Args:
            desc: Description text to show
            show_elapsed: Whether to show elapsed time
        """
        self.desc = desc
        self.show_elapsed = show_elapsed
        self.status = ""
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._spinner_idx = 0
        self._start_time = 0.0
        self._lock = threading.Lock()
    
    def _format_elapsed(self) -> str:
        """Format elapsed time as MM:SS."""
        elapsed = time.time() - self._start_time
        minutes = int(elapsed // 60)
        seconds = int(elapsed % 60)
        return f"{minutes:02d}:{seconds:02d}"
    
    def _spin(self) -> None:
        """Background thread that updates the spinner."""
        while self._running:
            with self._lock:
                char = self.SPINNER_CHARS[self._spinner_idx % len(self.SPINNER_CHARS)]
                self._spinner_idx += 1
                
                line = f"\r{self.desc} {char}"
                if self.show_elapsed:
                    line += f" [{self._format_elapsed()}]"
                if self.status:
                    line += f" {self.status}"
                line += "    "  # Clear any leftover characters
                
                sys.stderr.write(line)
                sys.stderr.flush()
            
            time.sleep(0.1)
    
    def start(self) -> None:
        """Start the spinner animation."""
        self._running = True
        self._start_time = time.time()
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
    
    def stop(self, final_message: Optional[str] = None) -> None:
        """Stop the spinner animation.
        
        Args:
            final_message: Optional message to display after stopping
        """
        self._running = False
        if self._thread:
            self._thread.join(timeout=0.5)
        
        # Clear the spinner line
        sys.stderr.write("\r" + " " * 80 + "\r")
        
        if final_message:
            sys.stderr.write(f"{self.desc}: {final_message}\n")
        sys.stderr.flush()
    
    def update_status(self, status: str) -> None:
        """Update the status message shown after the spinner.
        
        Args:
            status: Status message to display
        """
        with self._lock:
            self.status = status
    
    def __enter__(self) -> "SpinnerProgress":
        self.start()
        return self
    
    def __exit__(self, *args) -> None:
        self.stop()


@contextmanager
def streaming_progress(
    desc: str,
    parse_progress: Optional[callable] = None,
) -> Iterator["StreamingProgress"]:
    """Context manager for streaming subprocess output with progress.
    
    Args:
        desc: Description for the progress display
        parse_progress: Optional function to parse progress from output lines
                       Should return (current, total, status) or None
                       
    Yields:
        StreamingProgress object to feed output lines
        
    Example:
        def parse_sweagent(line):
            if "instance" in line.lower():
                return (current, total, line)
            return None
            
        with streaming_progress("SWE-agent", parse_sweagent) as progress:
            for line in process.stdout:
                progress.feed(line)
    """
    progress = StreamingProgress(desc, parse_progress)
    progress.start()
    try:
        yield progress
    finally:
        progress.stop()


class StreamingProgress:
    """Progress display that parses streaming subprocess output.
    
    Combines a spinner with optional progress bar when totals are detected.
    """
    
    def __init__(
        self,
        desc: str,
        parse_progress: Optional[callable] = None,
    ):
        """Initialize streaming progress.
        
        Args:
            desc: Description text
            parse_progress: Function to parse progress from lines
        """
        self.desc = desc
        self.parse_progress = parse_progress
        self.spinner = SpinnerProgress(desc)
        self.pbar: Optional[tqdm] = None
        self._total_detected = False
        self._output_lines: list[str] = []
    
    def start(self) -> None:
        """Start the progress display."""
        self.spinner.start()
    
    def stop(self, final_message: Optional[str] = None) -> None:
        """Stop the progress display."""
        if self.pbar:
            self.pbar.close()
        self.spinner.stop(final_message)
    
    def feed(self, line: str) -> None:
        """Feed a line of output to the progress display.
        
        Args:
            line: A line from subprocess output
        """
        self._output_lines.append(line)
        
        if self.parse_progress:
            result = self.parse_progress(line)
            if result:
                current, total, status = result
                
                # Switch to progress bar if we detected a total
                if total and not self._total_detected:
                    self._total_detected = True
                    self.spinner.stop()
                    self.pbar = tqdm(
                        total=total,
                        desc=self.desc,
                        unit="instance",
                        dynamic_ncols=True,
                        file=sys.stderr,
                    )
                    if current:
                        self.pbar.update(current)
                
                if self.pbar and current:
                    # Update to current position
                    diff = current - self.pbar.n
                    if diff > 0:
                        self.pbar.update(diff)
                    if status:
                        self.pbar.set_postfix_str(status[:50])
                elif status:
                    self.spinner.update_status(status[:60])
        else:
            # No parser, just update spinner with last line
            self.spinner.update_status(line.strip()[:60])
    
    @property
    def output(self) -> str:
        """Get all captured output as a string."""
        return "\n".join(self._output_lines)
