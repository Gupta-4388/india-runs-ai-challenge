"""
Validation Runner wrapper for the Intelligent Candidate Discovery System.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List

# Add workspace directory to python path
WORKSPACE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(WORKSPACE_DIR))

try:
    from validate_submission import validate_submission
except ImportError:
    validate_submission = None


class ValidationRunner:
    """
    Wrapper to run format verification checks on the submission CSV file.
    """
    def __init__(self, submission_csv_path: Path):
        self.submission_csv_path = submission_csv_path

    def validate(self) -> List[str]:
        """
        Runs the official format validator on the CSV.
        Returns a list of error strings, or an empty list if successful.
        """
        if validate_submission is None:
            return ["Could not import validate_submission.py from the workspace root."]
        
        try:
            return validate_submission(self.submission_csv_path)
        except Exception as exc:
            return [f"Exception occurred during validation: {exc}"]
