"""Typed, streaming readers for the Redrob candidate dataset.

``candidates.jsonl`` is processed one line at a time.  The loader never retains
the complete corpus and can either skip malformed rows with diagnostics or fail
fast.  The dataclasses below cover every property in ``candidate_schema.json``.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, TypeVar

RawCandidate = dict[str, Any]
ErrorMode = Literal["skip", "raise"]
T = TypeVar("T")

_CANDIDATE_ID = re.compile(r"^CAND_[0-9]{7}$")
_COMPANY_SIZES = {"1-10", "11-50", "51-200", "201-500", "501-1000", "1001-5000", "5001-10000", "10001+"}
_EDUCATION_TIERS = {"tier_1", "tier_2", "tier_3", "tier_4", "unknown"}
_SKILL_LEVELS = {"beginner", "intermediate", "advanced", "expert"}
_LANGUAGE_LEVELS = {"basic", "conversational", "professional", "native"}
_WORK_MODES = {"remote", "hybrid", "onsite", "flexible"}


class CandidateDataError(ValueError):
    """A malformed candidate record, enriched with its source location."""

    def __init__(self, message: str, *, path: Path | None = None, line_number: int | None = None) -> None:
        self.path = path
        self.line_number = line_number
        location = f"{path}:{line_number}" if path and line_number else str(path or "candidate")
        super().__init__(f"{location}: {message}")


@dataclass(frozen=True, slots=True)
class Profile:
    anonymized_name: str
    headline: str
    summary: str
    location: str
    country: str
    years_of_experience: float
    current_title: str
    current_company: str
    current_company_size: str
    current_industry: str


@dataclass(frozen=True, slots=True)
class CareerEntry:
    company: str
    title: str
    start_date: date
    end_date: date | None
    duration_months: int
    is_current: bool
    industry: str
    company_size: str
    description: str


@dataclass(frozen=True, slots=True)
class EducationEntry:
    institution: str
    degree: str
    field_of_study: str
    start_year: int
    end_year: int
    grade: str | None = None
    tier: str | None = None


@dataclass(frozen=True, slots=True)
class Skill:
    name: str
    proficiency: str
    endorsements: int
    duration_months: int | None = None


@dataclass(frozen=True, slots=True)
class Certification:
    name: str
    issuer: str
    year: int


@dataclass(frozen=True, slots=True)
class Language:
    language: str
    proficiency: str


@dataclass(frozen=True, slots=True)
class SalaryRange:
    min: float
    max: float


@dataclass(frozen=True, slots=True)
class RedrobSignals:
    profile_completeness_score: float
    signup_date: date
    last_active_date: date
    open_to_work_flag: bool
    profile_views_received_30d: int
    applications_submitted_30d: int
    recruiter_response_rate: float
    avg_response_time_hours: float
    skill_assessment_scores: dict[str, float]
    connection_count: int
    endorsements_received: int
    notice_period_days: int
    expected_salary_range_inr_lpa: SalaryRange
    preferred_work_mode: str
    willing_to_relocate: bool
    github_activity_score: float
    search_appearance_30d: int
    saved_by_recruiters_30d: int
    interview_completion_rate: float
    offer_acceptance_rate: float
    verified_email: bool
    verified_phone: bool
    linkedin_connected: bool


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    candidate_id: str
    profile: Profile
    career_history: tuple[CareerEntry, ...]
    education: tuple[EducationEntry, ...]
    skills: tuple[Skill, ...]
    redrob_signals: RedrobSignals
    certifications: tuple[Certification, ...] = ()
    languages: tuple[Language, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a serialisable dictionary; dates are emitted as ISO strings."""

        value = asdict(self)

        def convert(item: Any) -> Any:
            if isinstance(item, date):
                return item.isoformat()
            if isinstance(item, dict):
                return {key: convert(child) for key, child in item.items()}
            if isinstance(item, (list, tuple)):
                return [convert(child) for child in item]
            return item

        return convert(value)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "CandidateRecord":
        """Parse and validate one record against the released schema."""

        root = _Object(value, "candidate")
        candidate_id = root.string("candidate_id")
        if not _CANDIDATE_ID.fullmatch(candidate_id):
            raise ValueError("candidate_id must match CAND_XXXXXXX")

        profile_obj = root.object("profile")
        years = profile_obj.number("years_of_experience", minimum=0, maximum=50)
        company_size = profile_obj.enum("current_company_size", _COMPANY_SIZES)
        profile = Profile(
            anonymized_name=profile_obj.string("anonymized_name"),
            headline=profile_obj.string("headline"),
            summary=profile_obj.string("summary"),
            location=profile_obj.string("location"),
            country=profile_obj.string("country"),
            years_of_experience=years,
            current_title=profile_obj.string("current_title"),
            current_company=profile_obj.string("current_company"),
            current_company_size=company_size,
            current_industry=profile_obj.string("current_industry"),
        )

        careers = tuple(_parse_career(item, f"career_history[{i}]") for i, item in enumerate(root.array("career_history", 1, 10)))
        education = tuple(_parse_education(item, f"education[{i}]") for i, item in enumerate(root.array("education", 0, 5)))
        skills = tuple(_parse_skill(item, f"skills[{i}]") for i, item in enumerate(root.array("skills", 0)))
        certifications = tuple(_parse_certification(item, f"certifications[{i}]") for i, item in enumerate(root.array("certifications", 0, required=False)))
        languages = tuple(_parse_language(item, f"languages[{i}]") for i, item in enumerate(root.array("languages", 0, required=False)))
        signals = _parse_signals(root.object("redrob_signals"))
        return cls(candidate_id, profile, careers, education, skills, signals, certifications, languages)


@dataclass(slots=True)
class LoaderStats:
    lines_read: int = 0
    records_yielded: int = 0
    blank_lines: int = 0
    malformed_records: int = 0


@dataclass(slots=True)
class CandidateLoader:
    """Stream candidate dictionaries or typed records from JSONL/JSONL.GZ.

    ``on_error='skip'`` continues after bad lines and stores a bounded set of
    diagnostics in :attr:`errors`.  Use ``on_error='raise'`` for strict jobs.
    """

    path: str | Path
    validate: bool = True
    on_error: ErrorMode = "skip"
    max_recorded_errors: int = 100
    error_handler: Callable[[CandidateDataError], None] | None = None
    stats: LoaderStats = field(default_factory=LoaderStats, init=False)
    errors: deque[CandidateDataError] = field(init=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if self.on_error not in {"skip", "raise"}:
            raise ValueError("on_error must be 'skip' or 'raise'")
        self.errors = deque(maxlen=max(0, self.max_recorded_errors))

    def __iter__(self) -> Iterator[RawCandidate]:
        return self.iter_candidates()

    def iter_candidates(self, *, limit: int | None = None) -> Iterator[RawCandidate]:
        """Yield raw dictionaries, validating every schema field when enabled."""

        for raw, line_number in self._iter_raw_records():
            if self.validate:
                try:
                    CandidateRecord.from_mapping(raw)
                except (KeyError, TypeError, ValueError) as exc:
                    self._handle_error(str(exc), line_number)
                    continue
            self.stats.records_yielded += 1
            yield raw
            if limit is not None and self.stats.records_yielded >= limit:
                return

    def iter_models(self, *, limit: int | None = None) -> Iterator[CandidateRecord]:
        """Yield fully typed records with ISO date strings parsed to ``date``."""

        for raw, line_number in self._iter_raw_records():
            try:
                model = CandidateRecord.from_mapping(raw)
            except (KeyError, TypeError, ValueError) as exc:
                self._handle_error(str(exc), line_number)
                continue
            self.stats.records_yielded += 1
            yield model
            if limit is not None and self.stats.records_yielded >= limit:
                return

    def _iter_raw_records(self) -> Iterator[tuple[RawCandidate, int]]:
        path = Path(self.path)
        if not path.is_file():
            raise FileNotFoundError(f"Candidate file not found: {path}")
        suffixes = [suffix.lower() for suffix in path.suffixes]
        compressed = suffixes[-2:] in ([".jsonl", ".gz"], [".ndjson", ".gz"])
        if path.suffix.lower() == ".json":
            # Retained for the small bundled sample; the 100K corpus uses the
            # streaming JSONL branch below.
            with path.open("r", encoding="utf-8-sig") as handle:
                values = json.load(handle)
            if not isinstance(values, list):
                raise CandidateDataError("JSON input must contain an array", path=path)
            for index, value in enumerate(values, start=1):
                self.stats.lines_read += 1
                if not isinstance(value, dict):
                    self._handle_error("record must be a JSON object", index)
                    continue
                yield value, index
            return
        if not compressed and path.suffix.lower() not in {".jsonl", ".ndjson"}:
            raise CandidateDataError("expected .jsonl, .ndjson, .json, or a gzip variant", path=path)

        opener = gzip.open if compressed else open
        with opener(path, "rt", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                self.stats.lines_read += 1
                if not line.strip():
                    self.stats.blank_lines += 1
                    continue
                try:
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise TypeError("record must be a JSON object")
                except (json.JSONDecodeError, TypeError) as exc:
                    self._handle_error(str(exc), line_number)
                    continue
                yield value, line_number

    def _handle_error(self, message: str, line_number: int) -> None:
        error = CandidateDataError(message, path=Path(self.path), line_number=line_number)
        self.stats.malformed_records += 1
        if self.error_handler:
            self.error_handler(error)
        if self.on_error == "raise":
            raise error
        self.errors.append(error)


class _Object:
    """Small schema-validation helper with useful field paths."""

    def __init__(self, value: Mapping[str, Any], path: str) -> None:
        if not isinstance(value, Mapping):
            raise TypeError(f"{path} must be an object")
        self.value, self.path = value, path

    def _get(self, key: str, *, required: bool = True, default: Any = None) -> Any:
        if key not in self.value:
            if required:
                raise KeyError(f"{self.path}.{key} is required")
            return default
        return self.value[key]

    def string(self, key: str, *, required: bool = True, nullable: bool = False) -> str | None:
        value = self._get(key, required=required)
        if value is None and (nullable or not required):
            return None
        if not isinstance(value, str):
            raise TypeError(f"{self.path}.{key} must be a string")
        return value

    def integer(self, key: str, *, minimum: int | None = None, maximum: int | None = None, required: bool = True) -> int | None:
        value = self._get(key, required=required)
        if value is None and not required:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{self.path}.{key} must be an integer")
        _range(value, f"{self.path}.{key}", minimum, maximum)
        return value

    def number(self, key: str, *, minimum: float | None = None, maximum: float | None = None) -> float:
        value = self._get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{self.path}.{key} must be a number")
        result = float(value)
        _range(result, f"{self.path}.{key}", minimum, maximum)
        return result

    def boolean(self, key: str) -> bool:
        value = self._get(key)
        if not isinstance(value, bool):
            raise TypeError(f"{self.path}.{key} must be a boolean")
        return value

    def enum(self, key: str, allowed: set[str]) -> str:
        value = self.string(key)
        if value not in allowed:
            raise ValueError(f"{self.path}.{key} must be one of {sorted(allowed)}")
        return value

    def date(self, key: str, *, nullable: bool = False) -> date | None:
        value = self.string(key, nullable=nullable)
        if value is None:
            return None
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"{self.path}.{key} must be an ISO date") from exc

    def object(self, key: str) -> "_Object":
        return _Object(self._get(key), f"{self.path}.{key}")

    def array(self, key: str, minimum: int, maximum: int | None = None, *, required: bool = True) -> list[Mapping[str, Any]]:
        value = self._get(key, required=required, default=[])
        if not isinstance(value, list):
            raise TypeError(f"{self.path}.{key} must be an array")
        if len(value) < minimum or (maximum is not None and len(value) > maximum):
            raise ValueError(f"{self.path}.{key} has invalid length {len(value)}")
        if any(not isinstance(item, Mapping) for item in value):
            raise TypeError(f"{self.path}.{key} items must be objects")
        return value


def _range(value: float, path: str, minimum: float | None, maximum: float | None) -> None:
    if minimum is not None and value < minimum:
        raise ValueError(f"{path} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{path} must be <= {maximum}")


def _parse_career(value: Mapping[str, Any], path: str) -> CareerEntry:
    obj = _Object(value, path)
    return CareerEntry(obj.string("company"), obj.string("title"), obj.date("start_date"), obj.date("end_date", nullable=True), obj.integer("duration_months", minimum=0), obj.boolean("is_current"), obj.string("industry"), obj.enum("company_size", _COMPANY_SIZES), obj.string("description"))


def _parse_education(value: Mapping[str, Any], path: str) -> EducationEntry:
    obj = _Object(value, path)
    tier = obj.string("tier", required=False)
    if tier is not None and tier not in _EDUCATION_TIERS:
        raise ValueError(f"{path}.tier must be one of {sorted(_EDUCATION_TIERS)}")
    return EducationEntry(obj.string("institution"), obj.string("degree"), obj.string("field_of_study"), obj.integer("start_year", minimum=1970, maximum=2030), obj.integer("end_year", minimum=1970, maximum=2035), obj.string("grade", required=False, nullable=True), tier)


def _parse_skill(value: Mapping[str, Any], path: str) -> Skill:
    obj = _Object(value, path)
    return Skill(obj.string("name"), obj.enum("proficiency", _SKILL_LEVELS), obj.integer("endorsements", minimum=0), obj.integer("duration_months", minimum=0, required=False))


def _parse_certification(value: Mapping[str, Any], path: str) -> Certification:
    obj = _Object(value, path)
    return Certification(obj.string("name"), obj.string("issuer"), obj.integer("year"))


def _parse_language(value: Mapping[str, Any], path: str) -> Language:
    obj = _Object(value, path)
    return Language(obj.string("language"), obj.enum("proficiency", _LANGUAGE_LEVELS))


def _parse_signals(obj: _Object) -> RedrobSignals:
    assessments_obj = obj._get("skill_assessment_scores")
    if not isinstance(assessments_obj, Mapping):
        raise TypeError(f"{obj.path}.skill_assessment_scores must be an object")
    assessments: dict[str, float] = {}
    for name, score in assessments_obj.items():
        if not isinstance(name, str) or isinstance(score, bool) or not isinstance(score, (int, float)):
            raise TypeError(f"{obj.path}.skill_assessment_scores must map strings to numbers")
        score = float(score); _range(score, f"{obj.path}.skill_assessment_scores.{name}", 0, 100); assessments[name] = score
    salary_obj = obj.object("expected_salary_range_inr_lpa")
    salary = SalaryRange(salary_obj.number("min", minimum=0), salary_obj.number("max", minimum=0))
    return RedrobSignals(
        obj.number("profile_completeness_score", minimum=0, maximum=100), obj.date("signup_date"), obj.date("last_active_date"), obj.boolean("open_to_work_flag"),
        obj.integer("profile_views_received_30d", minimum=0), obj.integer("applications_submitted_30d", minimum=0), obj.number("recruiter_response_rate", minimum=0, maximum=1), obj.number("avg_response_time_hours", minimum=0), assessments,
        obj.integer("connection_count", minimum=0), obj.integer("endorsements_received", minimum=0), obj.integer("notice_period_days", minimum=0, maximum=180), salary, obj.enum("preferred_work_mode", _WORK_MODES), obj.boolean("willing_to_relocate"),
        obj.number("github_activity_score", minimum=-1, maximum=100), obj.integer("search_appearance_30d", minimum=0), obj.integer("saved_by_recruiters_30d", minimum=0), obj.number("interview_completion_rate", minimum=0, maximum=1), obj.number("offer_acceptance_rate", minimum=-1, maximum=1),
        obj.boolean("verified_email"), obj.boolean("verified_phone"), obj.boolean("linkedin_connected"),
    )


def load_candidates(path: str | Path, *, limit: int | None = None, validate: bool = True, on_error: ErrorMode = "skip") -> Iterator[RawCandidate]:
    """Convenience streaming API compatible with the rest of the pipeline."""

    return CandidateLoader(path, validate=validate, on_error=on_error).iter_candidates(limit=limit)
