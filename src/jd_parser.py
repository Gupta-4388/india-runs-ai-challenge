"""Extract structured hiring requirements from DOCX or text job descriptions."""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree

WORD_NAMESPACE = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
WORD = {"w": WORD_NAMESPACE}


@dataclass(frozen=True, slots=True)
class SkillRequirement:
    """A normalized skill plus the source statement that supports it."""

    name: str
    evidence: str


@dataclass(frozen=True, slots=True)
class ExperienceRequirement:
    minimum_years: float
    maximum_years: float
    preferred_minimum_years: float | None = None
    preferred_maximum_years: float | None = None
    flexible: bool = False
    notes: tuple[str, ...] = ()

    @property
    def range(self) -> tuple[float, float]:
        return self.minimum_years, self.maximum_years


@dataclass(frozen=True, slots=True)
class Requirement:
    """Structured interpretation of a hiring brief.

    The compatibility properties at the bottom keep the existing feature and
    scoring modules decoupled from the richer representation.
    """

    title: str
    required_skills: tuple[SkillRequirement, ...]
    preferred_skills: tuple[SkillRequirement, ...]
    experience: ExperienceRequirement | None
    industries: tuple[str, ...]
    product_vs_services_preference: str
    behavioral_expectations: tuple[str, ...]
    location_preferences: tuple[str, ...]
    location_notes: tuple[str, ...]
    negative_signals: tuple[str, ...]
    raw_text: str
    sections: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def experience_range(self) -> tuple[float, float] | None:
        return self.experience.range if self.experience else None

    @property
    def locations(self) -> tuple[str, ...]:
        return self.location_preferences

    @property
    def required_terms(self) -> tuple[str, ...]:
        return tuple(skill.name for skill in self.required_skills)

    @property
    def preferred_terms(self) -> tuple[str, ...]:
        return tuple(skill.name for skill in self.preferred_skills)

    @property
    def negative_terms(self) -> tuple[str, ...]:
        return self.negative_signals


# Existing modules import this name; Requirement is now the canonical model.
JobDescription = Requirement


@dataclass(frozen=True, slots=True)
class _Paragraph:
    text: str
    style: str = ""


class JobDescriptionParser:
    """Parse a JD into explicit requirements using headings and source text."""

    REQUIRED_SKILLS = (
        ("embeddings", ("embeddings-based retrieval", "embedding drift")),
        ("retrieval", ("retrieval systems", "retrieval-quality")),
        ("vector databases", ("vector databases", "vector database")),
        ("hybrid search", ("hybrid search", "hybrid retrieval")),
        ("python", ("strong python",)),
        ("ranking evaluation", ("evaluation frameworks for ranking", "ndcg", "mrr", "map")),
        ("A/B testing", ("a/b test", "a/b testing")),
    )
    PREFERRED_SKILLS = (
        ("LLM fine-tuning", ("llm fine-tuning", "lora", "qlora", "peft")),
        ("learning-to-rank", ("learning-to-rank",)),
        ("HR-tech", ("hr-tech", "recruiting tech")),
        ("marketplace products", ("marketplace products",)),
        ("distributed systems", ("distributed systems",)),
        ("inference optimization", ("inference optimization",)),
        ("AI/ML open source", ("open-source contributions",)),
    )
    KNOWN_LOCATIONS = ("Pune", "Noida", "Hyderabad", "Mumbai", "Delhi NCR")
    INDUSTRY_TERMS = (
        ("HR technology", ("hr-tech", "recruiting tech", "talent intelligence")),
        ("AI/ML", ("ai engineering", "applied ml", "ai/ml")),
        ("marketplace", ("marketplace products",)),
    )

    def parse(self, path: str | Path) -> Requirement:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Job description not found: {path}")
        paragraphs = self._read_docx(path) if path.suffix.lower() == ".docx" else self._read_text(path)
        paragraphs = [paragraph for paragraph in paragraphs if paragraph.text.strip()]
        if not paragraphs:
            raise ValueError(f"Job description is empty: {path}")

        raw_text = "\n".join(paragraph.text for paragraph in paragraphs)
        sections = self._split_sections(paragraphs)
        required_source = self._section_text(sections, "absolutely need") or raw_text
        preferred_source = self._section_text(sections, "like you to have") or raw_text
        location_source = self._section_text(sections, "location, comp") or raw_text

        return Requirement(
            title=self._extract_title(paragraphs[0].text),
            required_skills=self._extract_skills(required_source, self.REQUIRED_SKILLS),
            preferred_skills=self._extract_skills(preferred_source, self.PREFERRED_SKILLS),
            experience=self._extract_experience(raw_text, sections),
            industries=self._extract_industries(raw_text),
            product_vs_services_preference=self._extract_company_preference(raw_text),
            behavioral_expectations=self._extract_behavioral_expectations(sections),
            location_preferences=self._extract_locations(location_source),
            location_notes=self._extract_location_notes(sections),
            negative_signals=self._extract_negative_signals(sections),
            raw_text=raw_text,
            sections=sections,
        )

    @staticmethod
    def _read_docx(path: Path) -> list[_Paragraph]:
        try:
            with zipfile.ZipFile(path) as archive:
                xml = archive.read("word/document.xml")
        except (zipfile.BadZipFile, KeyError) as exc:
            raise ValueError(f"Invalid DOCX file: {path}") from exc

        root = ElementTree.fromstring(xml)
        result: list[_Paragraph] = []
        style_key = f"{{{WORD_NAMESPACE}}}val"
        for node in root.findall(".//w:p", WORD):
            text = "".join(child.text or "" for child in node.findall(".//w:t", WORD)).strip()
            style_node = node.find("./w:pPr/w:pStyle", WORD)
            style = style_node.attrib.get(style_key, "") if style_node is not None else ""
            if text:
                result.append(_Paragraph(text, style))
        return result

    @staticmethod
    def _read_text(path: Path) -> list[_Paragraph]:
        result: list[_Paragraph] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            text = line.strip().lstrip("#").strip()
            if text:
                style = "Heading" if line.lstrip().startswith("#") else ""
                result.append(_Paragraph(text, style))
        return result

    @staticmethod
    def _split_sections(paragraphs: list[_Paragraph]) -> dict[str, tuple[str, ...]]:
        sections: dict[str, list[str]] = {"overview": []}
        current = "overview"
        for paragraph in paragraphs[1:]:
            if paragraph.style.casefold().startswith("heading"):
                current = paragraph.text
                sections.setdefault(current, [])
            else:
                sections[current].append(paragraph.text)
        return {name: tuple(content) for name, content in sections.items()}

    @staticmethod
    def _section_text(sections: MappingLike, heading_fragment: str) -> str:
        fragment = heading_fragment.casefold()
        return "\n".join(
            item
            for heading, items in sections.items()
            if fragment in heading.casefold()
            for item in items
        )

    @staticmethod
    def _extract_title(value: str) -> str:
        return re.sub(r"^Job Description:\s*", "", value, flags=re.I).strip()

    @staticmethod
    def _extract_skills(source: str, catalog: tuple[tuple[str, tuple[str, ...]], ...]) -> tuple[SkillRequirement, ...]:
        lowered = source.casefold()
        lines = [line.strip() for line in source.splitlines() if line.strip()]
        result: list[SkillRequirement] = []
        for name, aliases in catalog:
            matched_alias = next((alias for alias in aliases if alias in lowered), None)
            if not matched_alias:
                continue
            evidence = next((line for line in lines if matched_alias in line.casefold()), lines[0] if lines else "")
            result.append(SkillRequirement(name=name, evidence=evidence))
        return tuple(result)

    @staticmethod
    def _extract_experience(text: str, sections: MappingLike) -> ExperienceRequirement | None:
        match = re.search(r"Experience Required:\s*(\d+(?:\.\d+)?)\s*[–—-]\s*(\d+(?:\.\d+)?)", text, re.I)
        if not match:
            return None
        preferred = re.search(r"(\d+(?:\.\d+)?)\s*[–—-]\s*(\d+(?:\.\d+)?)\s+years total experience", text, re.I)
        notes = tuple(
            item
            for heading, items in sections.items()
            if "what we mean by" in heading.casefold()
            for item in items
        )
        return ExperienceRequirement(
            minimum_years=float(match.group(1)),
            maximum_years=float(match.group(2)),
            preferred_minimum_years=float(preferred.group(1)) if preferred else None,
            preferred_maximum_years=float(preferred.group(2)) if preferred else None,
            flexible=bool(re.search(r"range, not a requirement|consider candidates outside", text, re.I)),
            notes=notes,
        )

    def _extract_industries(self, text: str) -> tuple[str, ...]:
        lowered = text.casefold()
        return tuple(name for name, aliases in self.INDUSTRY_TERMS if any(alias in lowered for alias in aliases))

    @staticmethod
    def _extract_company_preference(text: str) -> str:
        lowered = text.casefold()
        product = "product companies" in lowered or "product-company experience" in lowered
        services_negative = "only worked at consulting firms" in lowered or "not pure services" in lowered
        if product and services_negative:
            return "Strong preference for product-company experience; services-only careers are a negative signal."
        if product:
            return "Product-company experience preferred."
        return "No explicit product-versus-services preference found."

    @staticmethod
    def _extract_behavioral_expectations(sections: MappingLike) -> tuple[str, ...]:
        fragments = ("let's be honest", "vibe check", "how to read between")
        candidates = [
            item
            for heading, items in sections.items()
            if any(fragment in heading.casefold() for fragment in fragments)
            for item in items
        ]
        signals = (
            "ship", "scrappy", "product-engineering", "async", "write", "disagree",
            "move fast", "mentor", "defend", "active on redrob", "job market",
        )
        return _deduplicate(item for item in candidates if any(signal in item.casefold() for signal in signals))

    def _extract_locations(self, source: str) -> tuple[str, ...]:
        lowered = source.casefold()
        return tuple(location for location in self.KNOWN_LOCATIONS if location.casefold() in lowered)

    @staticmethod
    def _extract_location_notes(sections: MappingLike) -> tuple[str, ...]:
        return tuple(
            item
            for heading, items in sections.items()
            if "location, comp" in heading.casefold()
            for item in items
            if "location" in item.casefold() or "notice period" in item.casefold()
        )

    @staticmethod
    def _extract_negative_signals(sections: MappingLike) -> tuple[str, ...]:
        heading_fragments = ("explicitly do not want", "what we mean by", "final note")
        candidates = [
            item
            for heading, items in sections.items()
            if any(fragment in heading.casefold() for fragment in heading_fragments)
            for item in items
        ]
        negative_markers = (
            "will not move forward", "probably not move forward", "not a fit", "do not want",
            "only worked at consulting", "primary expertise", "entirely on closed-source",
            "title-chasers", "framework enthusiasts", "trap", "not actually available",
        )
        return _deduplicate(item for item in candidates if any(marker in item.casefold() for marker in negative_markers))


MappingLike = dict[str, tuple[str, ...]]


def _deduplicate(items) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            result.append(item)
    return tuple(result)


def parse_job_description(path: str | Path) -> Requirement:
    """Parse a job description and return its structured requirements."""

    return JobDescriptionParser().parse(path)
