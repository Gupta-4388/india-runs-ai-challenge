"""
Backend API Server for the Intelligent Candidate Discovery System.

This module provides web endpoints to:
1. Parse a job description document (DOCX) using JobDescriptionParser.
2. Load and stream candidates from candidates.jsonl in a memory-efficient manner.
3. Parse and expose the candidate_schema.json file.
4. Read and parse redrob_signals_doc.docx to extract behavioral signal definitions.
5. Provide system health and resource stats (CPU/Memory usage).
"""

from __future__ import annotations

import os
import sys
import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

# Add 'src' directory to python path to import existing modules
WORKSPACE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(WORKSPACE_DIR / "src"))

from data_loader import CandidateLoader
from jd_parser import JobDescriptionParser

# Initialize FastAPI application
app = FastAPI(
    title="Intelligent Candidate Discovery API",
    description="Backend service for candidate parsing, streaming, and validation.",
    version="1.0.0",
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SystemStats(BaseModel):
    status: str
    cpu_percent: float
    ram_used_gb: float
    ram_percent: float
    platform: str


class CandidateSchemaResponse(BaseModel):
    schema_definition: Dict[str, Any]


class DocumentReader:
    """
    Reusable utility class to parse paragraph text and tables from docx files
    without external dependencies.
    """

    WORD_NAMESPACE = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    NAMESPACES = {"w": WORD_NAMESPACE}

    @classmethod
    def read_text(cls, docx_path: Path) -> str:
        """Extract all paragraphs as a single string."""
        if not docx_path.is_file():
            raise FileNotFoundError(f"Document not found: {docx_path}")
        
        try:
            with zipfile.ZipFile(docx_path) as docx:
                xml_content = docx.read("word/document.xml")
                root = ET.fromstring(xml_content)
                paragraphs = []
                for node in root.findall(".//w:p", cls.NAMESPACES):
                    text = "".join(child.text or "" for child in node.findall(".//w:t", cls.NAMESPACES)).strip()
                    if text:
                        paragraphs.append(text)
                return "\n".join(paragraphs)
        except Exception as exc:
            raise ValueError(f"Failed to read docx {docx_path}: {exc}")

    @classmethod
    def read_tables(cls, docx_path: Path) -> List[List[List[str]]]:
        """Extract all tables as list of rows, where each row is a list of cell texts."""
        if not docx_path.is_file():
            raise FileNotFoundError(f"Document not found: {docx_path}")

        try:
            with zipfile.ZipFile(docx_path) as docx:
                xml_content = docx.read("word/document.xml")
                root = ET.fromstring(xml_content)
                tables = []
                
                for table_node in root.findall(".//w:tbl", cls.NAMESPACES):
                    table_rows = []
                    for row_node in table_node.findall("w:tr", cls.NAMESPACES):
                        row_cells = []
                        for cell_node in row_node.findall("w:tc", cls.NAMESPACES):
                            cell_text = " ".join(
                                child.text or ""
                                for child in cell_node.findall(".//w:t", cls.NAMESPACES)
                            ).strip()
                            row_cells.append(cell_text)
                        table_rows.append(row_cells)
                    tables.append(table_rows)
                return tables
        except Exception as exc:
            raise ValueError(f"Failed to extract tables from {docx_path}: {exc}")


class SignalsDocParser:
    """
    Class responsible for parsing redrob_signals_doc.docx and returning structured signals.
    """

    def __init__(self, docx_path: Path):
        self.docx_path = docx_path

    def get_structured_signals(self) -> List[Dict[str, Any]]:
        """Parses the docx and extracts signals table as a list of dicts."""
        tables = DocumentReader.read_tables(self.docx_path)
        if not tables:
            return []

        # Assume the first table is the signals definition table
        signals_table = tables[0]
        structured_signals = []
        
        # Parse table rows. The table has headers or numbers.
        for row in signals_table:
            # Let's clean up columns
            cleaned_row = [col.strip() for col in row if col.strip()]
            if not cleaned_row:
                continue
            
            # The structure is typically: Index | Signal Name | Range / Type | What it measures
            # Or if headers: Signal | Range / type | What it measures
            # We filter out the header row
            if "Signal" in cleaned_row or "What it measures" in cleaned_row:
                continue
            
            # Match layout variations
            if len(cleaned_row) >= 4:
                # E.g. ["1", "profile_completeness_score", "0-100", "How much..."]
                structured_signals.append({
                    "id": cleaned_row[0],
                    "name": cleaned_row[1],
                    "range": cleaned_row[2],
                    "description": cleaned_row[3]
                })
            elif len(cleaned_row) == 3:
                # E.g. ["profile_completeness_score", "0-100", "How much..."]
                structured_signals.append({
                    "id": "",
                    "name": cleaned_row[0],
                    "range": cleaned_row[1],
                    "description": cleaned_row[2]
                })
        
        return structured_signals


class CandidateReader:
    """
    High performance reader that leverages CandidateLoader to read candidate
    records in a memory-efficient stream.
    """

    def __init__(self, candidates_path: Path):
        self.candidates_path = candidates_path

    def stream_candidates(self, limit: Optional[int] = None, offset: int = 0) -> Generator[Dict[str, Any], None, None]:
        """
        Streams candidate profiles dynamically from candidates.jsonl.
        Maintains flat memory consumption.
        """
        loader = CandidateLoader(self.candidates_path, validate=True, on_error="skip")
        yielded = 0
        skipped = 0

        for candidate in loader.iter_candidates():
            if skipped < offset:
                skipped += 1
                continue
            
            yield candidate
            yielded += 1
            if limit is not None and yielded >= limit:
                break


@app.get("/health", response_model=SystemStats)
def health_check() -> Dict[str, Any]:
    """
    Returns system stats to verify CPU-only execution and memory usage constraints.
    """
    try:
        import psutil
        cpu_percent = psutil.cpu_percent()
        virtual_mem = psutil.virtual_memory()
        ram_used = virtual_mem.used / (1024 ** 3)
        ram_percent = virtual_mem.percent
    except ImportError:
        cpu_percent = 0.0
        ram_used = 0.0
        ram_percent = 0.0

    import platform
    return {
        "status": "healthy",
        "cpu_percent": cpu_percent,
        "ram_used_gb": round(ram_used, 2),
        "ram_percent": ram_percent,
        "platform": platform.platform(),
    }


@app.get("/api/schema", response_model=CandidateSchemaResponse)
def get_candidate_schema() -> Dict[str, Any]:
    """
    Loads candidate_schema.json and returns it.
    """
    schema_path = WORKSPACE_DIR / "candidate_schema.json"
    if not schema_path.is_file():
        raise HTTPException(status_code=404, detail="Candidate schema file not found.")
    
    try:
        with schema_path.open("r", encoding="utf-8") as file:
            schema_data = json.load(file)
        return {"schema_definition": schema_data}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read schema: {exc}")


@app.get("/api/job-description")
def get_parsed_job_description() -> Dict[str, Any]:
    """
    Parses job_description.docx using JobDescriptionParser and returns structured data.
    """
    jd_path = WORKSPACE_DIR / "job_description.docx"
    if not jd_path.is_file():
        raise HTTPException(status_code=404, detail="Job description file not found.")

    try:
        parser = JobDescriptionParser()
        parsed_jd = parser.parse(jd_path)
        
        # Serialize parsed requirements
        return {
            "title": parsed_jd.title,
            "required_skills": [{"name": s.name, "evidence": s.evidence} for s in parsed_jd.required_skills],
            "preferred_skills": [{"name": s.name, "evidence": s.evidence} for s in parsed_jd.preferred_skills],
            "experience_range": parsed_jd.experience_range,
            "industries": parsed_jd.industries,
            "product_vs_services_preference": parsed_jd.product_vs_services_preference,
            "behavioral_expectations": parsed_jd.behavioral_expectations,
            "location_preferences": parsed_jd.location_preferences,
            "location_notes": parsed_jd.location_notes,
            "negative_signals": parsed_jd.negative_signals,
            "raw_text": parsed_jd.raw_text,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to parse job description: {exc}")


@app.get("/api/redrob-signals")
def get_redrob_signals() -> Dict[str, Any]:
    """
    Reads redrob_signals_doc.docx and returns structured signals descriptions.
    """
    signals_path = WORKSPACE_DIR / "redrob_signals_doc.docx"
    if not signals_path.is_file():
        raise HTTPException(status_code=404, detail="Redrob signals document not found.")

    try:
        parser = SignalsDocParser(signals_path)
        signals = parser.get_structured_signals()
        raw_text = DocumentReader.read_text(signals_path)
        return {
            "signals": signals,
            "raw_text": raw_text
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to parse signals document: {exc}")


@app.get("/api/candidates")
def get_candidates(
    limit: int = Query(default=10, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    stream: bool = Query(default=False)
):
    """
    Endpoint to retrieve candidates.
    If stream=True: Returns a Chunked Transfer-Encoding stream of candidates (JSON lines).
    If stream=False: Returns a standard JSON list of candidates.
    This maintains 16GB memory constraints via streaming.
    """
    candidates_path = WORKSPACE_DIR / "candidates.jsonl"
    if not candidates_path.is_file():
        raise HTTPException(status_code=404, detail="Candidates file not found.")

    reader = CandidateReader(candidates_path)

    if stream:
        def stream_generator():
            for candidate in reader.stream_candidates(limit=limit, offset=offset):
                yield json.dumps(candidate) + "\n"
        return StreamingResponse(stream_generator(), media_type="application/x-jsonlines")
    
    try:
        candidates_list = list(reader.stream_candidates(limit=limit, offset=offset))
        return {
            "count": len(candidates_list),
            "offset": offset,
            "limit": limit,
            "candidates": candidates_list
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read candidates: {exc}")


if __name__ == "__main__":
    import uvicorn
    # Start the server locally
    uvicorn.run(app, host="127.0.0.1", port=8000)
