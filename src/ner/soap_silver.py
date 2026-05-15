"""Heuristic silver-entity extractor from SOAP summaries.

The omi-health/medical-dialogue-to-soap-summary dataset stores SOAP as a single
prose string with S:/O:/A:/P: section headers. We derive a coarse but
deterministic set of entities for each of the 6 NER classes so the LLM
extractions can be compared set-wise.

Goal: high precision, modest recall — what we extract should be trustworthy as
positive examples. Recall gaps are acknowledged; GLM-as-judge compensates.
"""
from __future__ import annotations

import re
from typing import Iterable

# --- section splitter -------------------------------------------------------

_SECTION_RE = re.compile(r"(^|\s)([SOAP]):\s+", re.MULTILINE)


def split_soap(text: str) -> dict[str, str]:
    """Split a SOAP string into {'S': ..., 'O': ..., 'A': ..., 'P': ...}."""
    out: dict[str, str] = {"S": "", "O": "", "A": "", "P": ""}
    matches = list(_SECTION_RE.finditer(text))
    if not matches:
        return out
    for i, m in enumerate(matches):
        section = m.group(2)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        out[section] = text[start:end].strip()
    return out


# --- common lexicons --------------------------------------------------------

_SYMPTOM_LEXICON = {
    "pain", "ache", "headache", "fever", "fatigue", "weakness", "swelling",
    "nausea", "vomiting", "diarrhea", "constipation", "cough", "dyspnea",
    "shortness of breath", "chest pain", "abdominal pain", "back pain",
    "joint pain", "muscle pain", "dizziness", "fainting", "syncope",
    "rash", "itching", "pruritus", "redness", "bleeding", "hemoptysis",
    "hematemesis", "melena", "weight loss", "weight gain", "loss of appetite",
    "anorexia", "night sweats", "chills", "sweating", "palpitations",
    "tachycardia", "bradycardia", "hypertension", "hypotension",
    "blurred vision", "double vision", "hearing loss", "tinnitus",
    "numbness", "tingling", "paresthesia", "paralysis", "seizure",
    "confusion", "memory loss", "insomnia", "anxiety", "depression",
    "developmental delay", "speech delay", "hypotonia", "hypertonia",
    "lumbar pain", "ankle swelling", "knee swelling", "limitation of movement",
    "abdominal discomfort", "discomfort", "stiffness", "cramping",
    "dysphagia", "dyspepsia", "heartburn", "reflux", "bloating",
    "urinary frequency", "dysuria", "hematuria", "incontinence",
}

# Common medication suffixes / endings to spot generic drug names
_DRUG_SUFFIXES = (
    "mab", "nib", "cillin", "mycin", "olol", "pril", "sartan", "statin",
    "azole", "azepam", "pram", "tine", "dine", "zide", "vir", "caine",
    "oxetine", "pirin", "olone", "asone", "cycline", "floxacin", "trexate",
)

_KNOWN_DRUGS = {
    "aspirin", "ibuprofen", "acetaminophen", "paracetamol", "naproxen",
    "amoxicillin", "azithromycin", "ciprofloxacin", "doxycycline",
    "vancomycin", "meropenem", "ceftriaxone", "penicillin",
    "metformin", "insulin", "lisinopril", "atorvastatin", "simvastatin",
    "omeprazole", "ranitidine", "warfarin", "heparin", "clopidogrel",
    "prednisone", "prednisolone", "methylprednisolone", "dexamethasone",
    "hydrocortisone", "methotrexate", "cyclophosphamide", "rituximab",
    "infliximab", "adalimumab", "etanercept", "fluoxetine", "sertraline",
    "diazepam", "lorazepam", "morphine", "fentanyl", "codeine", "tramadol",
    "albuterol", "salbutamol", "fluticasone", "levothyroxine",
    "furosemide", "spironolactone", "hydrochlorothiazide", "amlodipine",
    "losartan", "metoprolol", "atenolol", "carvedilol", "digoxin",
    "rivaroxaban", "apixaban", "dabigatran",
}

_SIDE_EFFECT_LEXICON = {
    "leukopenia", "neutropenia", "thrombocytopenia", "anemia", "pancytopenia",
    "rash", "urticaria", "anaphylaxis", "angioedema", "stevens-johnson",
    "hepatotoxicity", "nephrotoxicity", "ototoxicity", "cardiotoxicity",
    "elevated liver enzymes", "elevated creatinine", "renal failure",
    "liver failure", "myopathy", "rhabdomyolysis", "neuropathy",
    "qt prolongation", "arrhythmia", "hyperkalemia", "hypokalemia",
    "hypoglycemia", "hyperglycemia", "dehydration", "weight gain",
    "diarrhea", "constipation", "drowsiness", "sedation", "dizziness",
    "insomnia", "agitation", "tremor", "extrapyramidal symptoms",
}

# --- regex patterns ---------------------------------------------------------

# 500 mg, 1.5 g, 100 mg/kg/day, 40 mg/kg, 30 mg/kg/day, 15 mg/m2/week
_DOSAGE_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*"
    r"(?:mg|µg|mcg|ng|g|kg|ml|mL|L|IU|units?|tablets?|capsules?|drops?|puffs?|%)"
    r"(?:\s*/\s*(?:kg|m2|day|dose|hour|hr|h|wk|week))*",
    re.IGNORECASE,
)

# "for 7 days", "for 3 weeks", "for the first week", "3 days", "2 months"
_DURATION_RE = re.compile(
    r"\b(?:for\s+)?(?:the\s+(?:first|next|past|last)\s+)?"
    r"(?:\d+(?:\.\d+)?|a|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:days?|weeks?|months?|years?|hours?|hrs?|minutes?|mins?|"
    r"sessions?|doses?|cycles?|times?)\b",
    re.IGNORECASE,
)

# "Diagnosed with X", "primary diagnosis is X", "diagnosis: X"
_DIAGNOSIS_PATTERNS = [
    re.compile(r"diagnosed with\s+([^.,;]+?)(?=[.,;]|\s+(?:and|due|based|after|leading))", re.IGNORECASE),
    re.compile(r"(?:primary\s+)?diagnosis\s+(?:is|of|:)\s+([^.,;]+?)(?=[.,;]|\s+(?:and|due|based|after))", re.IGNORECASE),
    re.compile(r"(?:condition|disorder|disease|syndrome)\s+(?:is\s+)?(?:identified|known|consistent)\s+(?:as|with)\s+([^.,;]+?)(?=[.,;])", re.IGNORECASE),
    re.compile(r"consistent with\s+([^.,;]+?)(?=[.,;])", re.IGNORECASE),
]

# Medication mentions in P section: "with X (dose)", "Prescribed X", "treatment with X"
_MED_CONTEXT_RE = re.compile(
    r"(?:with|prescribed|initiated|started on|treatment with|administered|given|including)\s+"
    r"([A-Za-z][A-Za-z\-]+(?:\s+[A-Za-z][A-Za-z\-]+)?)"
    r"\s*(?=\(|\d|,|and|\.)",
    re.IGNORECASE,
)


# --- normalization ----------------------------------------------------------

def normalize_entity(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[^\w\s\-/.]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _uniq(items: Iterable[str]) -> list[str]:
    seen = set()
    out = []
    for x in items:
        n = normalize_entity(x)
        if n and n not in seen and len(n) > 1:
            seen.add(n)
            out.append(n)
    return out


# --- per-type extractors ----------------------------------------------------

def _extract_symptoms(s_section: str) -> list[str]:
    text = s_section.lower()
    found = []
    for symptom in _SYMPTOM_LEXICON:
        if symptom in text:
            found.append(symptom)
    return _uniq(found)


def _extract_diagnoses(a_section: str) -> list[str]:
    found = []
    for pat in _DIAGNOSIS_PATTERNS:
        for m in pat.finditer(a_section):
            found.append(m.group(1))
    return _uniq(found)


def _looks_like_drug(name: str) -> bool:
    n = name.lower().strip()
    if n in _KNOWN_DRUGS:
        return True
    return any(n.endswith(suf) for suf in _DRUG_SUFFIXES)


def _extract_medications(p_section: str) -> list[str]:
    found = []
    # Pattern-based extraction
    for m in _MED_CONTEXT_RE.finditer(p_section):
        cand = m.group(1).strip()
        if _looks_like_drug(cand.split()[0]):
            found.append(cand.split()[0])
    # Lexicon scan
    lower = p_section.lower()
    for drug in _KNOWN_DRUGS:
        if re.search(rf"\b{re.escape(drug)}\b", lower):
            found.append(drug)
    # Suffix scan — single tokens
    for token in re.findall(r"\b[A-Za-z][A-Za-z\-]{4,}\b", p_section):
        if _looks_like_drug(token):
            found.append(token.lower())
    return _uniq(found)


def _extract_dosages(p_section: str) -> list[str]:
    return _uniq(m.group(0) for m in _DOSAGE_RE.finditer(p_section))


def _extract_durations(p_section: str) -> list[str]:
    return _uniq(m.group(0) for m in _DURATION_RE.finditer(p_section))


def _extract_side_effects(text: str) -> list[str]:
    """Side effects can appear in O (observed reactions) or P (complications)."""
    lower = text.lower()
    found = []
    for se in _SIDE_EFFECT_LEXICON:
        if se in lower:
            found.append(se)
    # Explicit pattern: "complications include X", "developed X"
    for pat in (
        re.compile(r"complications?\s+include[ds]?\s+([^.,;]+)", re.IGNORECASE),
        re.compile(r"developed\s+([^.,;]+?)(?=[.,;]|\s+(?:after|following|leading))", re.IGNORECASE),
        re.compile(r"adverse\s+(?:reaction|event)s?\s*:?\s*([^.,;]+)", re.IGNORECASE),
    ):
        for m in pat.finditer(text):
            found.append(m.group(1))
    return _uniq(found)


# --- public API -------------------------------------------------------------

def silver_from_soap(soap_text: str) -> dict:
    sections = split_soap(soap_text)
    return {
        "symptoms": _extract_symptoms(sections["S"]),
        "diagnoses": _extract_diagnoses(sections["A"]),
        "medications": _extract_medications(sections["P"]),
        "dosages": _extract_dosages(sections["P"]),
        "durations": _extract_durations(sections["P"]),
        "side_effects": _extract_side_effects(sections["O"] + " " + sections["P"]),
    }


def silver_from_record(rec: dict) -> dict:
    silver = silver_from_soap(rec["soap"])
    silver["id"] = rec["id"]
    return silver
