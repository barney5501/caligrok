"""Offline deterministic semantic generators (zero external dependencies or network calls)."""

from __future__ import annotations

import re
import uuid
import numpy as np

FIRST_NAMES = [
    "Noa", "Daniel", "Maya", "Omer", "Yael", "Itay", "Tamar", "Amit", "Shira", "Uri",
    "Lior", "Roni", "Eitan", "Noga", "Gal", "Adi", "Tal", "Ori", "Michal", "Yonatan",
    "Dana", "Alon", "Hila", "Ido", "Inbar", "Roee", "Keren", "Asaf", "Lihi", "Guy",
]

LAST_NAMES = [
    "Cohen", "Levi", "Mizrahi", "Peretz", "Biton", "Dahan", "Avraham", "Friedman",
    "Malka", "Azulay", "Katz", "Yosef", "Amar", "Ohayon", "Hadad", "Gabbay",
    "Ben-David", "Shapira", "Barak", "Rosen", "Klein", "Goldstein", "Segal", "Mor",
]

DEPARTMENTS = [
    "Engineering", "Data Science", "Product", "QA", "Security", "Operations",
    "Finance", "Human Resources", "Design", "Support",
]

CITIES = [
    "Tel Aviv", "Beer Sheva", "Jerusalem", "Haifa", "Herzliya", "Ramat Gan",
    "Petah Tikva", "Rishon LeZion", "Netanya", "Modiin", "Rehovot", "Kfar Saba",
]

STREETS = [
    "Herzl", "Rothschild", "Ben Gurion", "Weizmann", "Dizengoff", "Jabotinsky",
    "Bialik", "Rager", "Allenby", "Haneviim", "Sokolov", "Arlozorov",
]

SKILLS = [
    "Python", "SQL", "FastAPI", "Docker", "Statistics", "Testing", "Linux",
    "Data Modeling", "Security", "Git", "TypeScript", "CI/CD",
]

SUPPORTED_GENERATORS = {
    "full_name",
    "first_name",
    "last_name",
    "email",
    "phone",
    "department_name",
    "city",
    "street_address",
    "uuid",
    "skill",
    "code",
}


def generate_semantic(generator_name: str, rng: np.random.Generator, index: int = 0) -> str:
    """Generate a deterministic synthetic semantic value using the provided RNG."""
    if generator_name == "first_name":
        return str(FIRST_NAMES[int(rng.integers(0, len(FIRST_NAMES)))])
    if generator_name == "last_name":
        return str(LAST_NAMES[int(rng.integers(0, len(LAST_NAMES)))])
    if generator_name == "full_name":
        first = FIRST_NAMES[int(rng.integers(0, len(FIRST_NAMES)))]
        last = LAST_NAMES[int(rng.integers(0, len(LAST_NAMES)))]
        return f"{first} {last}"
    if generator_name == "email":
        first = FIRST_NAMES[int(rng.integers(0, len(FIRST_NAMES)))].lower()
        last = LAST_NAMES[int(rng.integers(0, len(LAST_NAMES)))].lower().replace("-", "")
        num = int(rng.integers(10, 999))
        return f"{first}.{last}{num}@synthetic.caligo.local"
    if generator_name == "phone":
        prefix = ["050", "052", "053", "054", "058"][int(rng.integers(0, 5))]
        body = int(rng.integers(1000000, 9999999))
        return f"{prefix}-{body}"
    if generator_name == "department_name":
        return str(DEPARTMENTS[index % len(DEPARTMENTS)])
    if generator_name == "city":
        return str(CITIES[int(rng.integers(0, len(CITIES)))])
    if generator_name == "street_address":
        street = STREETS[int(rng.integers(0, len(STREETS)))]
        num = int(rng.integers(1, 180))
        return f"{street} {num}"
    if generator_name == "uuid":
        raw_bytes = bytes(int(b) for b in rng.integers(0, 256, size=16))
        return str(uuid.UUID(bytes=raw_bytes, version=4))
    if generator_name == "skill":
        return str(SKILLS[int(rng.integers(0, len(SKILLS)))])
    if generator_name == "code":
        num = int(rng.integers(10000, 99999))
        return f"CAL-{num}"
    return f"syn_{generator_name}_{index}"


def email_from_full_name(full_name: str, record_index: int) -> str:
    """Derive a deterministic synthetic email from a record's full name.

    Example: ("Itay Azulay", 7) -> "itay.azulay7@synthetic.caligo.local".
    """
    parts = [re.sub(r"[^a-z0-9]", "", part.lower()) for part in full_name.split()]
    local = ".".join(p for p in parts if p) or "user"
    return f"{local}{record_index}@synthetic.caligo.local"
