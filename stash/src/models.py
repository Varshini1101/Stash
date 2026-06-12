"""Core data models."""
from dataclasses import asdict, dataclass


@dataclass
class SavedItem:
    """One thing the user saved: a screenshot, bookmark, or note."""
    id: str
    source_type: str          # "screenshot" | "bookmark" | "note"
    title: str
    text: str                 # OCR text / article text / note body
    timestamp: str            # ISO date, e.g. "2026-05-12"
    original_ref: str = ""    # URL or file path back to the original
    thumbnail: str = ""       # path to an image preview, if any

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SavedItem":
        return cls(**{k: d.get(k, "") for k in cls.__dataclass_fields__})


@dataclass
class Chunk:
    """A retrievable slice of a SavedItem (small items = one chunk)."""
    id: str
    item_id: str
    source_type: str
    title: str
    text: str
    timestamp: str
    original_ref: str = ""
    thumbnail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**{k: d.get(k, "") for k in cls.__dataclass_fields__})
