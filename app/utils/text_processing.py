import re


def clean_text(text: str) -> str:
    """Clean and normalize text"""
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text


def truncate_text(text: str, max_length: int = 200, suffix: str = "...") -> str:
    """Truncate text to max_length with suffix"""
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def extract_page_number(text: str) -> int | None:
    """Extract page number from text like '[Page 5]'"""
    match = re.search(r'\[Page\s+(\d+)\]', text)
    if match:
        return int(match.group(1))
    return None
