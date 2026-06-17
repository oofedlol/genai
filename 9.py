#pip install wikipedia-api pydantic

import wikipediaapi
import re
from pydantic import BaseModel

# Schema 
class InstitutionDetails(BaseModel):
    founder   : str | None
    founded   : str | None
    employees : str | None
    summary   : str | None

# Fetch & Parse 
def fetch_details(name):
    wiki = wikipediaapi.Wikipedia(
        user_agent="InstitutionFetcher/1.0",
        language='en'
    )
    page = wiki.page(name)

    if not page.exists():
        print("Page not found."); return

    text = page.text

    founder  = re.search(r'(?:founded by|founder[s]?)\s*[:\-]?\s*([^,;\n.]+)', text[:1000], re.IGNORECASE)
    founded  = re.search(r'(?:founded|established).*?(\d{4})', text, re.IGNORECASE)
    employees= re.search(r'(\d{1,3}(?:,\d{3})+)\s+(?:employees|staff|faculty)', text, re.IGNORECASE)

    result = InstitutionDetails(
        founder   = founder.group(1).strip() if founder   else None,
        founded   = founded.group(1)         if founded   else None,
        employees = employees.group(1)       if employees else None,
        summary   = page.summary[:300]
    )

    print(result.model_dump())

# ── Run ───────────────────────────────────────────────────────────────────────
fetch_details(input("Enter Institution Name: "))