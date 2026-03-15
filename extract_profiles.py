"""
Banking Profile Extractor
--------------------------
Processes LinkedIn screenshots to extract banking professionals
(analysts, VPs, PE/VC fund members) and outputs a deduplicated CSV.

Usage:
  1. pip install -r requirements.txt
  2. export ANTHROPIC_API_KEY=your_key_here
  3. Place screenshots in ./screenshots/
  4. Place existing contacts in ./existing_contacts.csv  (optional)
  5. python extract_profiles.py
"""

import base64
import csv
import json
import os
import sys
from pathlib import Path

import anthropic

# ── Configuration ─────────────────────────────────────────────────────────────
SCREENSHOTS_DIR = "./screenshots"
EXISTING_CONTACTS_FILE = "./existing_contacts.csv"  # set to "" to skip
OUTPUT_FILE = "./banking_profiles.csv"
NAME_COLUMN = "name"   # column name in existing_contacts.csv that holds the name
MODEL = "claude-sonnet-4-6"
# ──────────────────────────────────────────────────────────────────────────────

EXTRACTION_PROMPT = """You are analyzing a LinkedIn search results screenshot.

Extract ALL visible people who work in banking, finance, or investing — including:
- Investment banking analysts, associates, VPs, MDs, directors
- Private equity (PE) fund employees at any level
- Venture capital (VC) fund employees at any level
- Hedge fund employees
- Corporate finance / M&A professionals

EXCLUDE:
- Students (title contains "Student", "Intern at university", "Undergraduate", "MBA Candidate", etc.)
- People whose current role is clearly non-finance (engineers, doctors, lawyers, etc.)
- Anyone whose profile is only partially visible and you cannot confidently read their title

Return a JSON array. Each element must have exactly these keys:
{ "name": "Full Name", "title": "Current Job Title", "company": "Current Firm Name" }

If no qualifying people are visible, return [].
Return ONLY the JSON array — no markdown, no explanation, no extra text."""


def load_existing_contacts(filepath: str, name_col: str) -> set[str]:
    """Return a set of normalized (lowercase) names from an existing contacts CSV."""
    existing = set()
    path = Path(filepath)
    if not filepath or not path.exists():
        if filepath:
            print(f"  Note: '{filepath}' not found — skipping duplicate check against existing contacts.")
        return existing

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or name_col.lower() not in [c.lower() for c in reader.fieldnames]:
            print(f"  Warning: column '{name_col}' not found in {filepath}. Available columns: {reader.fieldnames}")
            print("  Update NAME_COLUMN at the top of the script to match your CSV.")
            return existing

        # Find actual column name (case-insensitive)
        actual_col = next(c for c in reader.fieldnames if c.lower() == name_col.lower())
        for row in reader:
            name = row.get(actual_col, "").strip().lower()
            if name:
                existing.add(name)

    print(f"  Loaded {len(existing)} existing contacts from '{filepath}'.")
    return existing


def encode_image(image_path: Path) -> tuple[str, str]:
    """Return (base64_data, media_type) for an image file."""
    suffix = image_path.suffix.lower()
    media_type_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    media_type = media_type_map.get(suffix, "image/png")
    with open(image_path, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")
    return data, media_type


def extract_profiles_from_image(client: anthropic.Anthropic, image_path: Path) -> list[dict]:
    """Call Claude vision API and return a list of profile dicts."""
    image_data, media_type = encode_image(image_path)

    message = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_data,
                        },
                    },
                    {
                        "type": "text",
                        "text": EXTRACTION_PROMPT,
                    },
                ],
            }
        ],
    )

    raw = message.content[0].text.strip()

    # Strip markdown code fences if Claude wraps the JSON
    if raw.startswith("```"):
        lines = raw.splitlines()
        raw = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        profiles = json.loads(raw)
        if not isinstance(profiles, list):
            print(f"    Warning: unexpected response format, skipping.")
            return []
        return profiles
    except json.JSONDecodeError as e:
        print(f"    Warning: could not parse JSON response ({e}). Raw output:\n{raw[:300]}")
        return []


def main():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY environment variable is not set.")
        sys.exit(1)

    screenshots_path = Path(SCREENSHOTS_DIR)
    if not screenshots_path.exists():
        print(f"Error: screenshots directory '{SCREENSHOTS_DIR}' does not exist.")
        print("Create the folder and add your screenshots, then run again.")
        sys.exit(1)

    image_files = sorted(
        p for p in screenshots_path.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".gif"}
    )

    if not image_files:
        print(f"No images found in '{SCREENSHOTS_DIR}'. Add your screenshots and run again.")
        sys.exit(1)

    print(f"Found {len(image_files)} screenshot(s) to process.\n")

    # Load existing contacts for deduplication
    existing_names = load_existing_contacts(EXISTING_CONTACTS_FILE, NAME_COLUMN)
    seen_names: set[str] = set(existing_names)

    client = anthropic.Anthropic(api_key=api_key)
    all_profiles: list[dict] = []
    total_duplicates = 0

    for i, image_path in enumerate(image_files, start=1):
        print(f"[{i}/{len(image_files)}] Processing: {image_path.name}", end=" ... ", flush=True)

        profiles = extract_profiles_from_image(client, image_path)

        new_count = 0
        dup_count = 0
        for profile in profiles:
            name_key = profile.get("name", "").strip().lower()
            if not name_key:
                continue
            if name_key in seen_names:
                dup_count += 1
            else:
                seen_names.add(name_key)
                all_profiles.append({
                    "Name": profile.get("name", "").strip(),
                    "Title": profile.get("title", "").strip(),
                    "Company": profile.get("company", "").strip(),
                })
                new_count += 1

        total_duplicates += dup_count
        dup_note = f" ({dup_count} duplicate{'s' if dup_count != 1 else ''} skipped)" if dup_count else ""
        print(f"{new_count} new profile{'s' if new_count != 1 else ''} found{dup_note}")

    # Write output CSV
    output_path = Path(OUTPUT_FILE)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Name", "Title", "Company"])
        writer.writeheader()
        writer.writerows(all_profiles)

    print(f"\nDone. {len(all_profiles)} new banking profile{'s' if len(all_profiles) != 1 else ''} "
          f"saved to '{OUTPUT_FILE}' ({total_duplicates} duplicate{'s' if total_duplicates != 1 else ''} skipped).")


if __name__ == "__main__":
    main()
