"""
Generate Q&A pairs from BMW press releases using Gemini 2.5 Pro.
Output: data/qa/bmw_qa.json
"""

import json
import os
import re
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

import google.generativeai as genai

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel("gemini-2.5-pro")

INPUT_FILE  = Path(__file__).parent.parent / "data" / "raw" / "press_releases.json"
OUTPUT_DIR  = Path(__file__).parent.parent / "data" / "qa"
OUTPUT_FILE = OUTPUT_DIR / "bmw_qa.json"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def generate_qa_from_article(article: dict) -> list[dict]:
    """Ask Gemini to create Q&A pairs from a press release."""
    text = article["text"]
    if len(text) < 200:
        return []

    prompt = f"""From this BMW press release, generate 3-5 question-answer pairs.

Rules:
- Questions should be factual and answerable from the text
- Answers should be concise (1-2 sentences max)
- Include a mix of: who, what, where, when, how many
- Answers must be directly supported by the text — no hallucination
- Format: return a JSON array of objects with "question" and "answer" fields
- Also include a "context" field with the relevant sentence from the text

Return ONLY valid JSON array, no markdown.

Article title: {article['title']}
Article text:
{text[:6000]}"""

    try:
        response = model.generate_content(prompt)
        result = response.text.strip()
        if result.startswith("```"):
            result = re.sub(r'^```(?:json)?\s*', '', result)
            result = re.sub(r'\s*```$', '', result)
        pairs = json.loads(result)
        # Add source metadata
        for p in pairs:
            p["source_title"] = article["title"]
            p["source_date"] = article.get("date", "")
        return pairs
    except Exception as e:
        print(f"  Error: {str(e)[:60]}")
        return []


def main():
    articles = json.load(open(INPUT_FILE))
    print(f"Loaded {len(articles)} articles")

    all_qa = []
    for i, article in enumerate(articles, 1):
        if len(article["text"]) < 200:
            print(f"  [{i}/{len(articles)}] SKIP (too short): {article['title'][:50]}")
            continue

        pairs = generate_qa_from_article(article)
        all_qa.extend(pairs)
        print(f"  [{i}/{len(articles)}] +{len(pairs)} QA pairs (total: {len(all_qa)}) — {article['title'][:50]}")

        # Save progress
        with open(OUTPUT_FILE, "w") as f:
            json.dump(all_qa, f, indent=2, ensure_ascii=False)

    print(f"\n{'=' * 60}")
    print(f"Done! {len(all_qa)} Q&A pairs saved to {OUTPUT_FILE}")
    print(f"{'=' * 60}")

    # Print sample
    print("\nSample Q&A pairs:")
    for qa in all_qa[:5]:
        print(f"\n  Q: {qa['question']}")
        print(f"  A: {qa['answer']}")


if __name__ == "__main__":
    main()
