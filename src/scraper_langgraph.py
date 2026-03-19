"""
BMW Press Release Scraper — LangGraph + Gemini 2.5 Pro + Playwright
====================================================================

An agentic web scraper that collects BMW press releases from
https://www.press.bmwgroup.com/global/ for fine-tuning a language model.

Architecture
------------
Built as a 3-node LangGraph state machine:

    [navigate] → [scrape_loop] → [save_and_close]

- navigate:       Launches Chromium via Playwright, opens BMW press homepage,
                   dismisses the cookie consent banner.
- scrape_loop:    The core loop — collects links, scrapes articles, paginates.
- save_and_close: Final save + browser cleanup.

Scraping Strategy
-----------------
The BMW press site (press.bmwgroup.com) is a JavaScript-heavy SPA that loads
articles dynamically. Key challenges and how they were solved:

1. COOKIE CONSENT: A OneTrust banner blocks interaction. We try multiple
   selectors (#onetrust-accept-btn-handler, "Accept All", etc.) and dismiss
   it before scraping.

2. DYNAMIC PAGINATION: The site uses a "SHOW MORE" button (lazy-load) rather
   than traditional URL-based pagination (?page=2). Clicking it appends new
   <article> cards to the DOM without a page reload.

3. NEVER LEAVE THE HOMEPAGE: The main tab always stays on the homepage.
   Individual articles are opened in NEW TABS, scraped, and closed. This
   preserves the SHOW MORE pagination state on the main page.

4. PRESS RELEASE FILTER: The homepage shows mixed content types (Press Release,
   Press Kit, Speech). We filter by checking <span class="category"> inside
   each <article class="newsfeed"> card — only "Press Release" items are scraped.

5. LINK EXTRACTION: Article links are inside <h3> tags within article cards.
   We use getAttribute('href') to get the raw relative path (e.g.,
   /global/article/detail/T0456434EN/...) and prepend the base URL, avoiding
   truncation issues with the resolved .href property.

6. TEXT EXTRACTION: Raw page text is sent to Gemini 2.5 Pro, which extracts
   the clean press release body — removing navigation, footers, boilerplate
   ("About BMW Group"), press contacts, and image captions.

7. INCREMENTAL SAVES: Data is saved to JSON after EVERY article, so no data
   is lost if the script crashes or is interrupted. The script can resume
   from existing data on restart.

8. TOKEN TARGET: Scraping continues until the target token count is reached
   (default: 120K tokens, estimated as len(text) // 4).

Output
------
- data/raw/press_releases.json  — Array of {title, date, text, url}
- data/corpus.txt               — Plain text corpus for training

Dependencies
------------
- playwright (async API, uses system Chrome)
- langchain-google-genai (Gemini 2.5 Pro for text extraction)
- langgraph (state machine orchestration)
- python-dotenv (loads GEMINI_API_KEY from .env)

Usage
-----
    # Set API key in .env
    echo "GEMINI_API_KEY=your-key" > .env

    # Install deps
    pip install playwright langchain-google-genai langgraph python-dotenv
    playwright install chromium

    # Run
    python -u src/scraper_langgraph.py

    # -u flag ensures unbuffered output for real-time logging

DOM Structure (as of March 2026)
--------------------------------
    <article class="newsfeed clear-after ...">
        <div class="info">
            <h4>
                <span class="date">12.03.2026</span>
                <span class="category">Press Release</span>
            </h4>
        </div>
        <h3>
            <a href="/global/article/detail/T0456174EN/bmw-group-report-2025">
                "BMW Group Report 2025"
            </a>
        </h3>
        <p class="serif">Preview text...</p>
    </article>
"""

import asyncio
import json
import os
import re
import sys
from pathlib import Path
from typing import Annotated, TypedDict
from operator import add
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END

# ── Config ────────────────────────────────────────────────────────────────
START_URL       = "https://www.press.bmwgroup.com/global/"
MAX_CLICKS      = 60
TIMEOUT         = 25_000
TARGET_TOKENS   = 120_000   # stop when we have enough tokens for training

OUTPUT_DIR  = Path(__file__).parent.parent / "data" / "raw"
OUTPUT_FILE = OUTPUT_DIR / "press_releases.json"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
if not GEMINI_API_KEY:
    print("Set GEMINI_API_KEY in .env")
    sys.exit(1)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-pro",
    google_api_key=GEMINI_API_KEY,
    temperature=0,
)

CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

COOKIE_SELECTORS = [
    "#onetrust-accept-btn-handler",
    "button:has-text('Accept All')",
    "button:has-text('Accept all')",
    "button:has-text('Agree')",
    "button:has-text('OK')",
    ".cc-accept",
]


# ── State ─────────────────────────────────────────────────────────────────
class ScraperState(TypedDict):
    articles: list[dict]
    status: str
    total_tokens: int
    browser: object
    context: object
    main_page: object
    pw: object
    errors: int
    clicks: int


# ── Helpers ───────────────────────────────────────────────────────────────
def _save_json(articles):
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(articles, f, indent=2, ensure_ascii=False)


def _estimate_tokens(text: str) -> int:
    return len(text) // 4


def _save_corpus(articles):
    corpus_file = OUTPUT_DIR.parent / "corpus.txt"
    with open(corpus_file, "w", encoding="utf-8") as f:
        for a in articles:
            f.write(f"{a['title']}\n\n{a['text']}\n\n{'=' * 60}\n\n")


async def _extract_with_gemini(raw_text: str, url: str) -> dict | None:
    """Use Gemini to extract clean press release from raw page text."""
    prompt = f"""Extract the BMW press release from this page text.
Return ONLY valid JSON:
{{"title": "headline", "date": "YYYY-MM-DD", "text": "full clean body text"}}

Rules:
- Remove navigation, headers, footers, sidebar
- Remove "About BMW Group" boilerplate at the end
- Remove "For further information" / press contacts
- Remove image captions and media set references
- Keep only the actual press release body text
- Date format: YYYY-MM-DD (convert from DD.MM.YYYY if needed)
- If no real article text found (just links or photo captions), return {{"title":"","date":"","text":""}}

URL: {url}
Raw text:
{raw_text[:12000]}"""

    try:
        response = await asyncio.to_thread(llm.invoke, [HumanMessage(content=prompt)])
        text = response.content.strip()
        if text.startswith("```"):
            text = re.sub(r'^```(?:json)?\s*', '', text)
            text = re.sub(r'\s*```$', '', text)
        return json.loads(text)
    except Exception as e:
        print(f"    Gemini error: {str(e)[:60]}")
        return None


# ── Node 1: Launch browser ───────────────────────────────────────────────
async def navigate(state: ScraperState) -> dict:
    print("\n── Node 1: Launch browser ──")
    from playwright.async_api import async_playwright

    pw = await async_playwright().start()
    browser = await pw.chromium.launch(
        executable_path=CHROME_PATH,
        headless=False,
        args=["--disable-blink-features=AutomationControlled", "--no-sandbox"],
    )
    context = await browser.new_context(
        user_agent=(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/122.0.0.0 Safari/537.36"
        ),
        viewport={"width": 1280, "height": 900},
    )
    main_page = await context.new_page()

    await main_page.goto(START_URL, timeout=TIMEOUT, wait_until="domcontentloaded")
    await main_page.wait_for_timeout(3000)

    # Dismiss cookies
    for sel in COOKIE_SELECTORS:
        try:
            btn = main_page.locator(sel).first
            if await btn.is_visible(timeout=2000):
                await btn.click()
                print(f"  ✓ Cookies dismissed: {sel}")
                await main_page.wait_for_timeout(1500)
                break
        except Exception:
            continue

    print("  ✓ Homepage loaded")
    return {
        "browser": browser,
        "context": context,
        "main_page": main_page,
        "pw": pw,
        "status": "navigated",
    }


# ── Node 2: Scrape batch → click SHOW MORE → repeat ─────────────────────
async def scrape_loop(state: ScraperState) -> dict:
    print("\n── Node 2: Scrape loop (batch → save → SHOW MORE → repeat) ──")
    main_page = state["main_page"]
    context = state["context"]
    articles = state.get("articles", [])
    seen_urls = set(a["url"] for a in articles)
    total_tokens = state.get("total_tokens", 0)
    errors = 0
    clicks = 0

    # Load existing data if resuming
    if os.path.exists(OUTPUT_FILE):
        try:
            existing = json.load(open(OUTPUT_FILE))
            if existing and len(existing) > len(articles):
                articles = existing
                seen_urls = set(a["url"] for a in articles)
                total_tokens = sum(_estimate_tokens(a["text"]) for a in articles)
                print(f"  Resumed: {len(articles)} articles, ~{total_tokens:,} tokens")
        except Exception:
            pass

    while clicks < MAX_CLICKS and total_tokens < TARGET_TOKENS:
        print(f"\n  ── Batch {clicks + 1} ──")

        # Step 1: Collect only "Press Release" links in page order (top to bottom)
        # Each article card has: <span class="category">Press Release</span>
        # We use JS to walk the DOM in order and filter by category
        batch_urls = await main_page.evaluate("""
            () => {
                const results = [];
                // Structure: article.newsfeed > ... > span.category + h3 > a[href]
                const cards = document.querySelectorAll('article.newsfeed');
                cards.forEach(card => {
                    const catSpan = card.querySelector('span.category');
                    if (catSpan && catSpan.textContent.trim() === 'Press Release') {
                        const link = card.querySelector('h3 a[href*="/article/detail/"]');
                        if (link) {
                            // Use getAttribute to get the raw href, not resolved
                            let href = link.getAttribute('href');
                            if (href && href.startsWith('/')) {
                                href = 'https://www.press.bmwgroup.com' + href;
                            }
                            if (href) results.push(href);
                        }
                    }
                });
                return results;
            }
        """)

        # Filter out already seen
        batch_urls = [u for u in batch_urls if u not in seen_urls]
        for u in batch_urls:
            seen_urls.add(u)

        print(f"  Found {len(batch_urls)} new Press Release links (in page order)")

        if not batch_urls and clicks > 0:
            print("  ⚠ No new links found, stopping")
            break

        # Step 2: Open each link in a NEW TAB, extract, close tab
        for i, url in enumerate(batch_urls, 1):
            try:
                # Open new tab
                tab = await context.new_page()
                await tab.goto(url, timeout=TIMEOUT, wait_until="domcontentloaded")
                await tab.wait_for_timeout(1200)

                raw_text = await tab.inner_text("body")
                await tab.close()

                if len(raw_text) < 200:
                    print(f"    [{i}/{len(batch_urls)}] SKIP (too short)")
                    errors += 1
                    continue

                # Extract with Gemini
                article = await _extract_with_gemini(raw_text, url)
                if article and len(article.get("text", "")) >= 50:
                    article["url"] = url
                    articles.append(article)
                    tokens = _estimate_tokens(article["text"])
                    total_tokens += tokens
                    print(f"    [{i}/{len(batch_urls)}] ✓ {article['title'][:50]}  ({tokens} tok, total: {total_tokens:,})")

                    # Save after EVERY article so we never lose data
                    _save_json(articles)
                elif article and len(article.get("text", "")) > 0:
                    print(f"    [{i}/{len(batch_urls)}] SKIP (too short: {len(article['text'])} chars) — {article.get('title','')[:40]}")
                    errors += 1
                else:
                    print(f"    [{i}/{len(batch_urls)}] SKIP (no content)")
                    errors += 1

                # Rate limit Gemini
                if i % 5 == 0:
                    await asyncio.sleep(0.5)

            except Exception as e:
                print(f"    [{i}/{len(batch_urls)}] ✗ {str(e)[:60]}")
                errors += 1
                # Make sure tab is closed
                try:
                    pages = context.pages
                    if len(pages) > 1:
                        await pages[-1].close()
                except Exception:
                    pass

            # Check token target mid-batch
            if total_tokens >= TARGET_TOKENS:
                print(f"\n  ✓ TARGET REACHED: {total_tokens:,} tokens!")
                break

        # Step 3: Save after each batch
        _save_json(articles)
        _save_corpus(articles)
        print(f"\n  💾 Saved: {len(articles)} articles, ~{total_tokens:,} tokens")

        if total_tokens >= TARGET_TOKENS:
            break

        # Step 4: Click SHOW MORE on main page (never left it!)
        print("  Clicking SHOW MORE...")
        await main_page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        await main_page.wait_for_timeout(1000)

        clicked = False
        for sel in [
            "button:has-text('SHOW MORE')",
            "button:has-text('Show more')",
            "button:has-text('Show More')",
            "a:has-text('SHOW MORE')",
            "button.lazy-load-button",
            "[class*='lazy-load']",
            ".load-more",
        ]:
            try:
                btn = main_page.locator(sel).first
                if await btn.is_visible(timeout=2000):
                    await btn.scroll_into_view_if_needed()
                    await main_page.wait_for_timeout(500)
                    await btn.click()
                    clicked = True
                    print("  ✓ SHOW MORE clicked, waiting for new content...")
                    await main_page.wait_for_timeout(3000)
                    break
            except Exception:
                continue

        if not clicked:
            print("  ⚠ SHOW MORE not found, trying scroll...")
            # Try scrolling more to trigger lazy load
            for _ in range(3):
                await main_page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
                await main_page.wait_for_timeout(2000)

            # Check if new links appeared
            new_anchors = await main_page.query_selector_all("a[href*='/article/detail/']")
            new_count = sum(1 for a in new_anchors
                          if await a.get_attribute("href") not in seen_urls
                          if await a.get_attribute("href"))
            if new_count == 0:
                print("  ⚠ No more content to load, stopping")
                break

        clicks += 1

    return {
        "articles": articles,
        "total_tokens": total_tokens,
        "errors": errors,
        "clicks": clicks,
        "status": "scraped",
    }


# ── Node 3: Final save & cleanup ─────────────────────────────────────────
async def save_and_close(state: ScraperState) -> dict:
    print("\n── Node 3: Final save ──")
    articles = state["articles"]

    if articles:
        _save_json(articles)
        _save_corpus(articles)

    # Close browser
    browser = state.get("browser")
    if browser:
        await browser.close()
    pw = state.get("pw")
    if pw:
        await pw.stop()

    total_tokens = state.get("total_tokens", 0)
    total_chars = sum(len(a["text"]) for a in articles)

    print(f"\n{'=' * 60}")
    print(f"  SCRAPING COMPLETE")
    print(f"  Articles  : {len(articles)}")
    print(f"  Tokens    : ~{total_tokens:,}")
    print(f"  Chars     : {total_chars:,}")
    print(f"  Errors    : {state.get('errors', 0)}")
    print(f"  Clicks    : {state.get('clicks', 0)}")
    print(f"  Saved to  : {OUTPUT_FILE}")
    print(f"{'=' * 60}")

    return {"status": "done"}


# ── Build Graph ───────────────────────────────────────────────────────────
def build_graph():
    g = StateGraph(ScraperState)
    g.add_node("navigate",       navigate)
    g.add_node("scrape_loop",    scrape_loop)
    g.add_node("save_and_close", save_and_close)
    g.add_edge(START, "navigate")
    g.add_edge("navigate", "scrape_loop")
    g.add_edge("scrape_loop", "save_and_close")
    g.add_edge("save_and_close", END)
    return g.compile()


async def main():
    print("=" * 60)
    print("BMW Press Scraper")
    print(f"Target: ~{TARGET_TOKENS:,} tokens")
    print("Strategy: scrape batch → save → SHOW MORE → repeat")
    print("=" * 60)

    app = build_graph()
    result = await app.ainvoke({
        "articles": [],
        "status": "init",
        "total_tokens": 0,
        "browser": None,
        "context": None,
        "main_page": None,
        "pw": None,
        "errors": 0,
        "clicks": 0,
    })

    print(f"\n✅ Done — {len(result['articles'])} articles, ~{result['total_tokens']:,} tokens")


if __name__ == "__main__":
    asyncio.run(main())
