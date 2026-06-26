#!/usr/bin/env python3
"""
AI Content Agent — Article → Social Posts
Uses OpenAI to read any article and generate platform-optimized content,
then schedules everything via the Zernio API.

Usage:
  python agent.py <url> [options]

Examples:
  python agent.py https://example.com/article --dry-run
  python agent.py https://example.com/article --platforms twitter,linkedin --schedule 2026-06-27T10:00:00Z
  python agent.py https://example.com/article --platforms twitter,linkedin,reddit --publish-now
"""

import os
import re
import sys
import json
import argparse
from datetime import datetime, timedelta, timezone

import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

# ── Config ───────────────────────────────────────────────────────────────────

ZERNIO_BASE = "https://zernio.com/api/v1"

PLATFORM_INSTRUCTIONS = {
    "twitter": (
        "A Twitter/X thread of 3 tweets. Each tweet max 270 chars. "
        "Hook in tweet 1. Return as a JSON array of strings: [\"tweet1\", \"tweet2\", \"tweet3\"]"
    ),
    "linkedin": (
        "A LinkedIn post, 200-250 words. Professional tone. Hook opener, "
        "3 key insights, CTA at the end, 3-5 hashtags. Return as a JSON string."
    ),
    "reddit": (
        "A Reddit post. Title max 300 chars (no clickbait). Body 200-400 words, "
        "conversational, NO hashtags. Return as JSON: {\"title\": \"...\", \"body\": \"...\"}"
    ),
    "threads": (
        "A Threads post, 1-3 sentences, casual and conversational. "
        "No hashtags. Return as a JSON string."
    ),
    "bluesky": (
        "A Bluesky post max 290 chars. Key insight + 1-2 optional hashtags. "
        "Return as a JSON string."
    ),
    "instagram": (
        "An Instagram caption, 120-180 words, engaging with emojis. "
        "10 relevant hashtags on a new line at the end. Return as a JSON string."
    ),
}


# ── Step 1: Fetch + extract article ──────────────────────────────────────────

def fetch_article_text(url: str) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,*/*;q=0.9",
        "Accept-Language": "en-US,en;q=0.5",
    }
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    html = resp.text

    for tag in ["script", "style", "nav", "footer", "header", "aside", "form"]:
        html = re.sub(rf"<{tag}[\s\S]*?</{tag}>", "", html, flags=re.IGNORECASE)

    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:8000]


def extract_article_data(raw_text: str, client: OpenAI) -> dict:
    msg = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=512,
        messages=[{
            "role": "user",
            "content": (
                "Extract the main article from this webpage text.\n"
                "Return ONLY valid JSON (no markdown fences) with exactly:\n"
                "- title: article title\n"
                "- summary: 2-3 sentence summary\n"
                "- keyPoints: array of 3-5 key points\n\n"
                f"Webpage text:\n{raw_text}"
            ),
        }],
    )
    raw = _strip_fences(msg.choices[0].message.content)
    return json.loads(raw)


# ── Step 2: Generate content with Claude ─────────────────────────────────────

def generate_social_content(article: dict, platforms: list[str], client: OpenAI) -> dict:
    article_block = (
        f"Title: {article['title']}\n"
        f"Summary: {article['summary']}\n"
        "Key Points:\n"
        + "\n".join(f"  • {p}" for p in article["keyPoints"])
    )

    platform_specs = "\n".join(
        f"  \"{p}\": {PLATFORM_INSTRUCTIONS[p]}" for p in platforms
    )

    msg = client.chat.completions.create(
        model="gpt-4o",
        max_tokens=2048,
        messages=[{
            "role": "user",
            "content": (
                "You are a social media expert. Based on the article below, generate content for each platform.\n\n"
                f"Article:\n{article_block}\n\n"
                "Platform-specific requirements:\n"
                f"{platform_specs}\n\n"
                "Return ONLY valid JSON (no markdown fences) where each key is a platform name "
                "and the value matches the format described above for that platform."
            ),
        }],
    )
    raw = _strip_fences(msg.choices[0].message.content)
    return json.loads(raw)


# ── Step 3: Image generation ─────────────────────────────────────────────────

def generate_image_prompt(article: dict, client: OpenAI) -> str:
    msg = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=200,
        messages=[{
            "role": "user",
            "content": (
                "Write a DALL-E 3 image prompt for a social media post about this article.\n"
                "Rules: professional look, no text or words in the image, "
                "suitable for Instagram and LinkedIn, modern style.\n"
                "Return ONLY the prompt, nothing else.\n\n"
                f"Title: {article['title']}\n"
                f"Summary: {article['summary']}"
            ),
        }],
    )
    return msg.choices[0].message.content.strip()


def generate_image_dalle(prompt: str, client: OpenAI) -> bytes:
    """Generate a 1024x1024 image with gpt-image-1 and return raw PNG bytes."""
    import base64
    response = client.images.generate(
        model="gpt-image-1",
        prompt=prompt,
        n=1,
        size="1024x1024",
    )
    return base64.b64decode(response.data[0].b64_json)


def upload_image_to_zernio(image_bytes: bytes, api_key: str) -> str:
    """Upload PNG bytes to Zernio via presign workflow. Returns the public URL."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    presign_resp = requests.post(
        f"{ZERNIO_BASE}/media/presign",
        json={"filename": "post-image.png", "contentType": "image/png"},
        headers=headers,
        timeout=10,
    )
    presign_resp.raise_for_status()
    presign_data = presign_resp.json()

    upload_url = presign_data["uploadUrl"]
    public_url = presign_data["publicUrl"]

    put_resp = requests.put(
        upload_url,
        data=image_bytes,
        headers={"Content-Type": "image/png"},
        timeout=60,
    )
    put_resp.raise_for_status()
    return public_url


# ── Step 4: Zernio posts API ──────────────────────────────────────────────────

def get_zernio_accounts(api_key: str) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    resp = requests.get(f"{ZERNIO_BASE}/accounts", headers=headers, timeout=10)
    resp.raise_for_status()
    data = resp.json()

    if isinstance(data, list):
        accounts = data
    elif isinstance(data, dict):
        accounts = data.get("data") or data.get("accounts") or data.get("items") or []
    else:
        accounts = []

    return {
        acc["platform"].lower(): acc.get("_id") or acc.get("id", "")
        for acc in accounts
    }


def post_to_zernio(
    content: str,
    platform: str,
    account_id: str,
    scheduled_for: str | None,
    publish_now: bool,
    api_key: str,
    media_url: str | None = None,
) -> dict:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload: dict = {
        "content": content,
        "platforms": [{"platform": platform, "accountId": account_id}],
        "timezone": "UTC",
    }
    if media_url:
        payload["mediaItems"] = [{"url": media_url, "type": "image"}]
    if publish_now:
        payload["publishNow"] = True
    elif scheduled_for:
        payload["scheduledFor"] = scheduled_for

    resp = requests.post(f"{ZERNIO_BASE}/posts", json=payload, headers=headers, timeout=10)
    resp.raise_for_status()
    return resp.json()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return text.strip()


def _content_to_string(content) -> str:
    if isinstance(content, list):
        return "\n\n".join(content)
    if isinstance(content, dict):
        return f"{content.get('title', '')}\n\n{content.get('body', '')}"
    return str(content)


def _print_preview(platform: str, content) -> None:
    bar = "─" * 52
    print(f"\n{bar}")
    print(f"  {platform.upper()}")
    print(bar)
    if isinstance(content, list):
        for i, post in enumerate(content, 1):
            print(f"[{i}/{len(content)}] {post}\n")
    elif isinstance(content, dict) and "title" in content:
        print(f"Title: {content['title']}\n\n{content['body']}")
    else:
        print(content)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="AI Content Agent: Article → Social Posts via Claude + Zernio",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "platforms: twitter, linkedin, reddit, threads, bluesky, instagram\n\n"
            "Examples:\n"
            "  python agent.py https://example.com/post --dry-run\n"
            "  python agent.py https://example.com/post -p twitter,linkedin -s 2026-06-27T10:00:00Z\n"
            "  python agent.py https://example.com/post -p twitter,linkedin --publish-now"
        ),
    )
    parser.add_argument("url", help="Article URL to process")
    parser.add_argument(
        "--platforms", "-p",
        default="twitter,linkedin",
        help="Comma-separated list of target platforms (default: twitter,linkedin)",
    )
    parser.add_argument(
        "--schedule", "-s",
        metavar="DATETIME",
        help="ISO 8601 datetime for the first post (e.g. 2026-06-27T10:00:00Z)",
    )
    parser.add_argument(
        "--stagger",
        type=int,
        default=3,
        metavar="HOURS",
        help="Hours between each post when scheduling multiple platforms (default: 3)",
    )
    parser.add_argument(
        "--publish-now",
        action="store_true",
        help="Publish immediately instead of scheduling",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview generated content without posting to Zernio",
    )
    parser.add_argument(
        "--with-image",
        action="store_true",
        help="Generate and attach an image with DALL-E 3 (requires OPENAI_API_KEY)",
    )
    args = parser.parse_args()

    openai_key = os.environ.get("OPENAI_API_KEY", "")
    zernio_key = os.environ.get("ZERNIO_API_KEY", "")

    if not openai_key:
        print("Error: OPENAI_API_KEY is not set in .env")
        sys.exit(1)
    if not zernio_key and not args.dry_run:
        print("Error: ZERNIO_API_KEY is not set (or use --dry-run to preview)")
        sys.exit(1)

    platforms = [p.strip().lower() for p in args.platforms.split(",")]
    invalid = [p for p in platforms if p not in PLATFORM_INSTRUCTIONS]
    if invalid:
        print(f"Invalid platforms: {invalid}")
        print(f"Valid options: {list(PLATFORM_INSTRUCTIONS)}")
        sys.exit(1)

    openai_client = OpenAI(api_key=openai_key)

    # ── Step 1: Read article ──────────────────────────────────────────────────
    print(f"\n📰 Fetching: {args.url}")
    raw_text = fetch_article_text(args.url)
    print(f"   {len(raw_text)} chars extracted")

    print("   Extracting structure with gpt-4o-mini...")
    article = extract_article_data(raw_text, openai_client)
    print(f"\n   Title   : {article['title']}")
    print(f"   Summary : {article['summary'][:110]}...")

    # ── Step 2: Generate ──────────────────────────────────────────────────────
    print(f"\n✍️  Generating content for {', '.join(platforms)} with gpt-4o...")
    posts = generate_social_content(article, platforms, openai_client)

    # ── Step 2b: Generate image ───────────────────────────────────────────────
    media_url: str | None = None
    if args.with_image:
        print("\n🎨 Generating image with gpt-image-1...")
        img_prompt = generate_image_prompt(article, openai_client)
        print(f"   Prompt : {img_prompt[:90]}...")
        image_bytes = generate_image_dalle(img_prompt, openai_client)
        print(f"   Size   : {len(image_bytes) // 1024} KB")
        if not args.dry_run:
            print("   Uploading to Zernio...")
            media_url = upload_image_to_zernio(image_bytes, zernio_key)
            print(f"   URL    : {media_url[:70]}...")
        else:
            print("   (dry-run: skipping upload)")

    # ── Step 3: Preview ───────────────────────────────────────────────────────
    print("\n" + "═" * 52)
    print("  GENERATED CONTENT PREVIEW")
    print("═" * 52)
    for platform in platforms:
        _print_preview(platform, posts.get(platform, "(not generated)"))

    if args.dry_run:
        print("\n\n✅ Dry run complete — no posts sent. Remove --dry-run to schedule.\n")
        return

    # ── Step 4: Zernio accounts ───────────────────────────────────────────────
    print("\n🔗 Fetching Zernio connected accounts...")
    try:
        accounts = get_zernio_accounts(zernio_key)
        connected = list(accounts.keys())
        print(f"   Found: {connected if connected else '(none)'}")
    except requests.HTTPError as e:
        print(f"   Error: {e}")
        sys.exit(1)

    # ── Step 5: Schedule / publish ────────────────────────────────────────────
    if args.publish_now:
        print("\n🚀 Publishing now...")
    else:
        base = (
            datetime.fromisoformat(args.schedule.replace("Z", "+00:00"))
            if args.schedule
            else datetime.now(timezone.utc) + timedelta(hours=1)
        )
        print(f"\n⏰ Scheduling — first post at {base.strftime('%Y-%m-%d %H:%M UTC')} "
              f"(+{args.stagger}h between each)...")

    scheduled_count = 0
    for i, platform in enumerate(platforms):
        if platform not in accounts:
            print(f"  ✗ {platform}: no account connected in Zernio — skipping")
            continue

        content_str = _content_to_string(posts.get(platform, ""))
        if not content_str.strip():
            print(f"  ✗ {platform}: no content generated — skipping")
            continue

        schedule_time: str | None = None
        if not args.publish_now:
            post_dt = base + timedelta(hours=i * args.stagger)
            schedule_time = post_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

        try:
            result = post_to_zernio(
                content_str, platform, accounts[platform],
                schedule_time, args.publish_now, zernio_key,
                media_url=media_url,
            )
            post_id = result.get("_id") or result.get("id", "?")
            if args.publish_now:
                print(f"  ✓ {platform}: published (id: {post_id})")
            else:
                print(f"  ✓ {platform}: scheduled for {schedule_time} (id: {post_id})")
            scheduled_count += 1
        except requests.HTTPError as e:
            print(f"  ✗ {platform}: API error — {e.response.text if e.response else e}")
        except Exception as e:
            print(f"  ✗ {platform}: unexpected error — {e}")

    action = "published" if args.publish_now else "scheduled"
    print(f"\n✅ Done! {scheduled_count}/{len(platforms)} posts {action}.\n")


if __name__ == "__main__":
    main()
