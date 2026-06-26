# Social Content Agent

**Turn any article into ready-to-publish social media posts in seconds** — powered by OpenAI GPT-4o and automatically scheduled via [Zernio](https://zernio.link/kevin-meneses).

Stop spending hours repurposing content manually. Paste a URL, pick your platforms, and let AI generate platform-optimized posts for Twitter/X, LinkedIn, Reddit, Threads, Bluesky, and Instagram — then schedule them directly to your social accounts through Zernio.

---

## Features

- **AI content generation** — GPT-4o writes platform-native copy: Twitter threads, LinkedIn articles, Reddit posts, and more
- **AI image generation** — gpt-image-1 creates a matching visual for each post
- **Auto-scheduling** — posts land in your Zernio queue with configurable staggered timing
- **Dry-run mode** — preview everything before publishing a single post
- **Multi-platform** — Twitter/X, LinkedIn, Reddit, Threads, Bluesky, Instagram

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env` with your keys:

```
OPENAI_API_KEY=sk-...
ZERNIO_API_KEY=sk_...
```

Get your Zernio API key at [zernio.link/kevin-meneses](https://zernio.link/kevin-meneses).

### 3. Run

```bash
# Preview only (no posts sent)
python agent.py https://example.com/article --dry-run

# Schedule for a specific time
python agent.py https://example.com/article --platforms twitter,linkedin --schedule 2026-06-27T10:00:00Z

# Publish immediately
python agent.py https://example.com/article --platforms twitter,linkedin --publish-now

# With AI-generated image
python agent.py https://example.com/article --platforms twitter,linkedin --publish-now --with-image
```

---

## Options

| Flag | Description |
|------|-------------|
| `--platforms` / `-p` | Comma-separated platforms (default: `twitter,linkedin`) |
| `--schedule` / `-s` | ISO 8601 datetime for first post (e.g. `2026-06-27T10:00:00Z`) |
| `--stagger` | Hours between posts when scheduling multiple platforms (default: `3`) |
| `--publish-now` | Publish immediately instead of scheduling |
| `--with-image` | Generate and attach an AI image to the post |
| `--dry-run` | Preview generated content without posting |

---

## Supported Platforms

| Platform | Format |
|----------|--------|
| Twitter/X | Thread of 3 tweets |
| LinkedIn | 200-250 word professional post |
| Reddit | Title + conversational body |
| Threads | 1-3 sentence casual post |
| Bluesky | Max 290 char post |
| Instagram | Caption with hashtags |

---

## Requirements

- Python 3.10+
- OpenAI API key (GPT-4o + gpt-image-1)
- [Zernio](https://zernio.link/kevin-meneses) account with connected social profiles

---

## Schedule and publish with Zernio

This agent uses [Zernio](https://zernio.link/kevin-meneses) to schedule and publish posts across all your social accounts from a single dashboard. Connect your profiles once and let the agent handle the rest.

👉 **[Get started with Zernio →](https://zernio.link/kevin-meneses)**
