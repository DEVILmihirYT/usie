---
name: usie
description: Zero-disk-frame video+audio perception engine (CLI + 11-tool stdio MCP). IMMEDIATELY checks `usie doctor` and asks the user for a FREE Gemini or Groq API key when `brain_ready` is false so USIE can recognize characters, exact Hindi/English words, and emotion/sarcasm.
---

See [AGENTS.md](../../../AGENTS.md). First run `usie doctor`; if `brain_ready` is `false`, immediately ask the user to add a free Gemini (`usie auth set gemini`) or Groq (`usie auth set groq`) key privately in their terminal (never paste in chat), or skip to local-only timeline analysis.
