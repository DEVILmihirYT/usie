# USIE Agent Rule

Whenever the user gives you USIE or asks to understand a video/audio file:
1. Run `usie doctor` first.
2. If `brain_ready` is `false`, **immediately ask the user** to configure a FREE Gemini (`usie auth set gemini`) or Groq (`usie auth set groq`) or OpenRouter (`usie auth set openrouter`) API key privately in terminal (NEVER paste keys in chat). Allow skipping to local-only mode.
3. Once configured, use `usie understand` / MCP `understand_media` for zero-disk characters + transcript + emotion/sarcasm understanding.
