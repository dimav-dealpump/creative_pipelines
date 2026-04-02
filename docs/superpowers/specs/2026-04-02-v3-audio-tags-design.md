# ElevenLabs V3 Audio Tags & Voice Styles — Design Spec

## Goal

Enhance the LLM script generation to produce V3-native audio tags (`[tag]` syntax) and punctuation tricks (`...`, `—`, `-`) when the TTS model is `eleven_v3`. Add a voice style selector in the sidebar that guides the LLM's tag usage and emotional delivery.

## Background

ElevenLabs V3 supports inline audio tags in square brackets (e.g., `[laughs]`, `[whispers]`, `[excited]`) that act as stage directions — they modify delivery, insert non-verbal sounds, or shape emotional context. This is a V3-exclusive feature; V2 models would speak tags literally.

V3 also responds to punctuation: `...` for trailing speech/hesitation, `—` for interruptions, `-` for mid-word cutoffs, and `,` for micro-pauses.

## Architecture

### Dual Prompt Files

Two separate prompt files, selected by `BriefProcessor` based on `CreativeBrief.tts_model`:

- **`prompts/brief_processor.md`** — existing file, unchanged. Used for V2 models. Produces clean text without audio tags.
- **`prompts/brief_processor_v3.md`** — new file. Contains the full base prompt PLUS:
  - Audio tags reference (categorized)
  - Punctuation tricks guide
  - `{voice_style_guidance}` placeholder injected at runtime
  - Rules for tag syntax and density

`BriefProcessor` selects the prompt file based on whether `tts_model` starts with `eleven_v3`. All other models use the base prompt.

### Voice Style Presets

Stored in `src/ui/pipeline_runner.py`:

```python
VOICE_STYLE_OPTIONS: dict[str, str] = {
    "Auto (LLM decides)": "auto",
    "Energetic & Upbeat": "energetic",
    "Calm & Trustworthy": "calm",
    "Urgent & Direct": "urgent",
    "Playful & Fun": "playful",
    "Cinematic & Dramatic": "cinematic",
    "Warm & Friendly": "warm",
    "Mysterious & Intriguing": "mysterious",
    "Professional & Polished": "professional",
    "Raw & Authentic": "raw",
}
```

Each preset maps to a guidance paragraph inside the V3 prompt. The guidance gives the LLM a *direction* but explicitly encourages creative freedom. Pattern:

> "Lean toward [direction]. Suggested tags: [examples]. But feel free to mix in other tags, punctuation tricks, and delivery shifts wherever the script benefits."

**Auto** gives the LLM full freedom with no stylistic constraints.

### Style Guidance Definitions

- **Auto**: "Choose audio tags, delivery style, and pacing entirely based on the brief's content. Use the full range of available tags freely. No stylistic constraints — just make it sound great."
- **Energetic**: "Lean toward high energy. Suggested: `[excited]`, `[cheerfully]`, `[laughs]`, `[gasps]`. Fast pacing with `—` interruptions and short punchy lines. But vary the rhythm — drop in a `[pause]` or `[softly]` moment for contrast when it serves the story."
- **Calm**: "Lean toward serenity and reassurance. Suggested: `[calm]`, `[softly]`, `[warm tone]`, `[gentle]`. Use `[pause]` and `...` for breathing room. Longer flowing sentences. But don't flatten — let genuine moments of warmth or quiet excitement come through."
- **Urgent**: "Lean toward urgency and impact. Suggested: `[rushed]`, `[emphasized]`, `[dramatic tone]`, `[intense]`. Short sentences, `—` cuts, `[pause]` before key reveals. But balance — relentless urgency numbs; a brief `[softly]` or `...` moment before the climax hits harder."
- **Playful**: "Lean toward fun and lightness. Suggested: `[playfully]`, `[mischievously]`, `[giggle]`, `[laughs softly]`. Conversational rhythm, surprises, `—` asides. But ground it — a `[sincerely]` or `[warmly]` moment keeps playful from becoming silly."
- **Cinematic**: "Lean toward grandeur and gravitas. Suggested: `[dramatic tone]`, `[documentary style]`, `[pause]`, `[inner monologue]`. Build tension with `...` trailing moments. But let the story breathe — not every line needs weight; contrast with lighter `[curiously]` or `[softly]` beats."
- **Warm & Friendly**: "Lean toward approachability and genuine connection. Suggested: `[warmly]`, `[smiling]`, `[cheerfully]`, `[laughs softly]`. Natural conversational flow, like talking to a good friend. But keep it real — a `[sighs]` or `[hesitates]` moment adds authenticity."
- **Mysterious**: "Lean toward intrigue and tension. Suggested: `[whispers]`, `[pause]`, `[curious]`, `[dramatic tone]`. Use `...` trailing speech and slow reveals. But don't be monotone — surprise the listener with unexpected `[excited]` or `[laughs]` shifts."
- **Professional**: "Lean toward authority and clarity. Suggested: `[confidently]`, `[deliberately]`, `[calm]`, `[emphasized]`. Measured pacing, clean delivery. But not robotic — weave in `[warmly]` or a subtle `[pause]` to keep the human connection."
- **Raw & Authentic**: "Lean toward unpolished realness. Suggested: `[hesitates]`, `[sighs]`, `[clears throat]`, `[stammers]`. Natural speech patterns with `—` self-corrections and `...` trailing thoughts. Like someone talking to a friend, not performing. But don't overdo imperfection — the message still needs to land."

## V3 Prompt Content

### Audio Tags Reference

The V3 prompt includes a categorized tag reference:

**Emotions & Tone:** `[excited]`, `[sad]`, `[angry]`, `[calm]`, `[nervous]`, `[frustrated]`, `[cheerfully]`, `[flatly]`, `[playfully]`, `[curious]`, `[sarcastic]`, `[mischievously]`, `[wistful]`, `[warm]`, `[gentle]`, `[confidently]`, `[sincerely]`

**Delivery Control:** `[whispers]`, `[shouts]`, `[pause]`, `[rushed]`, `[slows down]`, `[emphasized]`, `[deliberately]`, `[softly]`, `[drawn out]`, `[rapid-fire]`, `[timidly]`

**Non-Verbal Sounds:** `[laughs]`, `[laughs softly]`, `[chuckles]`, `[giggle]`, `[sighs]`, `[sigh of relief]`, `[gasps]`, `[clears throat]`, `[hesitates]`, `[stammers]`, `[exhales]`, `[snorts]`

**Sound Effects (use sparingly — 1-2 max per script):** `[applause]`, `[drumroll]`

**Narrative Style:** `[dramatic tone]`, `[documentary style]`, `[news anchor tone]`, `[inner monologue]`, `[whimsical style]`

### Punctuation Tricks

- `...` — trailing speech, hesitation, building anticipation ("And then I found...")
- `—` — interruption, abrupt cut, self-correction ("I was about to give up—but wait")
- `-` — cut-off mid-word, interrupted speech ("I couldn't beli-")
- `,` — micro-pause, natural breathing point

### V3-Specific Rules

1. ALL audio directions MUST use `[square brackets]` — never parentheses, angle brackets, or prose descriptions
2. Tags go inline: before text for mood (`[excited] Check this out!`), after for reactions (`That's amazing [laughs]`), mid-sentence for shifts
3. Re-insert tags every 2-3 sentences in longer scripts (effects fade over distance)
4. Aim for 1-3 tags per segment — enough for expressiveness, not so many they dilute impact
5. The `full_script` field contains tags inline (ElevenLabs V3 interprets them directly)
6. Combine punctuation tricks with tags for maximum effect: `[whispers] And then... [pause] everything changed—`

## UI Integration

### Sidebar Placement

Voice Style selector goes immediately after the TTS Model selector:

```
Voice        [Sarah v]
  "Mature, reassuring..."
  audio preview
TTS Model    [Eleven V3 (latest) v]
Voice Style  [Auto (LLM decides) v]     <-- NEW
```

### V2 Disabled State

When the selected TTS model is NOT `eleven_v3`:
- Selectbox renders with `disabled=True`
- Caption below: "Voice styles require Eleven V3"
- The value is ignored by `BriefProcessor` (no style injection, base prompt used)

### Data Flow

1. `app.py`: `st.sidebar.selectbox("Voice Style", ...)` with key `"voice_style_name"`
2. `generate.py`: reads session state, maps display name to slug via `VOICE_STYLE_OPTIONS`, sets `CreativeBrief.voice_style`
3. `BriefProcessor.__init__`: selects prompt file based on `brief.tts_model`
4. `BriefProcessor.process()`: if V3 prompt, replaces `{voice_style_guidance}` with the matching preset paragraph
5. LLM generates script with `[tags]` and punctuation tricks
6. Script flows to ElevenLabs V3 which interprets tags natively

### No Downstream Changes

ElevenLabs V3 strips tags from spoken output automatically. Word timestamps, segment mapping, and captions all work on the text as-is — tags are not spoken so they won't appear in word alignment data.

## Files Changed

| File | Change |
|------|--------|
| `prompts/brief_processor_v3.md` | **New** — V3 prompt with tags reference, punctuation tricks, style placeholder |
| `src/pipeline/brief_processor.py` | Add `voice_style` field to `CreativeBrief`, prompt file selection by `tts_model`, style guidance injection |
| `src/ui/pipeline_runner.py` | Add `VOICE_STYLE_OPTIONS` dict, `get_voice_style_options()` method |
| `src/ui/app.py` | Add Voice Style selectbox in sidebar with V2 disabled state |
| `src/ui/views/generate.py` | Read `voice_style_name` from session state, map to slug, pass to `CreativeBrief` |
| `tests/test_brief_processor.py` | Tests for prompt selection and style injection |
| `tests/test_pipeline_runner.py` | Tests for voice style options |

## Testing

- `BriefProcessor` selects V3 prompt when `tts_model == "eleven_v3"`
- `BriefProcessor` selects base prompt when `tts_model != "eleven_v3"`
- `voice_style` gets injected into V3 prompt correctly for each preset
- "auto" style produces the freedom-clause guidance
- Unknown style falls back to "auto"
- `VOICE_STYLE_OPTIONS` contains all expected presets
- `get_voice_style_options()` returns the options dict
