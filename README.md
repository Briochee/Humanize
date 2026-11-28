# Humanize

Humanize builds a writing profile from your own work and uses it to revise drafts in your voice. Python analyzes prose and verse. GPT-6 Luna at Extra High helps interpret style and choose supported edits.

## Get started in Codex

Download or clone this repository. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and the [Codex CLI](https://learn.chatgpt.com/docs/cli/reference). Sign in to Codex with your own account, then run this from the Humanize folder.

```sh
uv run --locked humanize codex
```

On first run, uv sets up a compatible Python environment and installs the pinned English pipeline. The launcher opens Codex CLI in this project with **GPT-6 Luna · Extra High** and gives the session access to your private Humanize directory. Codex uses your own account and usage.

**Codex Desktop:** Run `uv sync --locked` once, open the Humanize folder in Codex, and choose **GPT-6 Luna · Extra High**. Give Codex your draft path, selected profile, and the relevant CLI workflow below. When sandbox permissions require it, allow the local Humanize command to access your private data directory.

No background service or ChatGPT API key is required for Codex. To check your installation and data location, run `uv run --locked humanize doctor`.

## Build a profile and revise

You can ask Codex to revise a draft immediately, or add writing samples to personalize it. Give Codex paths to any documents you wrote where you already keep them. Identify verse samples and add purpose or audience labels if they help you organize the profile. Humanize accepts UTF-8 text, Markdown, DOCX, and text-based PDF. Review the extraction before confirming, especially for PDFs.

In Codex, confirming a sample saves your approval and starts GPT-6 Luna analysis. Humanize saves each completed batch. `humanize status` lists samples under `pending_samples` while they await review or analysis, and under `processed_samples` once analysis finishes. Both arrays contain metadata without excerpts.

Ask Codex to “Rephrase this using my work profile.” Inside the chat, Humanize uses `call prepare_rewrite` and `call apply_rewrite`, with the chat itself as the writer. From a regular terminal, run `uv run --locked humanize --profile work rewrite path/to/draft.md` to launch a separate Codex writer. If that writer is blocked inside Codex, the current chat can still complete and validate the rewrite with the same profile.

An empty profile uses a baseline that varies sentence length, favors plain transitions, allows contractions where appropriate, and replaces stock phrasing with specifics from the draft. Rewrite plans, `status`, and profile inspection report word and document counts for the confirmed samples each uses. Fewer than 1,500 words sets `sparse` to true. The flag is informational.

Humanize stores individually indexed words, phrases, clauses, sentences, paragraphs, and verse lines in local SQLite. It assigns observable descriptors during ingestion. Resumable annotation adds finer observations about register, rhetorical roles, and how the author builds credibility, expresses emotion, or develops an argument.

Humanize directs the rewrite by compiling those observations into a brief. It describes the draft's roles, the writer's vocabulary and word frequencies, and role-specific patterns with evidence. It includes abstract sentence examples that retain grammar and punctuation and mask the sample's subject matter. GPT-6 Luna Extra High composes its own sentences using that brief. It can restate claims, change sentence boundaries, and write equivalent values in the author's voice. A separate meaning review checks facts, conditions, uncertainty, and logical relationships. Automated checks preserve verbatim material such as quotations, code, and links, keep source section order, and flag copied sample phrasing. Failed sections get one more attempt before Humanize restores the original. Sparse or empty profiles can still be used to revise a draft.

After validating the rewrite, Humanize checks for assistant handoffs and sign-offs, stock openings, repeated boilerplate, placeholders, citation artifacts, and a few other editorial patterns. The versioned [rule catalog](humanize_engine/residue_rules.toml) gives each rule a reason and examples. When two confirmed samples in a compatible context show the same habit, the corresponding style finding can defer to the profile. Placeholders, citation artifacts, and punctuation clusters are review findings. For actionable findings, Humanize asks the writer to revisit only the affected sections once. It keeps the first validated version if the second version fails the original checks or adds findings.

`humanize call audit_residue` accepts the draft as JSON on standard input and reports findings without rewriting. Each finding gives the matched wording, an offset range within its section, and any supporting profile references. A successful cleanup reports both the initial findings and any that remain. These findings describe text that may merit editing. They do not identify who wrote it.

The conservative edit-selection calls also support an optional WordNet index. `uv run --locked humanize lexicon` downloads that public archive into your private Humanize directory.

Humanize processes long drafts and extracted text in chunks. The model's context window still applies when Codex reviews edits. Writing sample files can be up to 8 MiB, and PDFs may contain up to 200 pages. Scans require a text export.

When you ask Codex for a staged adaptation, Humanize can use a profile with speaker-labeled drama to plan dialogue, stage directions, questions, and short lines. Supply or verify the facts you want the adaptation to cover. Humanize returns the dramatic speech alongside the original facts, which you can keep on the slides or in speaker notes. Ordinary revisions use the standard writing plan.

## Translate through multiple languages

The optional English round trip runs **English → Simplified Chinese → Japanese → Finnish → English**, the route documented by Lynote. All four requested hops use LibreTranslate, including instances that advertise Simplified Chinese as `zh-Hans`. Its installed models can pivot internally through English when a direct pair is unavailable. [Lynote pipeline](https://github.com/lynote-ai/humanize-text/blob/main/docs/pipeline.md) · [LibreTranslate language models](https://docs.libretranslate.com/guides/supported_languages/)

Humanize reproduces the language route with one local engine and its own grammar and meaning passes. Lynote uses multiple engines and additional LLM rewriting, and Humanize has no measured comparison with that pipeline.

Install LibreTranslate once as a separate tool. Make sure the `libretranslate` executable is on your PATH, or set `HUMANIZE_LIBRETRANSLATE_EXECUTABLE` to its full path. [LibreTranslate installation](https://docs.libretranslate.com/guides/installation/)

```sh
uv tool install --python 3.12 libretranslate
```

```sh
uv run --locked humanize --profile work translate path/to/draft.md
```

Humanize reuses a local LibreTranslate instance on port 5000 when available. If the port is free or belongs to another app, Humanize starts LibreTranslate on an available loopback port and stops that process when the translation hops finish, including after an error. The first start can download models for the four languages. Humanize discards output logs from the subprocess because Argos Translate can include source and translated text in them. Set `HUMANIZE_LIBRETRANSLATE_URL` to use a specific running local instance.

In a Codex chat, ask for the translation round trip with the selected profile. The chat uses `prepare_translation` and then validates the candidate with `apply_rewrite`. The optional ChatGPT connection exposes `translate_draft`. LibreTranslate receives eligible prose only through a loopback connection, with code, quotations, and links held out. The existing Codex or ChatGPT model performs the English grammar pass in the selected voice. A separate meaning review aligns the result with the original draft, checking its facts and claims for translation drift. Unresolved sections fall back to the original.

## Evaluate

```sh
uv run --locked humanize evaluate draft.txt revision.txt --source original.txt
```

The command writes JSON for each UTF-8 file. It reports catalog findings per 1,000 words by category, sentence and paragraph length variation, connective openings, contractions, repeated trigrams, and mean type-token ratio over 200-word windows, including the final partial window. The optional source comparison lists numeric, protected-word, and named-entity differences without a verdict.

These metrics are editorial proxies. They cannot detect AI authorship or serve as evidence of detector evasion.

## Manage profiles

```sh
uv run --locked humanize profile create work
uv run --locked humanize profile create essays
uv run --locked humanize profile list
uv run --locked humanize profile show work
uv run --locked humanize --profile work codex
uv run --locked humanize profile delete work essays
```

Profiles have their own samples, analysis, and saved revisions. An existing database at the original path appears as `default`. Use `--profile NAME` before a command to select a profile, and repeat it when resuming its Codex chat. In Codex Desktop, you can say “Use the work profile for this draft.” Names use 1–32 letters, numbers, or hyphens. `profile list` returns names and the selected profile, while `profile show` returns the selected profile's statistics and excerpts.

Deleting a profile removes its local SQLite data and Humanize-created backup. The command checks every requested name before deleting and refuses profiles in use. Original sample files and Codex chats have their own lifecycles. After deleting `default`, the next command that uses its database creates an empty default profile.

## Resume a session

```sh
uv run --locked humanize resume
uv run --locked humanize resume SESSION_ID
uv run --locked humanize status
uv run --locked humanize analyze
```

`resume` reopens the latest saved Codex chat for this folder. Supply a session ID or name for an older chat. In Codex Desktop, reopen the original chat from the sidebar. [Codex resume](https://learn.chatgpt.com/docs/cli/reference#codex-resume)

You can also start a new chat and say “Resume my Humanize work.” Humanize finds pending reviews and continues analysis from the last saved batch. Run `humanize analyze` for all confirmed samples awaiting analysis in the selected profile, or pass specific document IDs from `status`. To carry a draft into a new chat, ask Humanize to save the revision before leaving. It returns a checkpoint ID and stores the draft, its target context, and selected edits in your private SQLite database. The resumed session checks the current profile before applying edits. Ask Humanize to delete a checkpoint when you no longer need it.

## Private data and sharing

The download contains code and dependencies. Each user starts with their own SQLite profile. By default, Humanize stores it at `~/.local/share/humanize/voice.sqlite3` on macOS and Linux and at `%LOCALAPPDATA%\Humanize\voice.sqlite3` on Windows. Use `HUMANIZE_HOME` for another private directory. Humanize rejects database paths inside Git checkouts and the downloaded Humanize folder. On macOS and Linux, the data directory is restricted to your account and the database uses mode 600. On Windows, the default uses your account’s Local AppData permissions.

Named profiles live in separate folders within the same private data directory. Humanize reads original samples in place and stores extracted text and annotations locally. Keep original samples, exported profile JSON, and drafts outside the checkout, including when sharing a ZIP. Codex receives excerpts for annotation and the draft plus distilled profile measurements for rewriting. Local SQLite storage and Codex conversation history have separate lifecycles.

An existing database in the default directory is picked up automatically. To bring a prototype database from another location, use SQLite’s backup command or copy it while the old service is stopped to the private path shown by `humanize doctor`. On macOS and Linux, set its mode to 600. The first access migrates the database, retaining samples, annotations, and checkpoints. Older samples can be annotated with the current rubric. Resuming a saved revision rebuilds its plan from the saved draft and current profile.

## Optional ChatGPT Work connection

Codex is the default. On macOS or Linux, you can also connect ChatGPT Work to the same local profile through Secure MCP Tunnel and an OAuth provider. Configure the provider to issue RS256 JWT access tokens with the `humanize` scope and register the ChatGPT callback. The service accepts the writer configured in `HUMANIZE_OWNER_SUB`. Use the [nonsecret configuration example](.env.example) and keep the OpenAI Platform key in your secret manager. [Plugin authentication](https://developers.openai.com/plugins/build/auth)

1. Associate a Secure MCP Tunnel with your ChatGPT Work workspace and point its client at `http://127.0.0.1:8765/mcp`. Set `HUMANIZE_RESOURCE_URL` to the HTTPS OAuth resource identifier for the connection. [Secure MCP Tunnel](https://developers.openai.com/api/docs/guides/secure-mcp-tunnels)
2. Start `uv run --locked --extra chatgpt humanize serve --chatgpt` in the configured environment.
3. In ChatGPT Work, add a custom MCP server with **Tunnel** and **OAuth**. Install the private plugin and confirm that it can read your profile. [ChatGPT connection](https://developers.openai.com/api/docs/guides/custom-mcp-server)

ChatGPT model calls use GPT-6 Luna at Extra High through the Responses API. Uploaded binaries are discarded after extraction. If an authorized upload uses a hostname outside `.oaiusercontent.com`, add the exact trusted hostname to `HUMANIZE_FILE_HOSTS`.

## Development checks

```sh
uv run --locked python -m unittest discover -s tests -v
uv run --locked --extra chatgpt python -m unittest discover -s tests -v
```

The first command runs the Codex and core tests. The second includes the optional ChatGPT adapter. To evaluate fidelity, hold out original writing from two purposes and include one verse example. Compare profile-guided revisions with generic rewrites without identifying which is which, and check that facts and commitments survive.
