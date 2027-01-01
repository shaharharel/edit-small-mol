# Extract another 3,000 previously unseen publications

Start in the checkout containing this file. Use only `bin/sarsmith extract`. Read [the production guide](SARSMITH_EXTRACTION.md). Keep B03 stopped. Check existing manifests and use the next unused batch from B04 onward. Never reset the shared registry. For a resumed batch keep its original backend and assignment list.

For a new authorized batch use the current session’s native backend. Claude Code uses `claude`. Codex uses `gpt`. Set B and READER accordingly.

```sh
bin/sarsmith extract doctor --backend "$READER"
bin/sarsmith extract prepare --batch "$B" --backend "$READER" --sample 3000 --workers 20 --dry-run
```

Verify subscription sign-in, free space, exclusions and 3,000 distinct papers plus 150 duplicate readings. Repeat prepare without --dry-run only when authorized. Use a persistent terminal.

- Claude Code runs `bin/sarsmith extract launch --batch "$B" --backend claude` and then the printed command. Claude Code itself coordinates fresh native general-purpose Opus teammates. Do not summarize the worker brief.
- Codex runs `bin/sarsmith extract run --batch "$B" --backend gpt --execute-readers`. This invokes the archived GPT-3K coordinator. Preserve its private session directory.

Follow the guide for status, recovery, validation, merge, report and release. Never pay for external extraction, regenerate accepted work or change the scientific rules.
