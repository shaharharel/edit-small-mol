# Native extraction operator

For “Extract 3,000 new publications using the SARsmith production extraction pipeline and native teammates”, use the checked-out version of docs/SARSMITH_EXTRACTION.md. Never start or resume B03. Use the existing shared registry and next unused batch starting at B04. Do not regenerate an existing assignment.

1. Run `bin/sarsmith extract doctor --backend gpt` for a Codex session or use `--backend claude` in Claude Code. Verify the subscription client is signed in. Never configure an API key.
2. Dry-run `bin/sarsmith extract prepare --batch B04 --sample 3000 --backend gpt --workers 4 --dry-run`, then repeat without the dry-run flag for an authorized campaign. Substitute the selected backend and batch consistently.
3. Codex uses `bin/sarsmith extract run --batch B04 --backend gpt --execute-readers`. Claude uses `bin/sarsmith extract launch --batch B04 --backend claude` and the returned isolated coordinator command. Use a detached terminal. Keep one fresh native context per workspace. Do not send the key, other submissions, prior agent context or additional scientific instructions.
4. Monitor with status. After interruption run resume and restart the native pool or coordinator. Respect live leases. Investigate any failures and report exhausted papers. Validate, merge and report. Never silently discard an assignment or change the checker. Review coverage and scientific disagreement before dataset promotion.
