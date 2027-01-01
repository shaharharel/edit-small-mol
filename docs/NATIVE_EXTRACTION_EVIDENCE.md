# Native reader evidence • 1 January 2027

The 23–24 December parent session 62f9cd2c contains 469 assistant calls
described as Extract followed by a space and 142 API-request records with
the same description prefix. The resulting 611 ledger rows are not unique
dispatches. Matching actual workspace paths, including Extractor, retries
and resumptions, yields 535 assistant call IDs across 475 workspaces.
All 475 have worker messages attributed to claude-opus-5. This is transcript
evidence, with no assertion about billing or the origin of every final file.

In src/sarsmith/extraction/frozen, dispatch.json.gz maps the prompt and
template SHA-256 to time, session, assigned papers and message receipt.
templates.json.gz preserves 112 forms with workspace path substitution.
Two exact recovered examples are preserved separately. The literal THREE
AUDITS heading occurs in received prompts for 37 sessions covering 185
papers. This is a lower bound for related instructions and no proof of
audit performance. The matured brief specifies rederiving observed directions,
checking verdicts against observed and desired directions and checking parent
identity. It requires deliberately failing controls. Its claim of 195 caught
errors is not independently reconciled. The audit-silent teammate reported a
separate retrospective review on a growing corpus and 621 proposed corrections,
with no changes applied by that auditor. This does not establish universal
three-audit coverage. The historical GPT prompt source is preserved separately.
It schedules one paper per turn with up to three checker attempts.

The active five native pilot transcripts for session 731ae326 include the
complete matured text in tool responses. Only workspace paths differ.
See native-pilot-evidence.json. The retired driver and initial answers must
remain separate by provenance. At inspection 13 answer JSONs predated the
brief in these workspaces and 11 were byte-identical to retained driver
outputs. Neither file presence nor checker acceptance attests fresh reading.
The usable versus usable+lost packet policy still differs. Do not pool silently.

Reproduce locally with PYTHONPATH=src and the authorized transcript directory
as LOGS. Use an empty scratch directory as OUT. The transcript files remain local.

    python -m sarsmith.extraction.revisions "$LOGS" "$OUT"
    python -m sarsmith.extraction.team_audit "$LOGS"
    python -m sarsmith.extraction.pilot_audit "$B03" "$LOGS" /private/tmp/b03_readings

The native claim/collect adapter is an engineering preview. It requires a
trusted coordinator. No production cutover, sandbox certification or automated
lease recovery is implied by these evidence tests.
