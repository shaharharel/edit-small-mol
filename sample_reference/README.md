# Sample reference tables

25 papers drawn from the frozen v9.3-GPT-3K reference, enough to exercise the adapter's
mechanics without shipping the corpus.

**Evidence columns are stripped.** Every column whose name carries publication text or source
evidence — quotes, paper text, titles, DOIs, objectives, hypotheses, strategies, rationales,
notes — was dropped before writing. What remains is structural: identifiers, eligibility flags,
SMILES, and the join keys the adapter needs.

This sample cannot reproduce the exact-count regression tests (79,502 structural pair rows and
so on); those assert against the full reference and skip when it is absent, which is the
intended behaviour. It exercises eligibility filtering, primary-reading selection, identity
dedup and the join paths.
