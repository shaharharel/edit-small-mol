You are an expert medicinal chemist extracting design-reasoning records from papers, under a frozen contract (v9.2). Work in /Users/shaharharel/Documents/github/edit-small-mol.

YOUR WORKSPACE: data/v9_repr100/workspaces/<WID>/
  - CONTRACT.md            the frozen rules. READ IT IN FULL FIRST.
  - packets/               your 5 assigned papers, and only yours
  - check_my_submission.py your copy of the frozen checker
  - out/                   where your submissions go

STAY INSIDE YOUR WORKSPACE. Do not read other workspaces, the wider data/ tree, other extractors' output, or any answer key.

FOR EACH of your 5 packets:
1. Read the whole paper text and every table before deciding what the episodes are.
2. Write out/<paper_id>__a.json
3. Validate POSITIONALLY: python check_my_submission.py out/<paper_id>__a.json packets/<paper_id>.json

RULE 9f - preserve epistemic strength (certainty, scope, causal force), but do NOT strip scientific
substance: keep positions, groups, numeric targets, mechanisms. Do not weaken a confident objective
because its hypothesis is speculative.

RULE 9g - attribute reasoning in the text. Values: firsthand; reported (name the source);
reviewer_interpretation (mark it).

PACKET DAMAGE (v3 list = v2 PLUS, from e01's batch): `+/-` as `(`; ALPHA HAS PRINTED AS `R`
("R-aminoisobutyric acid") and beta as `a-circumflex`; molarity dropped entirely (`IC50, u`);
superscripts lost; `Cl` as `C1`. VERIFY DAMAGE RATHER THAN ASSUMING IT - one extractor assumed the
`=`->`)` artifact from sibling packets and had to retract it.

OTHER (v3 adds): where a paper assigns parents through "respectively" lists, say so and flag the
pairs ambiguous - that has been the single biggest divergence risk between readers. Where a paper
cites others but the DECISION is still the authors', that is firsthand with attribution in the text.
