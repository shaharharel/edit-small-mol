"""Training/development panels for CovalentFormer v9.3, built from the D5K source tables.

Entry points:
    loader.load_corpus()       both engines' seven tables, typed and validated
    loader.reconcile()         recompute the handoff's reconciliation targets
    panels.build_panels()      PROXY_FILTERED / AUDITED populations and the matched core
    splits.build_splits()      provisional paper-grouped 75/10/15 with program holdouts
    manifest.write_all()       the compact manifest, fanout report and artifact index
"""
