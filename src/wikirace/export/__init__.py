"""Offline export of graph, article text, selection tasks, agent games and summaries for the static app.

Everything the browser reads is produced here, once, from local files. The output is deterministic: the same inputs
give byte-identical files (sorted JSON keys, gzip without a timestamp or file name). Only selection-set tasks are
exported; protected sets are never opened. Files that the Play screen loads carry no true distance.

    python -m wikirace.export graph      # forward/reverse CSR and titles
    python -m wikirace.export tasks      # selection tasks (play list without distances, watch list with d0)
    python -m wikirace.export content    # full article text with link spans, parsed from the local dump
    python -m wikirace.export infobox    # the lead's infobox as label/value rows, parsed from the local dump
    python -m wikirace.export replay RUN # replay n4 / b / ppo0..2 with Navigator and the decision hook (cached)
    python -m wikirace.export validate   # replays against the existing selection records; any mismatch fails
    python -m wikirace.export agents     # per-task decisions and routes of every exported agent
    python -m wikirace.export results    # summary records copied with source path and hash
    python -m wikirace.export manifest   # app/public/data/manifest.json
"""
