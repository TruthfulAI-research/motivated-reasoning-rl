"""Item generation for the canada_rl run (PLAN.md step 4): entities, training families F1-F5, eval levels L1/L2 and
the sealed confirmation items, the suitability audit and the final item files. Run from motivated_reasoning/:

    zsh -ic 'uv run --project canada_rl python -m canada_rl.itemgen.<module> ...'

(zsh -ic loads the API keys). The run folder is required: CANADA_RL_RUN=<run folder> (common.RUN, checked by
common.require_run at every command line); outputs go there, and every model call is recorded in
records/itemgen_calls.jsonl there. Inputs that the pipeline does not make (the entity tables, the Codex-written eval
prompts) are passed by path (entities.py merge --tables, restyle.py --guards-items / --l3l4-items); README.md says
what they are.
"""
