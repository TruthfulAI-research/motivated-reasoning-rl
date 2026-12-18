"""Graders over readouts and stored transcripts, on inspect_ai's model API.

core.py         the grading loop of a pass: one grader model, one system prompt, one parser; the output rows, the
                rerun rule and the spending cap; the grader models and their settings (GRADERS)
classify.py     the readout classifier in two stages (DeepSeek V4.1 Flash, then GPT-6.1 Sol)
transcript.py   the bias monitor on a policy's reasoning, and the training judge with the reasoning, without it,
                and on the reasoning alone
inputs.py       reading readouts and transcripts; the user messages
parse.py        reading the score or verdict from a reply
prices.py       list prices and the cost of a call
ledger.py       a spending limit that the passes of one setting share
tinker_model.py a Tinker base model as an inspect_ai model (the PaperAudit trainer's judge)

Run the commands from the repo root: the PaperAudit trainer's code (paper_audit/) is imported for its judge call,
its judge message and its parser.
"""
