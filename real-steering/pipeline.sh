#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
modal_cli=${MODAL_CLI:-../recurrent-steering/.venv/bin/modal}
if [[ ${1:-} != --resume ]]; then
    "$modal_cli" run run.py
    "$modal_cli" run vectors.py::main --reference
fi
"$modal_cli" run judge.py::main
"$modal_cli" run vectors.py::main
direction=$(python3 -c 'import json; print("filtered" if json.load(open("filter.json"))["counts"]["accepted"] else "unfiltered")')
"$modal_cli" run evaluate.py::main --direction "$direction"
"$modal_cli" run judge.py::evaluate
"$modal_cli" run choices.py::main --direction "$direction"
