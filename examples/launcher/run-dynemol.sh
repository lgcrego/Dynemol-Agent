#!/bin/bash
# Template Dynemol launcher for Dynemol-Agent.
#
# The agent runs this script from each stage directory (card.inpt and input.pdb are
# there), synchronously, as `bash run-dynemol.sh` or `bash run-dynemol.sh preview`.
# It must
#   - run Dynemol in the current directory and return only when the MD has finished;
#   - pass the optional argument (`preview`) on to Dynemol;
#   - keep the environment it receives (the agent sets AGENT and AGENT_RESUME);
#   - exit with Dynemol's status.
# A batch-queue submission that returns at once does not work here.
#
# Copy it, set DYNEMOLDIR (the directory with the compiled `dynemol` and env.sh), and
# point the agent at it:  export DYNEMOL_AGENT_LAUNCHER=$HOME/bin/run-dynemol.sh

set -e
export DYNEMOLWORKDIR="$(pwd)"
export DYNEMOLDIR="${DYNEMOLDIR:?set DYNEMOLDIR to your Dynemol build directory}"
# export OMP_NUM_THREADS=4        # threads for Dynemol (machine dependent)

exec "$DYNEMOLDIR/dynemol" "$@"
