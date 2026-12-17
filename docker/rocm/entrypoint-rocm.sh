#!/bin/bash
. /code/venv/bin/activate
cp -r /code/test /scratch
cp -r /code/demo /scratch
export HOME=/scratch
export IPYTHONDIR=$HOME/.ipython
export MPLCONFIGDIR=$HOME
export MPLBACKEND=Agg
$1