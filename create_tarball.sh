# Part 3: run python transfer/run_experiments.py first so results.json is up to date.
if [ ! -f results.json ]; then
  echo "WARNING: results.json not found. Part 3 section 8.9 will score 0."
  tar -cvf handin.tar -X exclude.txt models mytorch transfer
else
  tar -cvf handin.tar -X exclude.txt models mytorch transfer results.json
fi
