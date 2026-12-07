"""Quick check of experiments/auto_select_raw.py: runs it and verifies the result.

Run from proj2/:
    python experiments/check_auto_raw.py        (about 10 seconds to 1 minute)

It runs the whole automatic selection and prints PASS / FAIL for every expectation:
all five steps are printed, the chosen model and hyperparameters are the expected ones, and
testing.csv is only looked at in the last step.  Standard library only.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
env = dict(os.environ, PYTHONIOENCODING="utf-8")
p = subprocess.run([sys.executable, os.path.join(HERE, "auto_select_raw.py")],
                   capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
out = p.stdout

results = []


def check(name, ok):
    results.append(bool(ok))
    print(("PASS  " if ok else "FAIL  ") + name)


check("the script ends without an error (exit code 0)", p.returncode == 0)
STEPS = [
    ("STEP 1", "distribution of each raw column (11 candidate types, 7-10 per column, log-loss)"),
    ("STEP 2", "best feature subset of 127 (CV F1, 1-SE, independence, fewest features)"),
    ("STEP 3", "optimize eps and the threshold tau"),
    ("STEP 4", "train on all training data, evaluate once on testing.csv"),
    ("SUMMARY OF THE PROCESS", "one-line summary of the four steps"),
]
for step, meaning in STEPS:
    check("prints %s = %s" % (step, meaning), step in out)

cfg_path = os.path.join(HERE, "auto_config_raw7.json")
cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.exists(cfg_path) else {}
check("chosen features = max_temp + min_hum + log_power", cfg.get("features") == ["max_temp", "min_hum", "log_power"])
check("eps = 0.001", cfg.get("eps") == 0.001)
check("threshold = 0.269", abs(cfg.get("threshold", 0) - 0.269) < 1e-9)
check("test confusion matrix TP=38 FP=7 FN=9 TN=311", "TP=38 FP=7 FN=9 TN=311" in out)
check("there is no leftover step 5 (the pipeline has four steps)", "STEP 5" not in out)
check("testing.csv is only evaluated after step 4 starts",
      "STEP 4" in out and "TEST (2022" in out and out.index("STEP 4") < out.index("TEST (2022"))

print()
if all(results):
    print("ALL %d CHECKS PASSED" % len(results))
else:
    print("%d of %d CHECKS FAILED" % (results.count(False), len(results)))
    print(out[-1500:])
sys.exit(0 if all(results) else 1)
