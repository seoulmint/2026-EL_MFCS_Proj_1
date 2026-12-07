"""Demo: show HOW bayes.py works, step by step, and then the result.

Run from this folder:
    python demo_process.py                 # prints everything at once
    python demo_process.py --pause         # waits for Enter between the steps (for a live demo)

bayes.py is not modified; this script only imports its functions (training, predict, log_odds ...).
Standard library only, ASCII output.
"""
import argparse
import logging
import math
import sys

import bayes


def step(title, pause):
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)
    if pause:
        try:
            input("(press Enter) ")
        except EOFError:
            pass


def probability(log_odds):
    if log_odds < -700:
        return 0.0
    if log_odds > 700:
        return 1.0
    return 1.0 / (1.0 + math.exp(-log_odds))


def explain_day(index, instances, labels, params, title):
    x = instances[index]
    cfg = params["config"]
    names = cfg["features"]
    values = [bayes.FEATURES[n](x) for n in names]
    prior_ratio = math.log(params["prior"][1] / params["prior"][0])
    contrib = [bayes._loglik(params["models"][1][k], v) - bayes._loglik(params["models"][0][k], v)
               for k, v in enumerate(values)]
    lo = bayes.log_odds(x, params)
    t = cfg["threshold"]
    cut = math.log(t / (1.0 - t))
    pred = bayes.predict(x, params)
    actual = labels[index]

    print()
    print("{}: {}   (actual: {})".format(title, x[0], "outlier" if actual == 1 else "normal"))
    print("   values        : " + ", ".join("{} = {:.2f}".format(n, v) for n, v in zip(names, values)))
    print("   log prior     : {:+.2f}   (outlier is rare, so we start on the 'normal' side)".format(prior_ratio))
    for n, c in zip(names, contrib):
        print("   {:<14s}: {:+.2f}   (log P(x|outlier) - log P(x|normal))".format(n, c))
    print("   log-odds      : {:+.2f} = {:+.2f} + {:+.2f}".format(lo, prior_ratio, sum(contrib)))
    print("   P(outlier|x)  : {:.2f}   threshold {:.2f}  (log-odds cut {:+.2f})".format(probability(lo), t, cut))
    print("   prediction    : {}  -> {}".format("OUTLIER" if pred == 1 else "normal",
                                               "correct" if pred == actual else "WRONG"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-t", "--training", default="training.csv")
    ap.add_argument("-u", "--testing", default="testing.csv")
    ap.add_argument("--pause", action="store_true", help="wait for Enter between the steps")
    args = ap.parse_args()
    # same stream as print(), so the lines always come out in the order they are written
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    # ---------------------------------------------------------------- step 1
    step("STEP 1  Split the training data by class and count (prior probability)", args.pause)
    train_x, train_y = bayes.load_raw_data(args.training)
    n = len(train_y)
    n1 = sum(train_y)
    n0 = n - n1
    print("training file : {}  ({} days)".format(args.training, n))
    print("normal  (0)   : {:4d} days   prior P(normal)  = {}/{} = {:.3f}".format(n0, n0, n, n0 / n))
    print("outlier (1)   : {:4d} days   prior P(outlier) = {}/{} = {:.3f}".format(n1, n1, n, n1 / n))

    # ---------------------------------------------------------------- step 2
    step("STEP 2  Learn mean and variance of every feature, per class  (training())", args.pause)
    params = bayes.training(train_x, train_y)
    cfg = params["config"]
    print("features used : {}".format(", ".join(cfg["features"])))
    print("(power is used as log(power), i.e. a log-normal distribution)")
    print("hyperparameters: threshold = {}, eps = {}, prior = {}".format(cfg["threshold"], cfg["eps"], cfg["prior"]))
    print()
    print("{:<12s} {:>14s} {:>10s}      {:>14s} {:>10s}".format("feature", "normal mean", "variance", "outlier mean", "variance"))
    for k, name in enumerate(cfg["features"]):
        m0, v0 = params["models"][0][k][1]
        m1, v1 = params["models"][1][k][1]
        print("{:<12s} {:>14.2f} {:>10.2f}      {:>14.2f} {:>10.2f}".format(name, m0, v0, m1, v1))
    print()
    print("Each class is now a normal curve per feature. max_temp: normal days are wide (all seasons),")
    print("outlier days are narrow and hot -> a hot day looks much more like an outlier.")

    # ---------------------------------------------------------------- step 3
    step("STEP 3  Judge single test days  (predict(): sum of log probabilities vs threshold)", args.pause)
    test_x, test_y = bayes.load_raw_data(args.testing)
    pred = [bayes.predict(x, params) for x in test_x]
    caught = [i for i in range(len(test_x)) if test_y[i] == 1 and pred[i] == 1]
    missed = [i for i in range(len(test_x)) if test_y[i] == 1 and pred[i] == 0]
    cold = [i for i in range(len(test_x)) if test_y[i] == 0 and test_x[i][2] < 10]
    print("log-odds = log prior ratio + sum over features of [log P(x|outlier) - log P(x|normal)]")
    print("predict outlier when P(outlier|x) >= threshold  (log-odds >= {:+.2f})".format(
        math.log(cfg["threshold"] / (1 - cfg["threshold"]))))
    if caught:
        explain_day(caught[min(3, len(caught) - 1)], test_x, test_y, params, "Example A, outlier that is caught")
    if missed:
        explain_day(missed[0], test_x, test_y, params, "Example B, outlier that is missed (near the threshold)")
    if cold:
        explain_day(cold[0], test_x, test_y, params, "Example C, a cold normal day")

    # ---------------------------------------------------------------- step 4
    step("STEP 4  Judge all {} test days and count".format(len(test_x)), args.pause)
    tp = sum(1 for p, a in zip(pred, test_y) if p == 1 and a == 1)
    fn = sum(1 for p, a in zip(pred, test_y) if p == 0 and a == 1)
    fp = sum(1 for p, a in zip(pred, test_y) if p == 1 and a == 0)
    print("recall    = found outliers / actual outliers      = {}/({}+{}) = {:.1%}".format(tp, tp, fn, tp / (tp + fn)))
    print("precision = real outliers / days flagged          = {}/({}+{}) = {:.1%}".format(tp, tp, fp, tp / (tp + fp)))
    print()
    bayes.report_confusion(pred, test_y)


if __name__ == "__main__":
    main()
