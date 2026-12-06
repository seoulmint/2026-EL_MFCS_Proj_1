import os
import sys
import argparse
import logging
import math

# ---------------------------------------------------------------------------
# Naive Bayes outlier detector
#
#   P(C | x)  ~  P(C) * prod_i  P(x_i | C)
#
# P(x_i | C) is estimated per class from the training data with one of three
# distribution families (chosen per feature, see "dists" in the config):
#   gauss : normal distribution, parameters = mean, variance
#   kde   : Gaussian kernel density estimate (non-parametric, smooth)
#   cat   : categorical distribution with Laplace (add-alpha) smoothing
# Everything is computed in log space.  Only the standard library is used.
# ---------------------------------------------------------------------------

# instance = [date, avg_temp, max_temp, min_temp, avg_hum, max_hum, min_hum, power]
# Every feature is a function instance -> number, so a "feature set" is just a
# list of names.  Derived features live here too.
FEATURES = {
    "avg_temp": lambda r: r[1],
    "max_temp": lambda r: r[2],
    "min_temp": lambda r: r[3],
    "avg_hum": lambda r: r[4],
    "max_hum": lambda r: r[5],
    "min_hum": lambda r: r[6],
    "power": lambda r: r[7],
    # derived
    "log_power": lambda r: math.log(r[7]),
    "min_hum_x_power": lambda r: r[6] * r[7],
    "temp_range": lambda r: r[2] - r[3],
    "hum_range": lambda r: r[5] - r[6],
    "month": lambda r: int(r[0][5:7]),          # from the date "YYYY-MM-DD"
    # afternoon discomfort index (KMA formula) from the daily max temperature and min humidity
    "di_pm": lambda r: 0.81 * r[2] + 0.01 * r[6] * (0.99 * r[2] - 14.3) + 46.3,
}

# discrete features: name -> number of categories (values 1..K)
CATEGORIES = {"month": 12}

# Hyperparameters and choices (chosen by cross-validation on the training set
# only, see experiments/auto_select.py):
#   features  : which features are used
#   dists     : {feature: "gauss" | "kde" | "cat"}  (default gauss, month: cat)
#   eps       : variance smoothing, var += eps * (variance of the whole column)
#   bw_scale  : KDE bandwidth = bw_scale * Silverman's rule
#   alpha     : Laplace smoothing of the categorical distribution
#   threshold : predict 1 (outlier) when P(1 | x) >= threshold
#   prior     : "empirical" (class frequency) or "uniform" (0.5 / 0.5)
DEFAULT_CONFIG = {
    "features": ["max_temp", "min_hum", "log_power"],
    "dists": {},
    "eps": 1e-3,
    "bw_scale": 1.0,
    "alpha": 1.0,
    "threshold": 0.27,
    "prior": "empirical",
}


def feature_family(cfg, name):
    default = "cat" if name in CATEGORIES else "gauss"
    return cfg.get("dists", {}).get(name, default)


def _mean_var(values):
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return mean, var


def _fit(family, values, total_var, cfg, name):
    """Estimate the parameters of P(x | C) for one class and one feature."""
    if family == "gauss":
        mean, var = _mean_var(values)
        return ("gauss", (mean, var + cfg["eps"] * total_var))
    if family == "kde":
        n = len(values)
        _, var = _mean_var(values)
        h = cfg["bw_scale"] * 1.06 * math.sqrt(var) * n ** (-0.2)   # Silverman's rule
        return ("kde", (list(values), h * h + cfg["eps"] * total_var))
    if family == "cat":
        k = CATEGORIES[name]
        n = len(values)
        probs = [(sum(1 for v in values if v == i) + cfg["alpha"]) / (n + cfg["alpha"] * k)
                 for i in range(1, k + 1)]
        return ("cat", probs)
    raise ValueError("unknown distribution family: {}".format(family))


def _loglik(model, x):
    """log P(x | C) (a log density for gauss/kde, a log probability for cat)."""
    family, p = model
    if family == "gauss":
        mean, var = p
        return -0.5 * math.log(2 * math.pi * var) - (x - mean) ** 2 / (2 * var)
    if family == "kde":
        values, h2 = p
        t = [-(x - v) ** 2 / (2 * h2) for v in values]
        m = max(t)
        return m + math.log(sum(math.exp(a - m) for a in t)) - math.log(len(t)) \
            - 0.5 * math.log(2 * math.pi * h2)
    probs = p
    return math.log(probs[min(max(int(x), 1), len(probs)) - 1])


def training(instances, labels, config=None):
    """Estimate the parameters of the model from the training data only.

    Returns a dict with the priors, the per-class distribution of every
    selected feature and the configuration used.
    """
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)

    classes = [0, 1]
    n = len(labels)
    counts = {c: sum(1 for l in labels if l == c) for c in classes}

    # Prior P(C)
    if cfg["prior"] == "uniform":
        prior = {c: 0.5 for c in classes}
    else:
        prior = {c: counts[c] / n for c in classes}

    # Likelihood P(x_i | C): one distribution per class and per feature
    models = {c: [] for c in classes}
    for name in cfg["features"]:
        f = FEATURES[name]
        column = [f(x) for x in instances]
        _, total_var = _mean_var(column)
        family = feature_family(cfg, name)
        for c in classes:
            values = [column[i] for i in range(n) if labels[i] == c]
            models[c].append(_fit(family, values, total_var, cfg, name))

    return {"config": cfg, "prior": prior, "models": models}


def log_odds(instance, parameters):
    """log P(1 | x) - log P(0 | x)  (used by predict and by the experiments)."""
    cfg = parameters["config"]
    values = [FEATURES[name](instance) for name in cfg["features"]]

    # log P(C) + sum_i log P(x_i | C)   (the evidence P(x) cancels in the ratio)
    score = {}
    for c in (0, 1):
        s = math.log(parameters["prior"][c])
        for x, model in zip(values, parameters["models"][c]):
            s += _loglik(model, x)
        score[c] = s
    return score[1] - score[0]


def predict(instance, parameters):
    """Return 1 (outlier) or 0 (normal) for one instance."""
    # P(1|x) >= threshold  <=>  log-odds >= logit(threshold)
    t = min(max(parameters["config"]["threshold"], 1e-12), 1 - 1e-12)
    return 1 if log_odds(instance, parameters) >= math.log(t / (1 - t)) else 0

def report(predictions, answers):
    if len(predictions) != len(answers):
        logging.error("The lengths of two arguments should be same")
        sys.exit(1)

    # accuracy
    correct = 0
    for idx in range(len(predictions)):
        if predictions[idx] == answers[idx]:
            correct += 1
    accuracy = round(correct / len(answers), 2) * 100

    # precision
    tp = 0
    fp = 0
    for idx in range(len(predictions)):
        if predictions[idx] == 1:
            if answers[idx] == 1:
                tp += 1
            else:
                fp += 1
    precision = round(tp / (tp + fp), 2) * 100

    # recall
    tp = 0
    fn = 0
    for idx in range(len(answers)):
        if answers[idx] == 1:
            if predictions[idx] == 1:
                tp += 1
            else:
                fn += 1
    recall = round(tp / (tp + fn), 2) * 100

    logging.info("accuracy: {}%".format(accuracy))
    logging.info("precision: {}%".format(precision))
    logging.info("recall: {}%".format(recall))

def report_confusion(predictions, answers):
    """Print the confusion matrix and the exact (unrounded) scores.

    Added next to the original report(): report() rounds to two decimals and is left unchanged.
    Labels are ASCII on purpose so that the output works in any terminal.
    """
    tp = sum(1 for p, a in zip(predictions, answers) if p == 1 and a == 1)
    fn = sum(1 for p, a in zip(predictions, answers) if p == 0 and a == 1)
    fp = sum(1 for p, a in zip(predictions, answers) if p == 1 and a == 0)
    tn = sum(1 for p, a in zip(predictions, answers) if p == 0 and a == 0)

    accuracy = (tp + tn) / len(answers)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    logging.info("confusion matrix (rows: actual, columns: predicted)")
    logging.info("                  pred outlier   pred normal")
    logging.info("actual outlier    {:>12d}   {:>11d}".format(tp, fn))
    logging.info("actual normal     {:>12d}   {:>11d}".format(fp, tn))
    logging.info("accuracy {:.1f}%  precision {:.1f}%  recall {:.1f}%  F1 {:.2f}".format(
        accuracy * 100, precision * 100, recall * 100, f1))

def load_raw_data(fname):
    instances = []
    labels = []
    with open(fname, "r") as f:
        f.readline()
        for line in f:
            tmp = line.strip().split(", ")
            tmp[1] = float(tmp[1])
            tmp[2] = float(tmp[2])
            tmp[3] = float(tmp[3])
            tmp[4] = float(tmp[4])
            tmp[5] = int(tmp[5])
            tmp[6] = int(tmp[6])
            tmp[7] = float(tmp[7])
            tmp[8] = int(tmp[8])
            instances.append(tmp[:-1])
            labels.append(tmp[-1])
    return instances, labels

def run(train_file, test_file, config=None):
    # training phase
    instances, labels = load_raw_data(train_file)
    logging.debug("instances: {}".format(instances))
    logging.debug("labels: {}".format(labels))
    parameters = training(instances, labels, config)

    # testing phase
    instances, labels = load_raw_data(test_file)
    predictions = []
    for instance in instances:
        result = predict(instance, parameters)

        if result not in [0, 1]:
            logging.error("The result must be either 0 or 1")
            sys.exit(1)

        predictions.append(result)
    
    # report
    report(predictions, labels)
    report_confusion(predictions, labels)

def command_line_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--training", required=True, metavar="<file path to the training dataset>", help="File path of the training dataset", default="training.csv")
    parser.add_argument("-u", "--testing", required=True, metavar="<file path to the testing dataset>", help="File path of the testing dataset", default="testing.csv")
    parser.add_argument("-l", "--log", help="Log level (DEBUG/INFO/WARNING/ERROR/CRITICAL)", type=str, default="INFO")
    parser.add_argument("-c", "--config", metavar="<json file>", default=None,
                        help="Optional model configuration (e.g. experiments/auto_config.json); default: DEFAULT_CONFIG")

    args = parser.parse_args()
    return args

def main():
    args = command_line_args()
    logging.basicConfig(level=args.log)

    if not os.path.exists(args.training):
        logging.error("The training dataset does not exist: {}".format(args.training))
        sys.exit(1)

    if not os.path.exists(args.testing):
        logging.error("The testing dataset does not exist: {}".format(args.testing))
        sys.exit(1)

    config = None
    if args.config:
        import json
        with open(args.config) as f:
            config = json.load(f)

    run(args.training, args.testing, config)

if __name__ == "__main__":
    main()
