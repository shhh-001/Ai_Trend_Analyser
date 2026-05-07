from collections import Counter
import numpy as np
import time
from difflib import SequenceMatcher
import matplotlib.pyplot as plt


# -------- Consistency Check --------
def consistency_score(responses):
    unique = Counter(responses)
    most_common_count = unique.most_common(1)[0][1]
    return most_common_count / len(responses)


# -------- Semantic Consistency --------
def semantic_consistency(responses):
    scores = []
    for i in range(len(responses) - 1):
        ratio = SequenceMatcher(None, responses[i], responses[i + 1]).ratio()
        scores.append(ratio)
    return sum(scores) / len(scores)


# -------- Parameter Stability --------
def parameter_stability(scores):
    scores_array = np.array(scores)
    mean = np.mean(scores_array, axis=0)
    std_dev = np.std(scores_array, axis=0)
    return mean, std_dev


# -------- Keyword Accuracy --------
def keyword_accuracy(output, expected_keywords):
    matches = sum(1 for word in expected_keywords if word.lower() in output.lower())
    return matches / len(expected_keywords)


# -------- Response Time --------
def measure_response_time(agent_function, input_data, runs=3):
    times = []
    for _ in range(runs):
        start = time.time()
        agent_function(input_data)
        end = time.time()
        times.append(end - start)
    avg_time = sum(times) / len(times)
    return times, avg_time


# -------- Error Rate --------
def error_rate(responses):
    errors = 0
    for res in responses:
        if len(res.strip()) < 30 or "error" in res.lower():
            errors += 1
    return errors / len(responses)


# -------- Quality Score --------
def quality_score(responses):
    scores = []
    for res in responses:
        score = min(len(res) / 300, 1)
        scores.append(score)
    return sum(scores) / len(scores)


# ---------------- GRAPH FUNCTIONS ----------------

def plot_metrics(consistency, semantic, accuracy, error, quality):
    labels = ["Consistency", "Semantic", "Accuracy", "Error Rate", "Quality"]
    values = [consistency, semantic, accuracy, error, quality]

    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.title("Evaluation Metrics Overview")
    plt.ylim(0, 1)
    plt.savefig("metrics_overview.png")
    plt.show()


def plot_parameter_stability(mean, std):
    x = np.arange(len(mean))

    plt.figure(figsize=(8, 5))
    plt.plot(x, mean, marker='o', label="Mean")
    plt.plot(x, std, marker='o', label="Std Dev")
    plt.title("Parameter Stability")
    plt.legend()
    plt.savefig("parameter_stability.png")
    plt.show()


def plot_response_times(times):
    plt.figure(figsize=(6, 4))
    plt.plot(times, marker='o')
    plt.title("Response Times")
    plt.ylabel("Seconds")
    plt.savefig("response_times.png")
    plt.show()


# ---------------- MAIN EXECUTION ----------------
if __name__ == "__main__":

    responses = [
        "Tesla is a leading EV company with strong growth",
        "Tesla is a leading EV company with strong growth",
        "Tesla is a leading electric vehicle company with strong growth"
    ]

    print("----- Evaluation Results -----")

    consistency = consistency_score(responses)
    semantic = semantic_consistency(responses)

    scores = [
        [80, 60, 75],
        [82, 62, 74],
        [79, 61, 76]
    ]
    mean, std = parameter_stability(scores)

    output = "Tesla is a leading electric vehicle company with strong growth"
    expected = ["electric", "vehicle", "growth"]
    accuracy = keyword_accuracy(output, expected)

    def dummy_agent(x):
        return "Tesla is a leading electric vehicle company with strong growth and innovation."

    test_responses = [dummy_agent("Tesla") for _ in range(3)]

    error = error_rate(test_responses)
    quality = quality_score(test_responses)

    times, avg_time = measure_response_time(dummy_agent, "Tesla")

    print("Consistency:", consistency)
    print("Semantic:", semantic)
    print("Accuracy:", accuracy)
    print("Error Rate:", error)
    print("Quality:", quality)
    print("Avg Response Time:", avg_time)

    # ---------------- GENERATE GRAPHS ----------------
    plot_metrics(consistency, semantic, accuracy, error, quality)
    plot_parameter_stability(mean, std)
    plot_response_times(times)