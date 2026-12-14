#
# This script reads the reward curves that Stable-Baselines3 logged to
# TensorBoard during training. For each condition it averages the
# curves across the three seeds and plots the average with a shaded area showing
# the mean plus or minus one standard deviation. It produces two figures, one
# for the simple lot and one for the complex lot, each holding three lines (one
# per observation type).

import csv
import os
import glob

import numpy
import matplotlib.pyplot as plt

# This is the reward metric that Stable-Baselines3 writes to TensorBoard.
REWARD_TAG = "rollout/ep_rew_mean"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIRECTORY = os.path.join(PROJECT_ROOT, "logs")
EVALUATION_DIRECTORY = os.path.join(PROJECT_ROOT, "results")
RESULTS_DIRECTORY = os.path.join(PROJECT_ROOT, "analysis", "results")


LAYOUTS = ["simple", "complex"]
OBSERVATION_TYPES = ["kinematic", "lidar", "combined"]

# Number of random seeds that every condition was trained with.
NUMBER_OF_SEEDS = 3

# Number of points on the shared timestep grid used when averaging the seeds.
GRID_POINTS = 300

METRIC_KEYS = ["successRate", "averageEpisodeLength", "totalCollisions"]

METRIC_LABELS = {
    "successRate": "Success rate (%)",
    "averageEpisodeLength": "Average episode length (steps)",
    "totalCollisions": "Total collisions",
}

METRIC_FILE_NAMES = {
    "successRate": "success_rate",
    "averageEpisodeLength": "episode_length",
    "totalCollisions": "collisions",
}

OBSERVATION_LABELS = {
    "kinematic": "Kinematic goal",
    "lidar": "LiDAR",
    "combined": "Combined",
}

# A fixed colour per observation type so the simple and complex plots match.
OBSERVATION_COLOURS = {
    "kinematic": "tab:blue",
    "lidar": "tab:orange",
    "combined": "tab:green",
}


# Reads one TensorBoard run and returns its recorded timesteps and reward
# values.
def loadSingleRun(runDirectory):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    accumulator = EventAccumulator(runDirectory)
    accumulator.Reload()

    # If this run never logged the reward tag then there is nothing to read.
    recordedTags = accumulator.Tags().get("scalars", [])
    if REWARD_TAG not in recordedTags:
        print(f"Warning: no reward tag found in {runDirectory}")
        return numpy.array([]), numpy.array([])

    # Pulling the recorded points out into two arrays, one for the timesteps and
    # one for the matching reward values.
    scalarEvents = accumulator.Scalars(REWARD_TAG)
    steps = numpy.array([event.step for event in scalarEvents])
    rewards = numpy.array([event.value for event in scalarEvents])
    return steps, rewards

def loadConditionCurves(layout, observationType):
    conditionName = f"{layout}_{observationType}"

    # Collecting the reward curve for each seed of this condition.
    seedCurves = []
    for seedNumber in range(1, NUMBER_OF_SEEDS + 1):
        runName = f"{conditionName}_seed{seedNumber}"

        # Match any attempt suffix (_1, _2, _3, …).
        matchingDirectories = glob.glob(os.path.join(LOG_DIRECTORY, runName + "_*"))
        if len(matchingDirectories) == 0:
            print(f"Warning: no log folder found for {runName}")
            continue

        # Use the most recently modified folder (latest training attempt for this seed).
        matchedDirectory = max(matchingDirectories, key=os.path.getmtime)
        steps, rewards = loadSingleRun(matchedDirectory)

        # Skipping this seed if its run had no reward data.
        if len(steps) == 0:
            continue

        seedCurves.append((steps, rewards))

    # If nothing loaded for this condition then there is nothing to average.
    if len(seedCurves) == 0:
        print(f"Warning: no usable runs for condition {conditionName}")
        return numpy.array([]), numpy.array([]), numpy.array([])

    # The seeds may not all reach the same final timestep, so the shared grid is
    # kept inside the range that every seed actually covers.
    earliestStart = max(steps[0] for steps, rewards in seedCurves)
    latestSharedStep = min(steps[-1] for steps, rewards in seedCurves)
    sharedSteps = numpy.linspace(earliestStart, latestSharedStep, GRID_POINTS)

    resampledRewards = []
    for steps, rewards in seedCurves:
        resampledRewards.append(numpy.interp(sharedSteps, steps, rewards))
    resampledRewards = numpy.array(resampledRewards)

    meanReward = resampledRewards.mean(axis=0)
    standardDeviation = resampledRewards.std(axis=0)
    return sharedSteps, meanReward, standardDeviation


# Builds one figure for a single layout, drawing one line per observation type.
def plotLayout(layout):
    figure, axis = plt.subplots(figsize=(8, 5))

    # Adding one line and one shaded band for each observation type.
    for observationType in OBSERVATION_TYPES:
        sharedSteps, meanReward, standardDeviation = loadConditionCurves(layout, observationType)

        # Skipping this observation type if it had no data to plot.
        if len(sharedSteps) == 0:
            continue

        colour = OBSERVATION_COLOURS[observationType]
        label = OBSERVATION_LABELS[observationType]

        # The solid line is the average across the three seeds.
        axis.plot(sharedSteps, meanReward, color=colour, label=label)

        # Working out the upper and lower edges of the shaded band, then filling
        # the gap between them to show how much the seeds varied.
        lowerBand = meanReward - standardDeviation
        upperBand = meanReward + standardDeviation
        axis.fill_between(sharedSteps, lowerBand, upperBand, color=colour, alpha=0.2)

    # Labelling the figure.
    axis.set_title(f"Learning curves in the {layout} lot")
    axis.set_xlabel("Training timesteps")
    axis.set_ylabel("Mean episode reward")
    handles, labels = axis.get_legend_handles_labels()
    if handles:
        axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()

    # Saving the figure into the results folder.
    outputPath = os.path.join(RESULTS_DIRECTORY, f"learning_curves_{layout}.png")
    figure.savefig(outputPath, dpi=150)
    print(f"Saved {outputPath}")
    plt.close(figure)


# Reads one evaluation CSV (the per-episode rows that evaluate.py saved for a
# single seed) and reduces it to the three summary numbers we plot: the success
# rate as a percentage, the average episode length, and the total collisions.
def loadSeedSummary(filePath):
    episodeSuccesses = []
    episodeLengths = []
    episodeCollisions = []

    # Reading the per-episode rows out of the CSV file.
    with open(filePath, "r") as openFile:
        reader = csv.DictReader(openFile)
        for row in reader:
            episodeSuccesses.append(int(row["success"]))
            episodeLengths.append(int(row["length"]))
            episodeCollisions.append(int(row["collision"]))

    # Reducing this seed's episodes down to one value per metric.
    successRate = numpy.mean(episodeSuccesses) * 100
    averageEpisodeLength = numpy.mean(episodeLengths)
    totalCollisions = sum(episodeCollisions)

    return {
        "successRate": successRate,
        "averageEpisodeLength": averageEpisodeLength,
        "totalCollisions": totalCollisions,
    }


# Loads the evaluation CSVs for one condition (one layout with one observation
# type) and returns, for each metric, the list of per-seed values.
def loadConditionMetrics(layout, observationType):
    conditionName = f"{layout}_{observationType}"

    # Starting an empty list for every metric we want to read.
    metricValues = {metricKey: [] for metricKey in METRIC_KEYS}

    for seedNumber in range(1, NUMBER_OF_SEEDS + 1):
        fileName = f"{conditionName}_seed{seedNumber}.csv"
        filePath = os.path.join(EVALUATION_DIRECTORY, fileName)

        # Skipping this seed if its evaluation file is missing.
        if not os.path.exists(filePath):
            print(f"Warning: no evaluation file found for {fileName}")
            continue

        # Reducing this seed's episodes to one value per metric, then storing
        # each value in that metric's list.
        seedSummary = loadSeedSummary(filePath)
        for metricKey in METRIC_KEYS:
            metricValues[metricKey].append(seedSummary[metricKey])

    return metricValues


# Draws one grouped bar chart for a single metric. The x axis holds the two
# parking layouts. Each bar height is the mean across the three seeds and the error bar on it is the
# standard deviation across the seeds.
def plotMetricBarChart(metricKey):
    figure, axis = plt.subplots(figsize=(8, 5))

    # The width of one bar and the x positions of the two layout groups.
    barWidth = 0.25
    layoutPositions = numpy.arange(len(LAYOUTS))

    for observationIndex, observationType in enumerate(OBSERVATION_TYPES):

        # Collecting the mean and the standard deviation for this observation
        # type in each of the two layouts.
        barMeans = []
        barDeviations = []
        for layout in LAYOUTS:
            metricValues = loadConditionMetrics(layout, observationType)
            valuesForMetric = numpy.array(metricValues[metricKey])

            # Using zero if a condition had no data so the bar still appears.
            if len(valuesForMetric) == 0:
                barMeans.append(0)
                barDeviations.append(0)
            else:
                barMeans.append(valuesForMetric.mean())
                barDeviations.append(valuesForMetric.std())

        # Working out where this observation type's bars sit within each group.
        barOffset = (observationIndex - 1) * barWidth
        barPositions = layoutPositions + barOffset

        colour = OBSERVATION_COLOURS[observationType]
        label = OBSERVATION_LABELS[observationType]
        axis.bar(barPositions, barMeans, barWidth, yerr=barDeviations, capsize=4, color=colour, label=label)

    # Labelling the chart and putting the layout names under each group.
    axis.set_title(f"{METRIC_LABELS[metricKey]} across conditions")
    axis.set_xlabel("Parking lot layout")
    axis.set_ylabel(METRIC_LABELS[metricKey])
    axis.set_xticks(layoutPositions)
    axis.set_xticklabels(LAYOUTS)
    axis.legend()
    axis.grid(True, axis="y", alpha=0.3)
    figure.tight_layout()

    # Saving the chart into the results folder.
    outputPath = os.path.join(RESULTS_DIRECTORY, f"comparison_{METRIC_FILE_NAMES[metricKey]}.png")
    figure.savefig(outputPath, dpi=150)
    print(f"Saved {outputPath}")
    plt.close(figure)


# For every condition and every metric it records the mean, standard deviation, minimum
# and maximum across the three seeds.
def writeSummaryTable():
    outputPath = os.path.join(RESULTS_DIRECTORY, "summary_statistics.csv")

    with open(outputPath, "w", newline="") as openFile:
        writer = csv.writer(openFile)

        # Writing the header row.
        writer.writerow(["Condition", "Metric", "Mean", "Standard deviation", "Minimum", "Maximum"])

        # Going through every condition, which is each layout paired with each
        # observation type.
        for layout in LAYOUTS:
            for observationType in OBSERVATION_TYPES:
                conditionName = f"{layout}_{observationType}"
                metricValues = loadConditionMetrics(layout, observationType)

                # Writing one row per metric for this condition.
                for metricKey in METRIC_KEYS:
                    valuesForMetric = numpy.array(metricValues[metricKey])

                    # Skipping this metric if the condition had no data.
                    if len(valuesForMetric) == 0:
                        continue

                    meanValue = valuesForMetric.mean()
                    standardDeviation = valuesForMetric.std()
                    minimumValue = valuesForMetric.min()
                    maximumValue = valuesForMetric.max()

                    writer.writerow([
                        conditionName,
                        METRIC_LABELS[metricKey],
                        f"{meanValue:.3f}",
                        f"{standardDeviation:.3f}",
                        f"{minimumValue:.3f}",
                        f"{maximumValue:.3f}",
                    ])

    print(f"Saved {outputPath}")


# Makes the results folder if needed, then produces every analysis output.
def main():
    os.makedirs(RESULTS_DIRECTORY, exist_ok=True)

    for layout in LAYOUTS:
        plotLayout(layout)

    for metricKey in METRIC_KEYS:
        plotMetricBarChart(metricKey)
    writeSummaryTable()


if __name__ == "__main__":
    main()
