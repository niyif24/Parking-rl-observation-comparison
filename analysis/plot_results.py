# Step 19: Plot learning curves.
#
# This script reads the reward curves that Stable-Baselines3 logged to
# TensorBoard during training (Step 14). For each condition it averages the
# curves across the five seeds and plots the average with a shaded band showing
# the mean plus or minus one standard deviation. It produces two figures, one
# for the simple lot and one for the complex lot, each holding three lines (one
# per observation type).

import os
import glob

import numpy
import matplotlib.pyplot as plt

# This is the reward metric that Stable-Baselines3 writes to TensorBoard.
REWARD_TAG = "rollout/ep_rew_mean"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_DIRECTORY = os.path.join(PROJECT_ROOT, "logs")
RESULTS_DIRECTORY = os.path.join(PROJECT_ROOT, "analysis", "results")


LAYOUTS = ["simple", "complex"]
OBSERVATION_TYPES = ["kinematic", "lidar", "combined"]

# Number of random seeds that every condition was trained with.
NUMBER_OF_SEEDS = 3

# Number of points on the shared timestep grid used when averaging the seeds.
GRID_POINTS = 300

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
    # kept inside the range that every seed actually covers. This stops the
    # averaging from reading past the end of any single seed's data.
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

        # The solid line is the average across the five seeds.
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


# Makes the results folder if needed, then produces one figure per layout.
def main():
    os.makedirs(RESULTS_DIRECTORY, exist_ok=True)

    for layout in LAYOUTS:
        plotLayout(layout)


if __name__ == "__main__":
    main()