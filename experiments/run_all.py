
# Loops through all 6 conditions x 3 seeds, calling
# train.py and then evaluate.py for each combination.


import os
import sys
import time
import argparse
import subprocess


# The 6 conditions: 2 environment layouts x 3 observation types
ENVIRONMENT_TYPES = ["simple", "complex"]
OBSERVATION_TYPES = ["kinematic", "lidar", "combined"]

DEFAULT_NUMBER_OF_SEEDS = 3
STATUS_LABEL_WIDTH = 11


def formatDuration(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    return f"{hours}h {minutes}m"


# Calls train.py then evaluate.py for one (environment, observation, seed)
# combination.
def runOneCondition(environmentType, observationType, seed, modelDir, resultsDir, skipExisting):
    runName = f"{environmentType}_{observationType}_seed{seed}"
    modelPath = os.path.join(modelDir, runName + ".zip")
    resultsPath = os.path.join(resultsDir, runName + ".csv")

    # Skipping conditions that are already done, if asked to. Both the
    # model file AND the results CSV have to exist for a run to count as
    # finished.
    if skipExisting and os.path.exists(modelPath) and os.path.exists(resultsPath):
        print(f"Skipping {runName} (already done)")
        return True, True

    # Running training
    trainingCommand = [
        sys.executable, "-m", "experiments.train",
        "--env", environmentType,
        "--obs", observationType,
        "--seed", str(seed),
        "--modelDir", modelDir,
    ]
    trainingResult = subprocess.run(trainingCommand)
    trainingSucceeded = trainingResult.returncode == 0

    # Skipping evaluation if training crashed, since there is no model to evaluate
    if not trainingSucceeded:
        print(f"Training failed for {runName}, skipping evaluation")
        return False, False

    # Running evaluation
    evaluationCommand = [
        sys.executable, "-m", "experiments.evaluate",
        "--env", environmentType,
        "--obs", observationType,
        "--seed", str(seed),
        "--modelDir", modelDir,
        "--resultsDir", resultsDir,
    ]
    evaluationResult = subprocess.run(evaluationCommand)
    evaluationSucceeded = evaluationResult.returncode == 0

    return trainingSucceeded, evaluationSucceeded


def main():
    parser = argparse.ArgumentParser(description="Run all conditions for step 17")
    parser.add_argument("--seeds", dest="numberOfSeeds", type=int,
                        default=DEFAULT_NUMBER_OF_SEEDS,
                        help=f"number of seeds per condition (default {DEFAULT_NUMBER_OF_SEEDS})")
    parser.add_argument("--skip-existing", dest="skipExisting", action="store_true",
                        help="skip conditions that already have a model and a results file")
    parser.add_argument("--modelDir", type=str, default="./models/",
                        help="where the trained models live")
    parser.add_argument("--resultsDir", type=str, default="./results/",
                        help="where the evaluation CSVs live")
    arguments = parser.parse_args()

    # Building the list of (environment, observation, seed) combinations.
    conditions = []
    for seed in range(1, arguments.numberOfSeeds + 1):
        for environmentType in ENVIRONMENT_TYPES:
            for observationType in OBSERVATION_TYPES:
                conditions.append((environmentType, observationType, seed))

    totalRuns = len(conditions)

    print(f"Starting full experiment: {totalRuns} runs total")
    print(f"  Environments: {ENVIRONMENT_TYPES}")
    print(f"  Observations: {OBSERVATION_TYPES}")
    print(f"  Seeds:        {arguments.numberOfSeeds} (1 to {arguments.numberOfSeeds})")
    if arguments.skipExisting:
        print(f"  Skip mode:    yes (only running missing conditions)")
    print()

    # Tracking the outcome of every run so we can show a summary at the end
    results = []
    overallStartTime = time.time()

    for runIndex, (environmentType, observationType, seed) in enumerate(conditions, start=1):
        runName = f"{environmentType}_{observationType}_seed{seed}"
        print(f"Run {runIndex}/{totalRuns}: {runName}")
        print()

        runStartTime = time.time()
        trainingSucceeded, evaluationSucceeded = runOneCondition(
            environmentType,
            observationType,
            seed,
            arguments.modelDir,
            arguments.resultsDir,
            arguments.skipExisting,
        )
        runDuration = time.time() - runStartTime

        results.append({
            "runName": runName,
            "trainingSucceeded": trainingSucceeded,
            "evaluationSucceeded": evaluationSucceeded,
            "durationSeconds": runDuration,
        })

        # Showing elapsed time and a rough estimate of how long is left.
        # The estimate uses the average runtime so far, so it gets more
        # accurate as more runs complete.
        elapsedSoFar = time.time() - overallStartTime
        averageRunTime = elapsedSoFar / runIndex
        remainingRuns = totalRuns - runIndex
        estimatedRemaining = remainingRuns * averageRunTime

        print()
        print(f"  Done in {formatDuration(runDuration)}")
        print(f"  Elapsed: {formatDuration(elapsedSoFar)}, "
              f"estimated remaining: {formatDuration(estimatedRemaining)}")
        print()

    # Final summary so we can see at a glance what worked and what did not
    print()
    print(f"All runs complete in {formatDuration(time.time() - overallStartTime)}")
    print()
    print("Summary:")

    failedRuns = []
    for result in results:
        if result["trainingSucceeded"] and result["evaluationSucceeded"]:
            statusLabel = "OK"
        elif not result["trainingSucceeded"]:
            statusLabel = "TRAIN FAIL"
            failedRuns.append(result["runName"])
        else:
            statusLabel = "EVAL FAIL"
            failedRuns.append(result["runName"])

        # Padding the label so the run names line up in the output
        paddedLabel = statusLabel.ljust(STATUS_LABEL_WIDTH)
        print(f"  [{paddedLabel}] {result['runName']} "
              f"({formatDuration(result['durationSeconds'])})")

    print()
    if failedRuns:
        print(f"{len(failedRuns)} of {totalRuns} runs failed.")
        print("To retry just the failed ones:")
        print(f"  python -m experiments.run_all --seeds {arguments.numberOfSeeds} --skip-existing")
    else:
        print()
        print("Results are in:")
        print(f"  Models: {arguments.modelDir}")
        print(f"  CSVs:   {arguments.resultsDir}")
        print(f"  Tensorboard logs: ./logs/")


if __name__ == "__main__":
    main()