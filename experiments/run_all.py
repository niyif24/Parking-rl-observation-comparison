"""
Step 17 batch runner. Loops through all 6 conditions x N seeds, calling
train.py and then evaluate.py for each combination.

Default is 3 seeds per condition (18 runs total), with --seeds 5 as an
option if there is time. Results accumulate progressively in the results
folder rather than all at the end, so if the script crashes partway, the
completed conditions still have their data saved.

If a condition fails (training crashes or eval errors), the script logs
it and moves on rather than stopping. The end-of-run summary shows which
ones failed so they can be re-run individually with --skip-existing.

"""

import os
import sys
import time
import argparse
import subprocess


# The 6 conditions: 2 environment layouts x 3 observation types
ENVIRONMENT_TYPES = ["simple", "complex"]
OBSERVATION_TYPES = ["kinematic", "lidar", "combined"]

DEFAULT_NUMBER_OF_SEEDS = 3

# Width to pad the status labels to in the end-of-run summary, so the
# run names line up nicely in the output regardless of which label was used.
STATUS_LABEL_WIDTH = 11


# Formats a number of seconds as "Hh Mm" for the progress prints
def formatDuration(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    return f"{hours}h {minutes}m"


# Calls train.py then evaluate.py for one (environment, observation, seed)
# combination. Returns (trainingSucceeded, evaluationSucceeded) so we know
# exactly where each failure happened.
def runOneCondition(environmentType, observationType, seed, modelDir, resultsDir, skipExisting):
    runName = f"{environmentType}_{observationType}_seed{seed}"
    modelPath = os.path.join(modelDir, runName + ".zip")
    resultsPath = os.path.join(resultsDir, runName + ".json")

    # Skipping conditions that are already done, if asked to. Both the
    # model file AND the results JSON have to exist for a run to count as
    # finished - just having a model isn't enough.
    if skipExisting and os.path.exists(modelPath) and os.path.exists(resultsPath):
        print(f"Skipping {runName} (already done)")
        return True, True

    # Running training
    trainingCommand = [
        sys.executable, "-m", "experiments.train",
        "--env", environmentType,
        "--obs", observationType,
        "--seed", str(seed),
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
    parser.add_argument("--resultsDir", type=str, default="./analysis/results/",
                        help="where the evaluation JSONs live")
    arguments = parser.parse_args()

    # Building the list of (environment, observation, seed) combinations.
    # The seed loop is the OUTERMOST one on purpose. This means seed 1 of
    # every condition runs before any seed 2 starts. If the script gets
    # stopped early we end up with at least one seed of every condition,
    # rather than several seeds of just a few conditions.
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
        print(f"  JSONs:  {arguments.resultsDir}")
        print(f"  Tensorboard logs: ./logs/")


if __name__ == "__main__":
    main()