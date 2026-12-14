import sys
import argparse
import subprocess


# The 6 conditions to run: 2 environment layouts x 3 observation types
ENVIRONMENT_TYPES = ["simple", "complex"]
OBSERVATION_TYPES = ["kinematic", "lidar", "combined"]

# Using a high seed so the pilot runs don't clash with seeds 1-3
PILOT_SEED = 99
PILOT_TIMESTEPS = 100_000


# Returns True if it finished without errors, False otherwise.
def runOneCondition(environmentType, observationType, seed, timesteps):
    command = [
        sys.executable, "-m", "experiments.train",
        "--env", environmentType,
        "--obs", observationType,
        "--seed", str(seed),
        "--timesteps", str(timesteps),
    ]

    # Running train.py and waiting for it to finish.
    result = subprocess.run(command)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Pilot run of all 6 conditions")
    parser.add_argument("--seed", type=int, default=PILOT_SEED,
                        help=f"seed for the pilot (default {PILOT_SEED})")
    parser.add_argument("--timesteps", type=int, default=PILOT_TIMESTEPS,
                        help=f"timesteps per run (default {PILOT_TIMESTEPS})")
    arguments = parser.parse_args()

    # Building the full list of (environment, observation) pairs to run.
    # Nested for loops give us all 6 combinations.
    conditions = []
    for environmentType in ENVIRONMENT_TYPES:
        for observationType in OBSERVATION_TYPES:
            conditions.append((environmentType, observationType))

    totalConditions = len(conditions)

    print(f"Starting pilot: {totalConditions} conditions at {arguments.timesteps} timesteps each")
    print(f"Pilot seed: {arguments.seed}")
    print()

    # Tracking which conditions worked and which broke. We don't stop on
    # the first failure because we want to know about all the problems
    # at once.
    results = []

    for conditionIndex, (environmentType, observationType) in enumerate(conditions, start=1):
        print(f"Condition {conditionIndex}/{totalConditions}: "
              f"{environmentType} + {observationType}")
        print()

        succeeded = runOneCondition(
            environmentType,
            observationType,
            arguments.seed,
            arguments.timesteps,
        )

        results.append({
            "environmentType": environmentType,
            "observationType": observationType,
            "succeeded": succeeded,
        })

        print()

    # Printing a summary so we can see at a glance which ones worked
    print("Pilot summary:")
    for result in results:
        status = "OK    " if result["succeeded"] else "FAILED"
        print(f"  [{status}] {result['environmentType']} + {result['observationType']}")

    failedCount = sum(1 for r in results if not r["succeeded"])
    print()
    if failedCount > 0:
        print(f"{failedCount} of {totalConditions} conditions failed. "
              f"Check the output above for errors.")
    else:
        print(f"All {totalConditions} pilot runs completed.")



if __name__ == "__main__":
    main()