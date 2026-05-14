"""
custom_parking.py
Custom parking environments for the RL parking project.
Subclasses highway-env's ParkingEnv with simple and complex lot layouts.
"""

import numpy as np
from highway_env.envs.parking_env import ParkingEnv
from highway_env.road.road import Road, RoadNetwork
from highway_env.road.lane import StraightLane, LineType
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Landmark, Obstacle


class SimpleParkingEnv(ParkingEnv):
    """
    Simple open parking lot with wide aisles and a small number of parked cars.
    Two rows of spots face a central driving aisle. Inherits reward and
    termination logic from ParkingEnv, only the layout is customised.
    """

    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        config.update({
            "parking_spots": 10,
            "lot_length": 8,
            "lot_width": 4,
            "aisle_width": 10,
            "vehicles_count": 3,
            "parked_vehicles": 4,
            "duration": 100,
            "controlled_vehicles": 1,
            "screen_width": 700,
            "screen_height": 700,
        })
        return config

    def _create_road(self):
        """Builds the road network with two rows of spots and perimeter barriers."""
        network = RoadNetwork()

        # Pulling config values into local variables
        numberOfSpots = self.config["parking_spots"]
        spotLength = self.config["lot_length"]
        spotWidth = self.config["lot_width"]
        aisleWidth = self.config["aisle_width"]

        lineTypes = (LineType.CONTINUOUS, LineType.CONTINUOUS)

        # Creating two rows of parking spots that face inward toward the aisle
        for row in range(2):
            for spot in range(numberOfSpots):
                xPosition = spot * spotWidth

                if row == 0:
                    # Top row faces downward into the aisle
                    start = np.array([xPosition, 0])
                    end = np.array([xPosition, spotLength])
                else:
                    # Bottom row faces upward into the aisle
                    yOffset = spotLength + aisleWidth
                    start = np.array([xPosition, yOffset + spotLength])
                    end = np.array([xPosition, yOffset])

                network.add_lane(
                    str(row), str(spot),
                    StraightLane(start, end, width=spotWidth, line_types=lineTypes),
                )

        self.road = Road(
            network=network, np_random=self.np_random,
            record_history=self.config.get("show_trajectories", False),
        )

        # Placing barrier obstacles around the lot perimeter
        lotWidth = numberOfSpots * spotWidth
        lotHeight = 2 * spotLength + aisleWidth
        margin = 2
        spacing = 2

        for x in np.arange(-margin, lotWidth + margin, spacing):
            self.road.objects.append(Obstacle(self.road, [x, -margin]))
            self.road.objects.append(Obstacle(self.road, [x, lotHeight + margin]))
        for y in np.arange(-margin, lotHeight + margin, spacing):
            self.road.objects.append(Obstacle(self.road, [-margin, y]))
            self.road.objects.append(Obstacle(self.road, [lotWidth + margin, y]))

    def _create_vehicles(self):
        """Places the agent vehicle, goal landmark, and randomly positioned parked cars."""
        numberOfSpots = self.config["parking_spots"]
        spotWidth = self.config["lot_width"]
        spotLength = self.config["lot_length"]
        aisleWidth = self.config["aisle_width"]
        numberOfParkedCars = self.config.get("parked_vehicles", 4)

        # Spawning the agent in the centre of the driving aisle
        vehicleX = (numberOfSpots * spotWidth) / 2
        vehicleY = spotLength + (aisleWidth / 2)

        vehicle = self.action_type.vehicle_class(
            self.road, [vehicleX, vehicleY],
            heading=0, speed=0,
        )
        self.road.vehicles.append(vehicle)
        self.controlled_vehicles = [vehicle]

        # Picking a random spot for the goal
        goalRow = self.np_random.integers(0, 2)
        goalSpot = self.np_random.integers(0, numberOfSpots)

        goalX = goalSpot * spotWidth
        if goalRow == 0:
            goalY = spotLength / 2
        else:
            goalY = spotLength + aisleWidth + spotLength / 2

        goal = Landmark(self.road, [goalX, goalY], heading=0, speed=0)
        self.road.objects.append(goal)
        self.goal = goal
        vehicle.goal = goal

        # Filling random spots with parked cars, making sure we skip the goal spot
        allSpots = [(r, s) for r in range(2) for s in range(numberOfSpots)]
        availableSpots = [(r, s) for r, s in allSpots
                          if not (r == goalRow and s == goalSpot)]

        numberOfParkedCars = min(numberOfParkedCars, len(availableSpots))
        chosenIndices = self.np_random.choice(len(availableSpots), size=numberOfParkedCars, replace=False)

        for index in chosenIndices:
            row, spotIndex = availableSpots[int(index)]
            parkedX = spotIndex * spotWidth

            if row == 0:
                # Top row car faces into the spot
                parkedY = spotLength / 2
                parkedHeading = -np.pi / 2
            else:
                # Bottom row car faces into the spot
                parkedY = spotLength + aisleWidth + spotLength / 2
                parkedHeading = np.pi / 2

            parkedVehicle = Vehicle(self.road, [parkedX, parkedY], heading=parkedHeading, speed=0)
            self.road.vehicles.append(parkedVehicle)


# Testing the environment renders and runs properly
if __name__ == "__main__":
    env = SimpleParkingEnv(render_mode="human")
    observation, info = env.reset()
    print("Observation shape:",
          observation["observation"].shape if isinstance(observation, dict) else observation.shape)
    print("Sample observation:", observation)

    for step in range(200):
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            print(f"Episode ended at step {step} | reward: {reward:.2f}")
            observation, info = env.reset()

    env.close()

"""
ComplexParkingEnv — paste this into custom_parking.py below SimpleParkingEnv.
 
Same 3-sided layout but everything is tighter:
- Narrower spots so the car barely fits
- Smaller lot overall so there's less room to manoeuvre
- 7 parked cars instead of 4, so half the lot is full
"""

"""
ComplexParkingEnv — paste this into custom_parking.py below SimpleParkingEnv.

Tighter 3-sided lot layout with spots on the top, right, and bottom-left.
Has a grass island in the centre and 7 parked obstacle cars per episode.
"""


class ComplexParkingEnv(ParkingEnv):

    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        config.update({
            "spot_width": 4,
            "spot_length": 8,
            "top_row_spots": 11,
            "right_col_spots": 6,
            "lot_width": 50,
            "lot_height": 42,
            # Grass island sits in the bottom-left of the lot
            "island_x": 5,
            "island_y": 18,
            "island_w": 22,
            "island_h": 16,
            "vehicles_count": 10,
            "duration": 100,
            "controlled_vehicles": 1,
            "screen_width": 700,
            "screen_height": 700,
        })
        return config

    def _buildSpots(self):
        """
        Builds a list of all parking spots across the top row and right column.
        Each spot stores lane endpoints, a parking position, and a heading.
        """
        spotWidth = self.config["spot_width"]
        spotLength = self.config["spot_length"]
        lotWidth = self.config["lot_width"]
        allSpots = []

        # Top row — horizontal spots along the top, cars face downward
        topCount = self.config["top_row_spots"]
        topStartX = (lotWidth - topCount * spotWidth) / 2
        for i in range(topCount):
            xPosition = topStartX + i * spotWidth + spotWidth / 2
            allSpots.append({
                "id": ("top", i),
                "laneStart": np.array([xPosition, 0.0]),
                "laneEnd": np.array([xPosition, spotLength]),
                "parkPosition": [xPosition, spotLength / 2],
                "parkHeading": np.pi / 2,
            })

        # Right column — vertical spots on the right side, cars face left
        rightCount = self.config["right_col_spots"]
        rightStartY = spotLength + 1
        for i in range(rightCount):
            yPosition = rightStartY + i * spotWidth + spotWidth / 2
            allSpots.append({
                "id": ("right", i),
                "laneStart": np.array([lotWidth, yPosition]),
                "laneEnd": np.array([lotWidth - spotLength, yPosition]),
                "parkPosition": [lotWidth - spotLength / 2, yPosition],
                "parkHeading": np.pi,
            })

        return allSpots

    def _addBarriers(self):
        """Places obstacle objects around the lot boundary."""
        lotWidth = self.config["lot_width"]
        lotHeight = self.config["lot_height"]
        margin = 1
        spacing = 2

        for x in np.arange(-margin, lotWidth + margin + 1, spacing):
            self.road.objects.append(Obstacle(self.road, [x, -margin]))
            self.road.objects.append(Obstacle(self.road, [x, lotHeight + margin]))
        for y in np.arange(-margin, lotHeight + margin + 1, spacing):
            self.road.objects.append(Obstacle(self.road, [-margin, y]))
            self.road.objects.append(Obstacle(self.road, [lotWidth + margin, y]))

    def _addGrassIsland(self):
        """Fills the grass island area with packed obstacles."""
        islandX = self.config["island_x"]
        islandY = self.config["island_y"]
        islandWidth = self.config["island_w"]
        islandHeight = self.config["island_h"]

        for x in np.arange(islandX, islandX + islandWidth + 1, 2):
            for y in np.arange(islandY, islandY + islandHeight + 1, 2):
                self.road.objects.append(Obstacle(self.road, [x, y]))

    def _create_road(self):
        """Sets up the road network with spot lanes, barriers, and the grass island."""
        network = RoadNetwork()
        lineTypes = (LineType.CONTINUOUS, LineType.CONTINUOUS)

        # Creating lanes for each parking spot
        spotData = self._buildSpots()
        for spot in spotData:
            network.add_lane(
                spot["id"][0], str(spot["id"][1]),
                StraightLane(spot["laneStart"], spot["laneEnd"],
                             width=self.config["spot_width"], line_types=lineTypes),
            )

        self.road = Road(
            network=network, np_random=self.np_random,
            record_history=self.config.get("show_trajectories", False),
        )

        self._addBarriers()
        self._addGrassIsland()

        # Storing spot data so _create_vehicles can use it
        self._spotData = spotData

    def _create_vehicles(self):
        """Places the agent, a random goal, and 7 parked obstacle cars."""
        lotWidth = self.config["lot_width"]
        spotLength = self.config["spot_length"]
        islandY = self.config["island_y"]
        islandX = self.config["island_x"]
        islandWidth = self.config["island_w"]
        numberOfObstacles = self.config["vehicles_count"]
        spotData = self._spotData

        # Spawning the agent in the L-shaped driving area, between the top row
        # and the grass island. Need to make sure this is NOT inside the island.
        islandRightEdge = islandX + islandWidth
        rightColumnStart = lotWidth - spotLength
        vehicleX = (islandRightEdge + rightColumnStart) / 2  # Centre of the gap
        vehicleY = (spotLength + islandY) / 2                # Middle of horizontal aisle

        vehicle = self.action_type.vehicle_class(
            self.road, [vehicleX, vehicleY],
            heading=0, speed=0,
        )
        self.road.vehicles.append(vehicle)
        self.controlled_vehicles = [vehicle]

        # Shuffling spot indices so the goal and obstacles are random each episode
        spotIndices = list(range(len(spotData)))
        self.np_random.shuffle(spotIndices)

        # First index becomes the goal spot
        goalIndex = spotIndices.pop()
        goalSpot = spotData[goalIndex]

        goal = Landmark(
            self.road, goalSpot["parkPosition"],
            heading=goalSpot["parkHeading"], speed=0,
        )
        self.road.objects.append(goal)
        self.goal = goal
        vehicle.goal = goal

        # Filling remaining spots with parked cars
        numberToPlace = min(numberOfObstacles, len(spotIndices))
        for i in range(numberToPlace):
            currentSpot = spotData[spotIndices[i]]

            parkedVehicle = Vehicle(
                self.road, currentSpot["parkPosition"],
                heading=currentSpot["parkHeading"], speed=0,
            )
            parkedVehicle.act = lambda *a, **kw: None
            parkedVehicle.color = (50, 50, 200)
            self.road.vehicles.append(parkedVehicle)


# Testing the complex lot renders correctly
if __name__ == "__main__":
    env = ComplexParkingEnv(render_mode="human")
    observation, info = env.reset()
    print("Observation shape:",
          observation["observation"].shape if isinstance(observation, dict) else observation.shape)

    for step in range(300):
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            print(f"Done at step {step}, reward: {reward:.2f}")
            observation, info = env.reset()

    env.close()