"""
custom_parking.py

Custom parking environment subclasses for the RL Parking project.
These extend highway-env's built-in ParkingEnv to create controlled
experimental layouts (simple and complex).

"""

import numpy as np
from highway_env.envs.parking_env import ParkingEnv
from highway_env.road.road import Road, RoadNetwork
from highway_env.road.lane import StraightLane, LineType
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import Landmark, Obstacle

# Change lot configuration for both simple and complex parking environments
class SimpleParkingEnv(ParkingEnv):
    """
    A simple, open parking lot with:
    - Wide driving aisles
    - No parked/obstacle vehicles
    - A single goal spot the agent must park in

    Inherits reward, termination, and observation logic from ParkingEnv.
    Only the physical layout (_create_road) and vehicle placement
    (_create_vehicles) are customised.
    """

    @classmethod
    def default_config(cls) -> dict:
        """
        Start from ParkingEnv's defaults, then override anything
        specific to the simple layout.
        """
        config = super().default_config()
        config.update(
            {
                # layout overrides
                "parking_spots": 10,       # total spots per row
                "lot_length": 8,           # length of each parking spot (metres)
                "lot_width": 4,            # width of each parking spot (metres)
                "aisle_width": 10,         # driving aisle width (wide for easy manoeuvring)
                "vehicles_count": 3,
                "parked_vehicles": 4,      # number of static parked cars per episode
                "duration": 100,           # max steps per episode
                "controlled_vehicles": 1,
                "screen_width": 700,
                "screen_height": 700,
            }
        )
        return config

    def _create_road(self):
        """
        Build the road network for the simple lot.
        Each parking spot is a short StraightLane perpendicular to the aisle.
        """
        net = RoadNetwork()

        # grabbing values from config settings
        spots = self.config["parking_spots"]
        length = self.config["lot_length"]    # length of each spot (y-direction)
        width = self.config["lot_width"]      # width of each spot (x-direction)
        aisle = self.config["aisle_width"]

        # Build parking spot lanes
        # Two rows of spots face inward toward a central driving aisle.
        # Top row - spots face downward (y = 0  → y = length)
        # Bottom row - spots face upward (y = length + aisle → y = length + aisle + length)

        lt = (LineType.CONTINUOUS, LineType.CONTINUOUS)  # solid lines on both sides

        for row in range(2):
            for spot in range(spots):
                x = spot * width  # horizontal position of this spot

                if row == 0:
                    # Top row: spot entrance faces the aisle (points downward)
                    start = np.array([x, 0])
                    end = np.array([x, length])
                else:
                    # Bottom row: spot entrance faces the aisle (points upward)
                    y_offset = length + aisle
                    start = np.array([x, y_offset + length])
                    end = np.array([x, y_offset])

                # Each spot is a lane: ("row", "spot_index", None)
                net.add_lane(
                    str(row),
                    str(spot),
                    StraightLane(
                        start, end,
                        width=width,
                        line_types=lt,
                    ),
                )

        self.road = Road( network=net, np_random=self.np_random,
                          record_history=self.config.get("show_trajectories", False),
        )

        # barriers around the lot
        lot_w = spots * width  # lot width (x)
        lot_h = 2 * length + aisle  # lot height (y)
        margin = 2  # padding outside the spots
        spacing = 2  # gap between barrier objects

        # Place Obstacle objects along each edge
        for x in np.arange(-margin, lot_w + margin, spacing):
            self.road.objects.append(Obstacle(self.road, [x, -margin]))  # top
            self.road.objects.append(Obstacle(self.road, [x, lot_h + margin]))  # bottom
        for y in np.arange(-margin, lot_h + margin, spacing):
            self.road.objects.append(Obstacle(self.road, [-margin, y]))  # left
            self.road.objects.append(Obstacle(self.road, [lot_w + margin, y]))  # right

    def _create_vehicles(self):
        """
        Place the agent vehicle, goal, and randomly positioned parked cars.
        """
        spots = self.config["parking_spots"]
        width = self.config["lot_width"]
        length = self.config["lot_length"]
        aisle = self.config["aisle_width"]
        n_parked = self.config.get("parked_vehicles", 4)

        # Spawn agent vehicle in the middle of the driving aisle, roughly centred
        vehicle_x = (spots * width) / 2
        vehicle_y = length + (aisle / 2)

        vehicle = self.action_type.vehicle_class(
            self.road,
            [vehicle_x, vehicle_y],
            heading=0,
            speed=0,
        )
        self.road.vehicles.append(vehicle)
        self.controlled_vehicles = [vehicle]

        # Goal: pick a random spot from one of the two rows
        goal_row = self.np_random.integers(0, 2)
        goal_spot = self.np_random.integers(0, spots)

        goal_x = goal_spot * width
        if goal_row == 0:
            goal_y = length / 2
        else:
            goal_y = length + aisle + length / 2

        goal = Landmark(self.road, [goal_x, goal_y], heading=0, speed=0)
        self.road.objects.append(goal)
        self.goal = goal
        vehicle.goal = goal

        # Parked vehicles: randomly fill spots, skipping the goal spot
        all_spots = [(r, s) for r in range(2) for s in range(spots)]
        available = [(r, s) for r, s in all_spots
                     if not (r == goal_row and s == goal_spot)]

        n_parked = min(n_parked, len(available))
        chosen_indices = self.np_random.choice(len(available), size=n_parked, replace=False)

        for idx in chosen_indices:
            r, s = available[int(idx)]
            px = s * width
            if r == 0:
                # Top row: vehicle faces downward (into spot, away from aisle)
                py = length / 2
                heading = -np.pi / 2
            else:
                # Bottom row: vehicle faces upward (into spot, away from aisle)
                py = length + aisle + length / 2
                heading = np.pi / 2

            parked = Vehicle(self.road, [px, py], heading=heading, speed=0)
            self.road.vehicles.append(parked)


# Test the environment is working correctly
if __name__ == "__main__":
    env = SimpleParkingEnv(render_mode="human")
    obs, info = env.reset()
    print("Observation shape:", obs["observation"].shape if isinstance(obs, dict) else obs.shape)
    print("Sample observation:", obs)

    for step in range(200):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            print(f"Episode ended at step {step} | reward: {reward:.2f}")
            obs, info = env.reset()

    env.close()

"""
ComplexParkingEnv — add this class to your existing custom_parking.py

A tighter parking lot with:
- Narrower driving aisle
- Static parked vehicles occupying some spots (obstacles)
- Perimeter barriers
"""


# TO BE DONE
class ComplexParkingEnv(ParkingEnv):
    pass