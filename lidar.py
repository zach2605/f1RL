import gymnasium as gym
import numpy as np


class LidarWrapper(gym.ObservationWrapper):
    def __init__(self, env, num_rays=16, max_dist=60, fov_degrees=180):
        super().__init__(env)
        self.num_rays = num_rays
        self.max_dist = max_dist
        self.angles = np.linspace(-fov_degrees / 2, fov_degrees / 2, num_rays)
        self.observation_space = gym.spaces.Box(
            low=0, high=max_dist, shape=(num_rays + 1,), dtype=np.float32
        )

    def observation(self, obs):
        car_x, car_y = obs.shape[1] // 2, obs.shape[0] - 29
        readings = []
        for angle_deg in self.angles:
            angle_rad = np.radians(angle_deg)
            dx, dy = np.sin(angle_rad), -np.cos(angle_rad)
            dist = 0
            x, y = float(car_x), float(car_y)
            while dist < self.max_dist:
                x += dx
                y += dy
                dist += 1
                xi, yi = int(x), int(y)
                if xi < 0 or xi >= obs.shape[1] or yi < 0 or yi >= obs.shape[0]:
                    break
                pixel = obs[yi, xi]
                is_grass = pixel[1] > pixel[0] and pixel[1] > pixel[2]
                if is_grass:
                    break
            readings.append(dist)
        speed = self._get_speed()
        return np.array(readings + [speed], dtype=np.float32)

    def _get_speed(self):
        car = self.unwrapped.car
        vx, vy = car.hull.linearVelocity
        return float(np.sqrt(vx**2 + vy**2))