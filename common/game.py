import cv2
import numpy
import pymunk
from .utils import *
from pathlib import Path

class Game:

    def __init__(self, goal=False, side=1, min_distance=50, max_distance=700, obstacle_height=0):
        # CREATE SPACE
        space = pymunk.Space()
        space.gravity = 0, -981
        self.space = space
        self.width = 640
        self.height = 480
        self.pad = 20

        # CREATE ROBOT
        x = 1000 * numpy.random.rand() - 500
        y = 200
        self.torso = create_circle(space, (x, y), 20, 5, 1)
        self.thigh_l = create_segment(space, (x, y), (x - 50, y), 5, 5, 1)
        self.thigh_r = create_segment(space, (x, y), (x + 50, y), 5, 5, 1)
        self.shin_l = create_segment(space, (x - 50, y), (x - 50, y - 50), 5, 5, 1)
        self.shin_r = create_segment(space, (x + 50, y), (x + 50, y - 50), 5, 5, 1)
        self.hip_l = create_controlled_join(space, self.torso.body, self.thigh_l.body, (x, y), (-45, 45))
        self.hip_r = create_controlled_join(space, self.torso.body, self.thigh_r.body, (x, y), (-45, 45))
        self.knee_l = create_controlled_join(space, self.thigh_l.body, self.shin_l.body, (x - 50, y), (-45, 90))
        self.knee_r = create_controlled_join(space, self.thigh_r.body, self.shin_r.body, (x + 50, y), (-90, 45))

        floor_body = pymunk.Body(body_type=pymunk.Body.STATIC)
        space.add(floor_body)
        self.floors = [create_poly(space, floor_body, ((-10_000, 19), (10_000, 19), (10_000, -100), (-10_000, -100)), 2)]
        if goal == False:
            self.target_position = None
        else:
            distance = min_distance + (max_distance - min_distance) * numpy.random.rand()
            self.target_position = x + distance * side

            heights = numpy.random.rand(20) * obstacle_height
            heights[0] = 0
            heights[-1] = 0
            left = self.target_position - 500
            right = self.target_position + 500
            for i in range(heights.shape[0]-1):
                y1, y2 = heights[i], heights[i+1]
                x1 = left + (right - left) * i / float(heights.shape[0] - 1)
                x2 = left + (right - left) * (i + 1) / float(heights.shape[0] - 1)
                self.floors.append(create_poly(space, floor_body, [(x1, y1), (x2, y2), (x2, -100), (x1, -100)], 2))

        # Find the directory containing this specific script
        module_dir = Path(__file__).parent
        file_path = module_dir / "background.png"
        self.background = cv2.resize(cv2.imread(file_path), (self.width, self.height))
        self.background = numpy.concatenate((self.background, self.background), 1)
        self.camera_position = [x, 0]

        self.calculate_grounding()
        self.counter = 0
        
        self.action_count = 4
        self.action_scale = 0.1
        self.state_count = len(self.get_state())

    def update(self, actions=[0.0, 0.0, 0.0, 0.0], dt=0.033):
        self.hip_l.update_joint(actions[0])
        self.hip_r.update_joint(actions[1])
        self.knee_l.update_joint(actions[2])
        self.knee_r.update_joint(actions[3])
        self.camera_position[0] = 0.9 * self.camera_position[0] + 0.1 * self.torso.body.position.x
        self.space.step(dt)
        self.calculate_grounding()
        self.counter += 1
        return self.get_state(), self.get_reward()

    def get_reward_angle(self, reward, body, scale, capped=False):
        delta_angle = normalize(0 - body.angle)
        if abs(delta_angle) > 5 * DEG_2_RAD or capped == False:
            return reward + body.angular_velocity * numpy.sign(delta_angle) * scale, False
        return reward + 10, True

    def get_reward(self, position_scale=0.01, angle_scale=0.1):
        reward_position = self.torso.body.velocity.x * position_scale
        if self.target_position is None:
            reward = reward_position
            reward += self.get_reward_angle(self.torso.body, angle_scale)
        else:
            delta_position = self.target_position - self.torso.body.position.x
            if abs(delta_position) > 10:
                reward = reward_position * numpy.sign(delta_position)
                reward = self.get_reward_angle(reward, self.thigh_l.body, angle_scale, False)[0]
                reward = self.get_reward_angle(reward, self.thigh_r.body, angle_scale, False)[0]
                reward = self.get_reward_angle(reward, self.shin_l.body, angle_scale, False)[0]
                reward = self.get_reward_angle(reward, self.shin_r.body, angle_scale, False)[0]
                reward = self.get_reward_angle(reward, self.torso.body, angle_scale, False)[0]
                reward -= self.counter * 0.01
            else:
                reward = 10
                reward, a = self.get_reward_angle(reward, self.thigh_l.body, angle_scale * 10)
                reward, b = self.get_reward_angle(reward, self.thigh_r.body, angle_scale * 10)
                reward, c = self.get_reward_angle(reward, self.shin_l.body, angle_scale * 10)
                reward, d = self.get_reward_angle(reward, self.shin_r.body, angle_scale * 10)
                reward, _ = self.get_reward_angle(reward, self.torso.body, angle_scale * 10, a * b * c * d)
        return reward

    def calculate_grounding(self):
        toe_l = self.shin_l.b.rotated(self.shin_l.body.angle) + self.shin_l.body.position
        toe_r = self.shin_r.b.rotated(self.shin_r.body.angle) + self.shin_r.body.position
        self.grounded_l = len(self.space.point_query(toe_l, self.shin_l.radius+2, shape_filter=self.shin_l.filter)) > 0
        self.grounded_r = len(self.space.point_query(toe_r, self.shin_r.radius+2, shape_filter=self.shin_r.filter)) > 0

    def get_state(self, scale=0.01):
        state = []
        if self.target_position is not None:
            distance = self.target_position-self.torso.body.position.x
            state.append(numpy.clip(distance, -400, 400) / 400)
        return [
            *state,
            1 if self.grounded_l else -1,
            1 if self.grounded_r else -1,
            (self.thigh_r.body.position.x-self.torso.body.position.x) * scale,
            (self.thigh_r.body.position.y-self.torso.body.position.y) * scale,
            (self.thigh_l.body.position.x-self.torso.body.position.x) * scale,
            (self.thigh_l.body.position.y-self.torso.body.position.y) * scale,
            (self.shin_r.body.position.x-self.torso.body.position.x) * scale,
            (self.shin_r.body.position.y-self.torso.body.position.y) * scale,
            (self.shin_l.body.position.x-self.torso.body.position.x) * scale,
            (self.shin_l.body.position.y-self.torso.body.position.y) * scale,
            self.torso.body.velocity.x * scale,
            self.torso.body.velocity.y * scale,
            self.thigh_r.body.velocity.x * scale,
            self.thigh_r.body.velocity.y * scale,
            self.thigh_l.body.velocity.x * scale,
            self.thigh_l.body.velocity.y * scale,
            self.shin_r.body.velocity.x * scale,
            self.shin_r.body.velocity.y * scale,
            self.shin_l.body.velocity.x * scale,
            self.shin_l.body.velocity.y * scale,
            self.torso.body.angular_velocity / TWO_PI,
            self.thigh_r.body.angular_velocity / TWO_PI,
            self.thigh_l.body.angular_velocity / TWO_PI,
            self.shin_r.body.angular_velocity / TWO_PI,
            self.shin_l.body.angular_velocity / TWO_PI,
            *encode(self.torso.body.angle),
            *encode(self.thigh_r.body.angle),
            *encode(self.thigh_l.body.angle),
            *encode(self.shin_r.body.angle),
            *encode(self.shin_l.body.angle),
            *encode(self.thigh_r.body.angle-self.torso.body.angle),
            *encode(self.thigh_l.body.angle-self.torso.body.angle),
            *encode(self.shin_r.body.angle-self.thigh_r.body.angle),
            *encode(self.shin_l.body.angle-self.thigh_l.body.angle)]

    def render(self, debug=False):
        offset = self.width / 2 - self.camera_position[0], self.camera_position[1]
        start = int(self.camera_position[0]) % self.width
        frame = numpy.copy(numpy.flip(self.background[:, start:start+self.width], 0))

        # DRAW TARGET POSITION
        if self.target_position is not None:
            a = numpy.clip(int(offset[0]+self.target_position-20), 0, self.width)
            b = numpy.clip(int(offset[0]+self.target_position+20), 0, self.width)
            frame[:, a:b] = (64 + 0.75 * frame[:, a:b]).astype(numpy.uint8)

        # DRAW ROBOT
        ax, ay = self.torso.body.position
        bx = ax + 20 * numpy.cos(self.torso.body.angle + numpy.pi / 2)
        by = ay + 20 * numpy.sin(self.torso.body.angle + numpy.pi / 2)
        frame = render_segment(frame, self.thigh_l, (0, 128, 255), offset)
        frame = render_segment(frame, self.shin_l, (0, 128, 255), offset) 
        frame = render_segment(frame, self.thigh_r, (0, 255, 128), offset)   
        frame = render_segment(frame, self.shin_r, (0, 255, 128), offset)       
        frame = render_circle(frame, self.torso, (255, 0, 0), offset)
        frame = cv2.line(
            img=frame, 
            pt1=(int(offset[0] + ax), int(offset[1] + ay)), 
            pt2=(int(offset[0] + bx), int(offset[1] + by)), 
            color=WHITE, 
            thickness=2)

        for floor in self.floors:
            frame = render_poly(frame, floor, (51, 74, 144), offset)

        # DRAW INFO
        frame = numpy.ascontiguousarray(numpy.flip(frame, 0))
        frame[15:325, 15:300] //= 2
        frame = cv2.putText(frame, f"Reward: {self.get_reward():.2f}", (22, 50), FONT, 1, WHITE, 1)
        frame = cv2.putText(frame, f"Height: {self.torso.body.position.y:.1f}", (22, 93), FONT, 1, WHITE, 1)
        if debug:
            thigh_l = self.thigh_l.body.angle * RAD_2_DEG
            thigh_r = self.thigh_r.body.angle * RAD_2_DEG
            shin_l = self.shin_l.body.angle * RAD_2_DEG
            shin_r = self.shin_r.body.angle * RAD_2_DEG
            body = self.torso.body.angle * RAD_2_DEG
            frame = cv2.putText(frame, f"Thigh L: {thigh_l:.1f}", (25, 130), FONT, 0.6, WHITE, 1)
            frame = cv2.putText(frame, f"Thigh R: {thigh_r:.1f}", (25, 160), FONT, 0.6, WHITE, 1)
            frame = cv2.putText(frame, f"Shin L: {shin_l:.1f}", (25, 190), FONT, 0.6, WHITE, 1)
            frame = cv2.putText(frame, f"Shin R: {shin_r:.1f}", (25, 220), FONT, 0.6, WHITE, 1)
            frame = cv2.putText(frame, f"Body: {body:.1f}", (25, 250), FONT, 0.6, WHITE, 1)
            frame = cv2.putText(frame, f"Grounding L: {self.grounded_l}", (25, 280), FONT, 0.6, WHITE, 1)
            frame = cv2.putText(frame, f"Grounding R: {self.grounded_r}", (25, 310), FONT, 0.6, WHITE, 1)

        return frame

if __name__ == "__main__":
    game = Game(True)
    key = None
    while True:
        action = (2 * numpy.random.rand(game.action_count) - 1) * game.action_scale 
        game.update(action)
        frame = game.render(debug=True)
        cv2.imshow("frame", frame)
        key = cv2.waitKey(33)
