import cv2
from common.game import Game
from common.memory import Memory
from td3.agent import Agent

if __name__ == "__main__":
    GOAL = True
    FPS = 30
    MIN_DISTANCE = 1000
    MAX_DISTANCE = 1000
    OBSTACLE_HEIGHT = 0
    LOAD_PATH = "td3/model.pth"

    side = 1
    game = Game(GOAL, side, MIN_DISTANCE, MAX_DISTANCE, OBSTACLE_HEIGHT)
    state = game.get_state()
    agent = Agent(game.state_count, game.action_count, game.action_scale, Memory())
    agent.load(LOAD_PATH)
    step = 0

    while True:
        action = agent.act(state, True)
        state, _ = game.update(action, 1/FPS)
        frame = game.render(True)
        cv2.imshow("Game", frame)
        cv2.waitKey(int(1000/FPS))

        step += 1
        if step >= FPS * 15:
            step = 0
            side *= -1
            game = Game(GOAL, side, MIN_DISTANCE, MAX_DISTANCE, OBSTACLE_HEIGHT)
