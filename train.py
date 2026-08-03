import cv2
import tqdm
import numpy
from common.game import Game
from common.memory import Memory
from td3.agent import Agent

if __name__ == "__main__":
    GOAL = True
    TOTAL_STEPS = 100_000
    START_STEP = 1000
    BATCH_SIZE = 256
    TIME_PER_EPISODE = 15
    FPS = 30
    PREVIEW_INTERVAL = 5
    OBSTACLE_HEIGHT = 0
    LOAD_PATH = None
    SAVE_PATH = "td3/model.pth"

    side = 1
    side_val = 1
    game = Game(GOAL, side, obstacle_height=OBSTACLE_HEIGHT)
    state = game.get_state()
    episode_reward = 0
    episode = 1
    time_step = 0

    agent = Agent(
        game.state_count, 
        game.action_count, 
        game.action_scale, 
        Memory(),
        batch_size=BATCH_SIZE)
    if LOAD_PATH is not None:
        agent.load(LOAD_PATH)

    pbar = tqdm.tqdm(total=TOTAL_STEPS)

    for step in range(1, TOTAL_STEPS+1):
        pbar.set_description_str(f"Episode {episode}")
        pbar.set_postfix(reward=episode_reward)
        pbar.update(1)

        if step < START_STEP:
            action = (2 * numpy.random.rand(game.action_count) - 1) * game.action_scale
        else:
            action = agent.act(state, False)
        next_state, reward = game.update(action, 1.0 / FPS)
        agent.memory.add(state, action, reward, next_state, 0)
        state = next_state
        episode_reward += reward
        
        if len(agent.memory) > BATCH_SIZE:
            agent.learn()

        time_step += 1
        if time_step >= TIME_PER_EPISODE * FPS:
            side *= -1
            game = Game(GOAL, side, obstacle_height=OBSTACLE_HEIGHT)
            state = game.get_state()
            episode_reward = 0
            episode += 1
            time_step = 0

            print()

            if episode % PREVIEW_INTERVAL == 0:
                side_val *= -1
                game_val = Game(GOAL, side_val, obstacle_height=OBSTACLE_HEIGHT)
                state_val = game_val.get_state()
                for i in range(FPS * TIME_PER_EPISODE):
                    action_val = agent.act(state_val, True)
                    state_val, _ = game_val.update(action_val, 1.0 / FPS)
                    cv2.imshow("Game", game_val.render(True))
                    cv2.waitKey(int(1000.0 / FPS))

            agent.save(SAVE_PATH)