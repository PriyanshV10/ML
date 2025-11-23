import numpy as np
import random
class GridWorld:
    def __init__(self, size=5):
        self.size = size
        self.start = (0, 0)
        self.goal = (4, 4)
        self.penalties = [(1, 3), (2, 2), (3, 1)]

        self.state = self.start

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        y, x = self.state

        if action == 0:
            y = max(y - 1, 0)
        elif action == 1:
            y = min(y + 1, self.size - 1)
        elif action == 2:
            x = max(x - 1, 0)
        elif action == 3:
            x = min(x + 1, self.size - 1)

        new_state = (y, x)

        if new_state == self.goal:
            reward = 10
        elif new_state in self.penalties:
            reward = -10
        else:
            reward = -1

        self.state = new_state
        done = new_state == self.goal

        return new_state, reward, done

env = GridWorld()

q_table = np.zeros((env.size, env.size, 4))
episodes = 1000

alpha = 0.1
gamma = 0.9
epsilon = 1.0
decay = 0.995

for episode in range(episodes):
    state = env.reset()

    for _ in range(100):
        y, x = state

        if random.random() < epsilon:
            action = random.randint(0, 3)
        else:
            action = np.argmax(q_table[y][x])

        new_state, reward, done = env.step(action)
        ny, nx = new_state

        best_next = np.max(q_table[ny][nx])
        q_table[y][x][action] += alpha * (reward + gamma * best_next - q_table[y][x][action])

        state = new_state

        if done:
            break

    epsilon *= decay

print("Training finished!")


state = env.reset()
path = [state]

for _ in range(20):
    y, x = state
    action = np.argmax(q_table[y][x])
    state, _, done = env.step(action)
    path.append(state)
    if done:
        break

print("Optimal path found:", path)
