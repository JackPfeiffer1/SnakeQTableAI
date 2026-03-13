import pygame
import random

CELL_SIZE = 25
GRID_WIDTH = 24
GRID_HEIGHT = 24

WIDTH = GRID_WIDTH * CELL_SIZE
HEIGHT = GRID_HEIGHT * CELL_SIZE

UP = (0, -1)
DOWN = (0, 1)
LEFT = (-1, 0)
RIGHT = (1, 0)

DIRECTION = [RIGHT, DOWN, LEFT, UP]

class SnakeGame:
    def __init__(self, render=True):
        self.render_enabled = render
        
    def reset(self):
        self.direction = RIGHT
        self.steps = 0
        self.snake = [
        (12,12),
        (11,12),
        (10,12) ]
        
        self.score = 0 
        self.food = self.spawnFood()
        return None
        
    def spawnFood(self):
        while True:
            loc = random.randint(0,GRID_WIDTH-1), random.randint(0,GRID_HEIGHT-1)
            if loc not in self.snake:
                return loc
            
    def move(self, action):
        if action == 1:
            self.direction = DIRECTION[(DIRECTION.index(self.direction) - 1) % 4]
        elif action == 2:
            self.direction = DIRECTION[(DIRECTION.index(self.direction) + 1) % 4]
        head_x, head_y = self.snake[0]
        dx, dy = self.direction
        self.snake.insert(0, (dx + head_x, dy + head_y))
        if (dx + head_x, dy + head_y) == self.food:
            self.score += 1
            self.food = self.spawnFood()
            return True
        else:
            self.snake.pop()
            return False
            
    def isDead(self):
        
        if self.snake[0][0] < 0 or self.snake[0][0] >= GRID_WIDTH  or \
            self.snake[0][1] < 0 or self.snake[0][1] >= GRID_HEIGHT:
                return True
        if self.snake[0] in self.snake[1:]:
            return True
        return False
        
    def step(self, action):
        self.steps += 1
        eaten = self.move(action)
        dead = self.isDead()
    
        if eaten:
            reward = 10
        elif dead:
            reward = -10
        else:
            reward = -0.05 
        return self.getState(), reward, dead

    def render(self, screen):
        if self.render_enabled:
            screen.fill((0,0,0))
            for i in range(GRID_WIDTH):
                for j in range(GRID_HEIGHT):
                    pygame.draw.rect(screen, (100,100,100), ((CELL_SIZE*i, CELL_SIZE*j), (CELL_SIZE, CELL_SIZE)), 2)
            for x,y in self.snake:
                pygame.draw.rect(screen, (0,255,0), ((CELL_SIZE*x, CELL_SIZE*y), (CELL_SIZE, CELL_SIZE)))
            food_x, food_y = self.food
            pygame.draw.rect(screen, (255,0,0), ((CELL_SIZE*food_x, CELL_SIZE*food_y), (CELL_SIZE, CELL_SIZE)))
            
    def isDanger(self, direction):
        head_x, head_y = self.snake[0]
        dx, dy = direction
        next_pos = (head_x + dx, head_y + dy)
        if next_pos[0] < 0 or next_pos[0] >= GRID_WIDTH or \
            next_pos[1] < 0 or next_pos[1] >= GRID_HEIGHT:
                return True
        if next_pos in self.snake:
            return True
        return False
    
    def getState(self):
        danger_straight = int(self.isDanger(self.direction))
        danger_left = int(self.isDanger(DIRECTION[(DIRECTION.index(self.direction) - 1) % 4]))
        danger_right = int(self.isDanger(DIRECTION[(DIRECTION.index(self.direction) + 1) % 4]))
        food_left = int(self.food[0] < self.snake[0][0])
        food_right = int(self.food[0] > self.snake[0][0])
        food_up = int(self.food[1] < self.snake[0][1])
        food_down = int(self.food[1] > self.snake[0][1])
        direction_up = int(self.direction == UP)
        direction_down = int(self.direction == DOWN)
        direction_left = int(self.direction == LEFT)
        direction_right = int(self.direction == RIGHT)
        return (danger_straight, danger_left, danger_right,food_left,food_right,food_up, food_down, direction_up, direction_down, direction_left, direction_right)
    
    
class QLearningAgent:

    def __init__(self):
        self.q = {} 
        self.alpha = 0.1   # learning rate
        self.gamma = 0.9     # future reward importance
        self.epsilon = 1.0    # exploration probability
    
    def ensureStateExists(self, state):
        if state not in self.q:
            self.q[state] = [0, 0, 0]  # Q-values for actions [straight, left, right]
    def chooseAction(self, state):
        self.ensureStateExists(state)
        if random.random() < self.epsilon:
            return random.randint(0,2)
        return self.q[state].index(max(self.q[state]))
    def learn(self, state, action, reward, new_state):
        self.ensureStateExists(state)
        self.ensureStateExists(new_state)
        old_value = self.q[state][action]
        future = max(self.q[new_state])   
        new_value = old_value + self.alpha * (reward + self.gamma * future - old_value)
        self.q[state][action] = new_value
        
        if self.epsilon > 0.01:
            self.epsilon *= 0.99999
        
game = SnakeGame(render=False)
screen = pygame.display.set_mode((CELL_SIZE * GRID_WIDTH, CELL_SIZE * GRID_HEIGHT))
clock = pygame.time.Clock()
running = True

agent = QLearningAgent()
total_episodes = 0
highscore = 0

while running:
    # TRAINING PHASE (10k games)
    game.render_enabled = False  # turn off rendering for speed

    for episode in range(10000):
        state = game.reset()
        done = False
        steps = 0

        while not done:
            if game.score > highscore:
                highscore = game.score
            action = agent.chooseAction(state)
            new_state, reward, done = game.step(action)
            agent.learn(state, action, reward, new_state)
            state = new_state
            steps += 1
             
    total_episodes += 10000

    #single visible game
    game.render_enabled = True
    state = game.reset()
    done = False
    

    # temporarily disable exploration showing best behavior
    old_epsilon = agent.epsilon
    agent.epsilon = 0

    while not done and running: # run demo
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
        action = agent.chooseAction(state)
        new_state, reward, done = game.step(action)
        agent.learn(state, action, reward, new_state)
        state = new_state
        
        # rendering
        game.render(screen)
        pygame.display.flip()
        clock.tick(60)

        pygame.display.set_caption(
            f"FPS: {clock.get_fps():.0f} - Total Episodes: {total_episodes} - "
            f"Score: {game.score} - Highscore: {highscore} - Epsilon: {agent.epsilon:.3f}"
        )

    # restore epsilon after demo
    agent.epsilon = old_epsilon

pygame.quit()