import random
import time
from typing import Dict
import numpy as np
import pygame
from utility import play_q_table
from cat_env import make_env

# No extra imports needed!

def train_bot(cat_name, render: int = -1):
    env = make_env(cat_type=cat_name)
    
    # Initialize Q-table with all possible states (0-9999)
    q_table: Dict[int, np.ndarray] = {
        state: np.zeros(env.action_space.n) for state in range(10000)
    }

    # Training hyperparameters
    episodes = 5000 
    
    #############################################################################
    # TODO: YOU MAY DECLARE OTHER VARIABLES AND PERFORM INITIALIZATIONS HERE.   #
    #############################################################################
    
    # Basic Q-learning parameters
    alpha = 0.1          # learning rate
    gamma = 0.95         # discount factor (cares about future rewards)
    
    # Exploration parameters
    epsilon = 1.0        # start by exploring 100% of the time
    epsilon_decay = 0.999 
    min_epsilon = 0.05   # never stop exploring completely
    
    # Failsafe to prevent the bot from getting stuck in infinite loops early on
    max_steps = 100      
    
    #############################################################################
    # END OF YOUR CODE. DO NOT MODIFY ANYTHING BEYOND THIS LINE.                #
    #############################################################################
    
    for ep in range(1, episodes + 1):
        ##############################################################################
        # TODO: IMPLEMENT THE Q-LEARNING TRAINING LOOP HERE.                         #
        ##############################################################################
        
        # 1. Reset the environment
        state, _ = env.reset()
        done = False
        steps = 0
        
        while not done and steps < max_steps:
            # 2. Decide action (Explore vs Exploit)
            if random.random() < epsilon:
                action = env.action_space.sample() # pick a random move
            else:
                action = int(np.argmax(q_table[state])) # pick the best move we know
                
            # 3. Take the action
            next_state, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 4. Compute reward manually
            # Decode the state integer (e.g., 2305 -> agent row 2, col 3, cat row 0, col 5)
            agent_r = state // 1000
            agent_c = (state // 100) % 10
            cat_r = (state // 10) % 10
            cat_c = state % 10
            
            next_agent_r = next_state // 1000
            next_agent_c = (next_state // 100) % 10
            next_cat_r = (next_state // 10) % 10
            next_cat_c = next_state % 10
            
            # Calculate Manhattan distance (how many tiles away)
            old_dist = abs(agent_r - cat_r) + abs(agent_c - cat_c)
            new_dist = abs(next_agent_r - next_cat_r) + abs(next_agent_c - next_cat_c)
            
            # Custom Reward System
            if done:
                reward = 100  # huge reward for catching it
            elif new_dist < old_dist:
                reward = 2    # small reward for getting closer
            elif new_dist > old_dist:
                reward = -2   # penalty for moving further away
            else:
                reward = -1   # standard step penalty to encourage speed
                
            # 5. Update Q-table (Bellman equation)
            best_next_action = int(np.argmax(q_table[next_state]))
            
            if done:
                td_target = reward # no future rewards if game is over
            else:
                td_target = reward + gamma * q_table[next_state][best_next_action]
                
            td_error = td_target - q_table[state][action]
            q_table[state][action] = q_table[state][action] + alpha * td_error
            
            # Move to the next state for the loop
            state = next_state
            steps += 1
            
        # Decrease exploration rate after each episode
        if epsilon > min_epsilon:
            epsilon = epsilon * epsilon_decay
            
        #############################################################################
        # END OF YOUR CODE. DO NOT MODIFY ANYTHING BEYOND THIS LINE.                #
        #############################################################################

        # If rendering is enabled, play an episode every 'render' episodes
        if render != -1 and (ep == 1 or ep % render == 0):
            viz_env = make_env(cat_type=cat_name)
            play_q_table(viz_env, q_table, max_steps=100, move_delay=0.02, window_title=f"{cat_name}: Training Episode {ep}/{episodes}")
            print('episode', ep)

    return q_table
