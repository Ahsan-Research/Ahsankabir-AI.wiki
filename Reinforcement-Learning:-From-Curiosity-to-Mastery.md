# Reinforcement Learning: From Curiosity to Mastery
## A Complete Beginner's Guide

*Table of Contents*
- [Part I: The Foundation - Thinking Like an Agent](#part-i-the-foundation---thinking-like-an-agent)
  - [Chapter 1: The Game of Learning: An Introduction](#chapter-1-the-game-of-learning-an-introduction)
  - [Chapter 2: The Blueprint - Markov Decision Processes Demystified](#chapter-2-the-blueprint---markov-decision-processes-demystified)
  - [Chapter 3: The Dream of Perfection - What is Optimal?](#chapter-3-the-dream-of-perfection---what-is-optimal)
- [Part II: Classical Methods - Learning by Interaction](#part-ii-classical-methods---learning-by-interaction)
  - [Chapter 4: Dynamic Programming: Planning with a Model](#chapter-4-dynamic-programming-planning-with-a-model)
  - [Chapter 5: Monte Carlo Methods: Learning from Experience](#chapter-5-monte-carlo-methods-learning-from-experience)
  - [Chapter 6: Temporal-Difference Learning: The RL Breakthrough](#chapter-6-temporal-difference-learning-the-rl-breakthrough)
- [Part III: Scaling Up - The Deep Learning Revolution](#part-iii-scaling-up---the-deep-learning-revolution)
  - [Chapter 7: Function Approximation: Handling Complex Worlds](#chapter-7-function-approximation-handling-complex-worlds)
  - [Chapter 8: Deep Q-Networks (DQN): A Star is Born](#chapter-8-deep-q-networks-dqn-a-star-is-born)
  - [Chapter 9: Policy Gradients: Direct Action Optimization](#chapter-9-policy-gradients-direct-action-optimization)
- [Part IV: Advanced Strategies & The Real World](#part-iv-advanced-strategies--the-real-world)
  - [Chapter 10: The Frontier & Putting It All Together](#chapter-10-the-frontier--putting-it-all-together)
- [Appendices](#appendices)
  - [Appendix A: Math Refresher](#appendix-a-math-refresher)
  - [Appendix B: Python & NumPy Crash Course](#appendix-b-python--numpy-crash-course)
  - [Appendix C: Guide to RL Libraries](#appendix-c-guide-to-rl-libraries)

---

# Part I: The Foundation - Thinking Like an Agent

## Chapter 1: The Game of Learning: An Introduction

### 1.1 The Three Paradigms of Machine Learning

| Learning Type | Analogy | Real-World Example | Key Characteristic |
|--------------|---------|-------------------|-------------------|
| **Supervised Learning** | Recipe follower with labeled ingredients | Spam filter | Needs correct answers |
| **Unsupervised Learning** | Ingredient explorer finding patterns | Customer segmentation | Discovers structure |
| **Reinforcement Learning** | Experimental chef tasting dishes | Game-playing AI | Learns from trial and error |

### 1.2 The Core Cast of Characters

**The Treasure Hunt Game Analogy:**

```python
import numpy as np

class TreasureHunt:
    """Simple RL environment demonstrating core concepts"""
    
    def __init__(self):
        # Agent: The treasure hunter (you!)
        self.agent_position = "start_camp"
        
        # Environment: The world map
        self.map = {
            "start_camp": {"north": "dark_forest", "east": "river"},
            "dark_forest": {"south": "start_camp", "east": "mysterious_cave"},
            "river": {"west": "start_camp", "north": "waterfall"},
            "mysterious_cave": {"west": "dark_forest", "down": "treasure_room"},
            "waterfall": {"south": "river", "behind": "hidden_grove"},
            "hidden_grove": {"enter": "ancient_temple"},
            "treasure_room": {},  # Terminal state
            "ancient_temple": {}   # Terminal state
        }
        
        # Rewards: Feedback signals
        self.rewards = {
            "start_camp": 0,
            "dark_forest": -1,      # Spooky, lose energy
            "river": -1,            # Crossing costs energy
            "mysterious_cave": -2,  # Dark and dangerous
            "waterfall": 0,
            "hidden_grove": 5,      # Beautiful discovery
            "treasure_room": 100,   # JACKPOT!
            "ancient_temple": 50    # Great discovery
        }
        
        # Actions available at each state
        self.available_actions = {
            "start_camp": ["north", "east"],
            "dark_forest": ["south", "east"],
            "river": ["west", "north"],
            "mysterious_cave": ["west", "down"],
            "waterfall": ["south", "behind"],
            "hidden_grove": ["enter"],
            "treasure_room": [],
            "ancient_temple": []
        }
    
    def step(self, action):
        """Take an action, return new state and reward"""
        current_state = self.agent_position
        
        if action not in self.available_actions[current_state]:
            print(f"Invalid action '{action}' from state '{current_state}'!")
            return current_state, -10, False  # Penalty for invalid action
        
        # Determine next state with some randomness (real environments are stochastic!)
        if np.random.random() < 0.1:  # 10% chance of getting lost
            possible_states = list(self.available_actions.keys())
            next_state = np.random.choice(possible_states)
            print("Oops! You got lost and ended up somewhere unexpected!")
        else:
            # Normal transition
            next_state = self.map[current_state][action]
        
        self.agent_position = next_state
        reward = self.rewards[next_state]
        
        # Check if terminal state
        done = (next_state in ["treasure_room", "ancient_temple"])
        
        return next_state, reward, done
    
    def reset(self):
        """Reset the game"""
        self.agent_position = "start_camp"
        return self.agent_position
```

### 1.3 The Fundamental Dilemma: Exploration vs. Exploitation

**The Multi-Armed Bandit Problem:**

```python
import numpy as np
import matplotlib.pyplot as plt

class MultiArmedBandit:
    """Simple exploration-exploitation problem"""
    
    def __init__(self, n_arms=3):
        # Each arm has a true reward probability (unknown to agent)
        self.true_probs = np.random.random(n_arms)
        print(f"True probabilities (secret!): {self.true_probs}")
        
        # Agent's estimates
        self.estimates = np.zeros(n_arms)
        self.counts = np.zeros(n_arms)
        
    def pull_arm(self, arm):
        """Pull an arm, return reward (0 or 1)"""
        reward = 1 if np.random.random() < self.true_probs[arm] else 0
        return reward
    
    def update_estimate(self, arm, reward):
        """Update estimate using sample average"""
        self.counts[arm] += 1
        n = self.counts[arm]
        self.estimates[arm] = ((n-1) * self.estimates[arm] + reward) / n
    
    def epsilon_greedy(self, epsilon=0.1):
        """Epsilon-greedy action selection"""
        if np.random.random() < epsilon:
            # Explore: random arm
            return np.random.randint(len(self.true_probs))
        else:
            # Exploit: best estimated arm
            return np.argmax(self.estimates)

def run_bandit_experiment():
    """Run a bandit experiment"""
    bandit = MultiArmedBandit(n_arms=5)
    total_reward = 0
    rewards_history = []
    
    for t in range(1000):
        # Use epsilon-greedy strategy
        epsilon = max(0.01, 1.0 / (t/100 + 1))  # Decreasing epsilon
        action = bandit.epsilon_greedy(epsilon)
        
        # Get reward and update
        reward = bandit.pull_arm(action)
        bandit.update_estimate(action, reward)
        
        total_reward += reward
        rewards_history.append(reward)
    
    # Plot results
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    cumulative_rewards = np.cumsum(rewards_history)
    plt.plot(cumulative_rewards)
    plt.xlabel('Steps')
    plt.ylabel('Cumulative Reward')
    plt.title('Cumulative Rewards Over Time')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.bar(range(len(bandit.estimates)), bandit.estimates)
    plt.xlabel('Arm')
    plt.ylabel('Estimated Value')
    plt.title('Final Arm Estimates')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return total_reward, bandit.estimates
```

### 1.4 RL in the Real World

| Domain | Application | Key RL Component |
|--------|------------|-----------------|
| **Healthcare** | Personalized treatment plans | Reward = Patient health improvement |
| **Finance** | Algorithmic trading | Action = Buy/Sell/Hold decisions |
| **Robotics** | Robot manipulation | State = Sensor readings |
| **Games** | AlphaGo, Dota 2 | Policy = Game strategy |
| **Autonomous Vehicles** | Self-driving cars | Transition = Road dynamics |

### 1.5 Your First Complete RL Project

```python
class GridWorld:
    """A simple grid world environment for beginners"""
    
    def __init__(self, size=5):
        self.size = size
        self.state = (0, 0)  # Start at top-left
        self.goal = (size-1, size-1)  # Goal at bottom-right
        
        # Define obstacles (walls)
        self.obstacles = [(1, 1), (2, 2), (3, 1)]
        
        # Define rewards
        self.rewards = {
            self.goal: 10,  # Goal reward
            (2, 3): -5,     # Trap
            (1, 3): 2,      # Small positive reward
        }
        
        # Actions: 0=up, 1=right, 2=down, 3=left
        self.actions = [0, 1, 2, 3]
        self.action_map = {
            0: (-1, 0),   # up
            1: (0, 1),    # right
            2: (1, 0),    # down
            3: (0, -1)    # left
        }
    
    def reset(self):
        """Reset environment to start state"""
        self.state = (0, 0)
        return self.state
    
    def step(self, action):
        """Take action, return (next_state, reward, done)"""
        current_row, current_col = self.state
        
        # Get movement
        row_change, col_change = self.action_map[action]
        new_row = current_row + row_change
        new_col = current_col + col_change
        
        # Check boundaries
        if new_row < 0 or new_row >= self.size or new_col < 0 or new_col >= self.size:
            new_row, new_col = current_row, current_col  # Stay in place
        
        # Check obstacles
        if (new_row, new_col) in self.obstacles:
            new_row, new_col = current_row, current_col  # Stay in place
        
        self.state = (new_row, new_col)
        
        # Get reward
        reward = self.rewards.get((new_row, new_col), -0.1)  # Small penalty for each step
        
        # Check if done
        done = (self.state == self.goal)
        
        return self.state, reward, done
    
    def render(self):
        """Print the current grid state"""
        grid = [['.' for _ in range(self.size)] for _ in range(self.size)]
        
        # Mark obstacles
        for r, c in self.obstacles:
            grid[r][c] = 'X'
        
        # Mark goal
        grid[self.goal[0]][self.goal[1]] = 'G'
        
        # Mark agent
        agent_r, agent_c = self.state
        grid[agent_r][agent_c] = 'A'
        
        # Print grid
        print('+' + '---' * self.size + '+')
        for row in grid:
            print('|' + ' '.join(f' {cell} ' for cell in row) + '|')
        print('+' + '---' * self.size + '+')
        
        # Legend
        print("\nLegend: A = Agent, G = Goal, X = Obstacle, . = Empty")
```

**Try running the GridWorld:**

```python
# Create and test the GridWorld
env = GridWorld(size=5)
state = env.reset()

print("Initial State:")
env.render()

# Try some actions
actions = [1, 1, 2, 2, 1, 2]  # right, right, down, down, right, down

for i, action in enumerate(actions):
    print(f"\nStep {i+1}: Taking action {action}")
    state, reward, done = env.step(action)
    env.render()
    print(f"Reward: {reward}, Done: {done}")
    
    if done:
        print("Goal reached!")
        break
```

---

## Chapter 2: The Blueprint - Markov Decision Processes Demystified

### 2.1 What Exactly is an MDP?

**Formal Definition:**
An MDP is defined by the 5-tuple: $(S, A, P, R, \gamma)$

- $S$: Set of states
- $A$: Set of actions
- $P$: Transition probability $P(s'|s,a)$
- $R$: Reward function $R(s,a,s')$
- $\gamma$: Discount factor $(0 \leq \gamma \leq 1)$

### 2.2 Building Your First MDP

```python
class SimpleMDP:
    """Implementation of a simple MDP for the Coffee Shop Problem"""
    
    def __init__(self):
        # Define states
        self.states = ['home', 'walking', 'shop', 'work']
        
        # Define actions
        self.actions = ['stay', 'go_to_shop', 'go_to_work', 'buy_coffee']
        
        # Transition probabilities P(s'|s,a)
        self.transitions = {
            ('home', 'go_to_shop'): {'walking': 1.0},
            ('walking', 'stay'): {'shop': 0.8, 'walking': 0.2},  # 20% chance of getting lost
            ('shop', 'buy_coffee'): {'work': 1.0},
            ('work', 'stay'): {'work': 1.0},
            # Invalid actions lead back to same state
            ('home', 'stay'): {'home': 1.0},
            ('walking', 'go_to_work'): {'walking': 1.0},  # Can't go directly to work from walking
        }
        
        # Rewards R(s,a,s')
        self.rewards = {
            ('home', 'go_to_shop', 'walking'): -1,      # Effort to leave home
            ('walking', 'stay', 'shop'): +5,            # Successfully reached shop
            ('walking', 'stay', 'walking'): -2,         # Got lost
            ('shop', 'buy_coffee', 'work'): +10,        # Got coffee and went to work
            ('work', 'stay', 'work'): +1,               # Being productive
            ('home', 'stay', 'home'): 0,                # Doing nothing
        }
        
        # Discount factor
        self.gamma = 0.9
        
        # Current state
        self.current_state = 'home'
    
    def get_possible_actions(self, state):
        """Get valid actions for a given state"""
        valid_actions = []
        for action in self.actions:
            if (state, action) in self.transitions:
                valid_actions.append(action)
        return valid_actions
    
    def step(self, action):
        """Take action, return (next_state, reward)"""
        current_state = self.current_state
        
        # Check if action is valid
        if (current_state, action) not in self.transitions:
            print(f"Invalid action '{action}' from state '{current_state}'")
            return current_state, 0
        
        # Get transition probabilities
        next_state_probs = self.transitions[(current_state, action)]
        
        # Sample next state
        next_states = list(next_state_probs.keys())
        probabilities = list(next_state_probs.values())
        next_state = np.random.choice(next_states, p=probabilities)
        
        # Get reward
        reward = self.rewards.get((current_state, action, next_state), 0)
        
        # Update state
        self.current_state = next_state
        
        return next_state, reward
    
    def reset(self):
        """Reset MDP to initial state"""
        self.current_state = 'home'
        return self.current_state
    
    def simulate_episode(self, policy):
        """Simulate one episode following a given policy"""
        state = self.reset()
        total_reward = 0
        episode_history = []
        
        for step in range(20):  # Max 20 steps
            # Get action from policy
            if state in policy:
                action = policy[state]
            else:
                # Default to 'stay' if no policy defined
                action = 'stay'
            
            # Take action
            next_state, reward = self.step(action)
            
            # Record step
            episode_history.append({
                'step': step,
                'state': state,
                'action': action,
                'reward': reward,
                'next_state': next_state
            })
            
            total_reward += (self.gamma ** step) * reward
            state = next_state
            
            # Check if terminal state (work)
            if state == 'work':
                break
        
        return episode_history, total_reward
```

### 2.3 Understanding the Markov Property

**Definition:**
$P(s_{t+1} | s_t, a_t, s_{t-1}, a_{t-1}, ...) = P(s_{t+1} | s_t, a_t)$

**Example: Traffic Light MDP**

```python
class TrafficLightMDP:
    """MDP for traffic light control"""
    
    def __init__(self):
        # States: (light_color, queue_length)
        # light_color: 0=red, 1=green, 2=yellow
        # queue_length: 0-10 cars
        self.states = [(color, length) for color in range(3) for length in range(11)]
        
        # Actions: 0=keep_current, 1=switch_to_red, 2=switch_to_green
        self.actions = [0, 1, 2]
        
        # Transition probabilities
        self.transitions = self._build_transition_model()
        
        # Rewards
        self.rewards = self._build_reward_model()
        
        self.gamma = 0.9
    
    def _build_transition_model(self):
        """Build transition probability model"""
        transitions = {}
        
        for state in self.states:
            color, queue = state
            
            for action in self.actions:
                next_state_probs = {}
                
                if action == 0:  # Keep current
                    next_color = color
                elif action == 1:  # Switch to red
                    next_color = 0
                else:  # Switch to green
                    next_color = 1
                
                # Queue dynamics
                # Cars arrive randomly
                arrival_rate = 0.3
                # Cars depart if light is green
                departure_rate = 0.8 if next_color == 1 else 0
                
                # Simplified: only consider +/- 1 car changes
                for delta in [-1, 0, 1]:
                    new_queue = max(0, min(10, queue + delta))
                    
                    if delta == -1:  # Car leaves
                        prob = departure_rate * 0.5
                    elif delta == 1:  # Car arrives
                        prob = arrival_rate
                    else:  # No change
                        prob = 1 - departure_rate * 0.5 - arrival_rate
                    
                    next_state = (next_color, new_queue)
                    next_state_probs[next_state] = prob
                
                transitions[(state, action)] = next_state_probs
        
        return transitions
    
    def _build_reward_model(self):
        """Build reward model"""
        rewards = {}
        
        for (state, action), next_states in self.transitions.items():
            color, queue = state
            
            for next_state, prob in next_states.items():
                next_color, next_queue = next_state
                
                # Reward: negative for long queues, negative for switching lights
                reward = -queue  # Penalty for current queue length
                
                if action != 0:  # Penalty for switching
                    reward -= 2
                
                if next_color == 1 and next_queue > 0:  # Bonus for serving cars
                    reward += 5
                
                rewards[(state, action, next_state)] = reward
        
        return rewards
    
    def visualize_state_space(self):
        """Visualize the state space"""
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        colors = ['red', 'green', 'yellow']
        
        for color_idx, color_name in enumerate(colors):
            ax = axes[color_idx]
            
            # Extract states for this color
            states_for_color = [(q, 0) for q in range(11)]
            
            # Simple visualization
            ax.bar(range(11), [q for q in range(11)])
            ax.set_xlabel('Queue Length')
            ax.set_ylabel('State Value')
            ax.set_title(f'Light Color: {color_name}')
            ax.set_ylim(0, 10)
        
        plt.tight_layout()
        plt.show()
```

### 2.4 Discounting and Returns

**Why Discount Future Rewards?**

1. **Mathematical convenience:** Guarantees finite returns
2. **Economic sense:** Money now is worth more than money later
3. **Uncertainty:** Distant future is less certain
4. **Biological basis:** Animals prefer immediate rewards

**Return Calculation:**
```python
def calculate_return(rewards, gamma=0.9):
    """
    Calculate discounted return from a sequence of rewards
    
    Return = R₁ + γR₂ + γ²R₃ + γ³R₄ + ...
    """
    total = 0
    for i, reward in enumerate(rewards):
        total += (gamma ** i) * reward
    return total

def calculate_returns_from_history(history, gamma=0.9):
    """Calculate returns from episode history"""
    returns = []
    G = 0
    
    # Work backwards from the end
    for step in reversed(history):
        G = step['reward'] + gamma * G
        returns.insert(0, G)  # Insert at beginning
    
    return returns

# Example usage
rewards = [1, 2, 3, 4, 5]
print(f"Undiscounted return: {sum(rewards)}")
print(f"Discounted return (γ=0.9): {calculate_return(rewards, gamma=0.9)}")
print(f"Discounted return (γ=0.5): {calculate_return(rewards, gamma=0.5)}")
```

### 2.5 Policies: The Agent's Strategy

```python
class Policy:
    """Base class for policies"""
    
    def __init__(self, mdp):
        self.mdp = mdp
    
    def select_action(self, state):
        """Select action given state - to be implemented by subclasses"""
        raise NotImplementedError
    
    def update(self, state, action, reward, next_state):
        """Update policy based on experience"""
        pass

class RandomPolicy(Policy):
    """Select actions randomly"""
    
    def select_action(self, state):
        valid_actions = self.mdp.get_possible_actions(state)
        return np.random.choice(valid_actions)

class GreedyPolicy(Policy):
    """Select best action based on Q-values"""
    
    def __init__(self, mdp, Q):
        super().__init__(mdp)
        self.Q = Q  # Q-value table
    
    def select_action(self, state):
        valid_actions = self.mdp.get_possible_actions(state)
        
        if not valid_actions:
            return None
        
        # Find action with maximum Q-value
        q_values = [self.Q.get((state, action), 0) for action in valid_actions]
        max_q = max(q_values)
        
        # If multiple actions have same Q-value, choose randomly among them
        best_actions = [action for action, q in zip(valid_actions, q_values) if q == max_q]
        return np.random.choice(best_actions)

class EpsilonGreedyPolicy(Policy):
    """Epsilon-greedy policy for exploration"""
    
    def __init__(self, mdp, Q, epsilon=0.1):
        super().__init__(mdp)
        self.Q = Q
        self.epsilon = epsilon
    
    def select_action(self, state):
        valid_actions = self.mdp.get_possible_actions(state)
        
        if not valid_actions:
            return None
        
        if np.random.random() < self.epsilon:
            # Explore: random action
            return np.random.choice(valid_actions)
        else:
            # Exploit: greedy action
            q_values = [self.Q.get((state, action), 0) for action in valid_actions]
            max_q = max(q_values)
            best_actions = [action for action, q in zip(valid_actions, q_values) if q == max_q]
            return np.random.choice(best_actions)
    
    def decay_epsilon(self, decay_rate=0.995, min_epsilon=0.01):
        """Decay exploration rate over time"""
        self.epsilon = max(min_epsilon, self.epsilon * decay_rate)
```

### 2.6 Chapter Project: The Pizza Delivery MDP

```python
class PizzaDeliveryMDP:
    """MDP for pizza delivery optimization"""
    
    def __init__(self, n_locations=5):
        self.n_locations = n_locations
        
        # States: (current_location, has_pizza, time_remaining)
        self.states = []
        for loc in range(n_locations):
            for has_pizza in [0, 1]:
                for time_rem in range(6):  # 0-5 time units remaining
                    self.states.append((loc, has_pizza, time_rem))
        
        # Actions: 0=wait, 1=move_to_loc_0, ..., n_locations-1=move_to_loc_n-1
        self.actions = list(range(n_locations + 1))  # +1 for wait
        
        # Special locations
        self.pizzeria = 0
        self.delivery_locations = list(range(1, n_locations))
        
        # Build transition and reward models
        self.transitions = self._build_transitions()
        self.rewards = self._build_rewards()
        
        self.gamma = 0.9
    
    def _build_transitions(self):
        """Build transition probabilities"""
        transitions = {}
        
        for state in self.states:
            current_loc, has_pizza, time_rem = state
            
            for action in self.actions:
                next_state_probs = {}
                
                if time_rem == 0:
                    # Terminal state - stay here forever
                    next_state_probs[state] = 1.0
                else:
                    # Time decreases by 1
                    new_time = time_rem - 1
                    
                    if action == 0:  # Wait
                        new_loc = current_loc
                        new_has_pizza = has_pizza
                        next_state_probs[(new_loc, new_has_pizza, new_time)] = 1.0
                    
                    else:  # Move to location (action-1)
                        target_loc = action - 1
                        
                        # 80% chance of successful move, 20% chance of getting stuck
                        if np.random.random() < 0.8:
                            new_loc = target_loc
                        else:
                            new_loc = current_loc
                        
                        # Update pizza status
                        if new_loc == self.pizzeria:
                            new_has_pizza = 1  # Pick up pizza
                        elif new_loc in self.delivery_locations and has_pizza:
                            new_has_pizza = 0  # Deliver pizza
                        else:
                            new_has_pizza = has_pizza  # Keep current status
                        
                        next_state_probs[(new_loc, new_has_pizza, new_time)] = 1.0
                
                transitions[(state, action)] = next_state_probs
        
        return transitions
    
    def _build_rewards(self):
        """Build reward function"""
        rewards = {}
        
        for (state, action), next_states in self.transitions.items():
            current_loc, has_pizza, time_rem = state
            
            for next_state, prob in next_states.items():
                new_loc, new_has_pizza, new_time = next_state
                
                # Base reward
                reward = -1  # Cost for each time step
                
                # Delivery reward
                if has_pizza and new_has_pizza == 0 and current_loc != new_loc:
                    # Successfully delivered pizza
                    reward += 20
                
                # Pickup reward (smaller than delivery)
                if has_pizza == 0 and new_has_pizza == 1 and current_loc != new_loc:
                    # Successfully picked up pizza
                    reward += 5
                
                # Timeout penalty
                if new_time == 0 and new_has_pizza == 1:
                    # Failed to deliver before timeout
                    reward -= 50
                
                rewards[(state, action, next_state)] = reward
        
        return rewards
    
    def simulate_delivery(self, policy, max_steps=20):
        """Simulate one delivery episode"""
        # Start at pizzeria without pizza, with 5 time units
        state = (self.pizzeria, 0, 5)
        total_reward = 0
        history = []
        
        for step in range(max_steps):
            current_loc, has_pizza, time_rem = state
            
            # Get action from policy
            action = policy.select_action(state)
            
            if action is None:
                break
            
            # Take action
            next_states = self.transitions[(state, action)]
            next_state = np.random.choice(
                list(next_states.keys()),
                p=list(next_states.values())
            )
            
            reward = self.rewards[(state, action, next_state)]
            
            # Record
            history.append({
                'step': step,
                'state': state,
                'action': action,
                'reward': reward,
                'next_state': next_state
            })
            
            total_reward += (self.gamma ** step) * reward
            state = next_state
            
            # Check termination
            _, has_pizza, time_rem = state
            if time_rem == 0:
                break
        
        return history, total_reward

# Create and test the MDP
pizza_mdp = PizzaDeliveryMDP(n_locations=5)

# Test random policy
random_policy = RandomPolicy(pizza_mdp)
history, total_reward = pizza_mdp.simulate_delivery(random_policy)

print(f"Random Policy Total Reward: {total_reward:.2f}")
print("\nDelivery History:")
for step in history[:5]:  # Show first 5 steps
    print(f"Step {step['step']}: At location {step['state'][0]}, "
          f"Pizza: {'Yes' if step['state'][1] else 'No'}, "
          f"Action: {step['action']}, Reward: {step['reward']}")
```

---

## Chapter 3: The Dream of Perfection - What is Optimal?

### 3.1 Value Functions: Measuring "Goodness"

**State-Value Function $V^\pi(s)$:**
"How good is it to be in state $s$ when following policy $\pi$?"

**Action-Value Function $Q^\pi(s,a)$:**
"How good is it to take action $a$ in state $s$, then follow policy $\pi$?"

```python
class ValueFunctions:
    """Implementation of value functions"""
    
    @staticmethod
    def calculate_state_value(mdp, state, policy, gamma=0.9, depth=0, max_depth=10):
        """
        Calculate V^π(s) recursively
        
        V^π(s) = Σ_a π(a|s) Σ_s' P(s'|s,a) [R(s,a,s') + γV^π(s')]
        """
        if depth > max_depth:
            return 0
        
        state_value = 0
        
        # Get valid actions
        valid_actions = mdp.get_possible_actions(state)
        
        for action in valid_actions:
            # Action probability under policy
            action_prob = policy.get_action_probability(state, action)
            
            if action_prob == 0:
                continue
            
            # Sum over possible next states
            next_state_probs = mdp.transitions.get((state, action), {})
            
            for next_state, trans_prob in next_state_probs.items():
                reward = mdp.rewards.get((state, action, next_state), 0)
                
                # Recursive call for next state's value
                next_state_value = ValueFunctions.calculate_state_value(
                    mdp, next_state, policy, gamma, depth + 1, max_depth
                )
                
                state_value += action_prob * trans_prob * (reward + gamma * next_state_value)
        
        return state_value
    
    @staticmethod
    def calculate_action_value(mdp, state, action, policy, gamma=0.9, depth=0, max_depth=10):
        """
        Calculate Q^π(s,a) recursively
        
        Q^π(s,a) = Σ_s' P(s'|s,a) [R(s,a,s') + γV^π(s')]
        """
        if depth > max_depth:
            return 0
        
        action_value = 0
        next_state_probs = mdp.transitions.get((state, action), {})
        
        for next_state, trans_prob in next_state_probs.items():
            reward = mdp.rewards.get((state, action, next_state), 0)
            
            # Calculate next state's value
            next_state_value = ValueFunctions.calculate_state_value(
                mdp, next_state, policy, gamma, depth + 1, max_depth
            )
            
            action_value += trans_prob * (reward + gamma * next_state_value)
        
        return action_value
    
    @staticmethod
    def compute_value_table(mdp, policy, gamma=0.9, max_depth=10):
        """Compute V^π(s) for all states"""
        V = {}
        
        for state in mdp.states:
            V[state] = ValueFunctions.calculate_state_value(
                mdp, state, policy, gamma, 0, max_depth
            )
        
        return V
    
    @staticmethod
    def compute_q_table(mdp, policy, gamma=0.9, max_depth=10):
        """Compute Q^π(s,a) for all state-action pairs"""
        Q = {}
        
        for state in mdp.states:
            valid_actions = mdp.get_possible_actions(state)
            
            for action in valid_actions:
                Q[(state, action)] = ValueFunctions.calculate_action_value(
                    mdp, state, action, policy, gamma, 0, max_depth
                )
        
        return Q
```

### 3.2 The Bellman Equations

**Bellman Expectation Equation for $V^\pi$:**
```
V^π(s) = Σ_a π(a|s) Σ_s' P(s'|s,a) [R(s,a,s') + γV^π(s')]
```

**Bellman Expectation Equation for $Q^\pi$:**
```
Q^π(s,a) = Σ_s' P(s'|s,a) [R(s,a,s') + γ Σ_a' π(a'|s') Q^π(s',a')]
```

```python
def bellman_expectation_iteration(mdp, policy, gamma=0.9, threshold=1e-4):
    """
    Solve Bellman expectation equations through iteration
    
    Returns: V^π for all states
    """
    # Initialize value function
    V = {state: 0 for state in mdp.states}
    
    iteration = 0
    while True:
        delta = 0
        new_V = {}
        
        for state in mdp.states:
            state_value = 0
            
            # Get valid actions
            valid_actions = mdp.get_possible_actions(state)
            
            for action in valid_actions:
                # Action probability under policy
                action_prob = policy.get_action_probability(state, action)
                
                if action_prob == 0:
                    continue
                
                # Sum over possible next states
                next_state_probs = mdp.transitions.get((state, action), {})
                
                for next_state, trans_prob in next_state_probs.items():
                    reward = mdp.rewards.get((state, action, next_state), 0)
                    
                    state_value += action_prob * trans_prob * (reward + gamma * V[next_state])
            
            new_V[state] = state_value
            delta = max(delta, abs(new_V[state] - V[state]))
        
        # Update values
        V = new_V
        iteration += 1
        
        # Check convergence
        if delta < threshold:
            print(f"Converged after {iteration} iterations with delta={delta:.6f}")
            break
        
        if iteration % 100 == 0:
            print(f"Iteration {iteration}, delta={delta:.6f}")
    
    return V

def bellman_optimality_iteration(mdp, gamma=0.9, threshold=1e-4):
    """
    Solve Bellman optimality equations through iteration
    
    Returns: V* and π* for all states
    """
    # Initialize value function
    V = {state: 0 for state in mdp.states}
    
    iteration = 0
    while True:
        delta = 0
        new_V = {}
        
        for state in mdp.states:
            # Find maximum over actions
            max_value = float('-inf')
            
            # Get valid actions
            valid_actions = mdp.get_possible_actions(state)
            
            for action in valid_actions:
                action_value = 0
                
                # Sum over possible next states
                next_state_probs = mdp.transitions.get((state, action), {})
                
                for next_state, trans_prob in next_state_probs.items():
                    reward = mdp.rewards.get((state, action, next_state), 0)
                    
                    action_value += trans_prob * (reward + gamma * V[next_state])
                
                max_value = max(max_value, action_value)
            
            new_V[state] = max_value
            delta = max(delta, abs(new_V[state] - V[state]))
        
        # Update values
        V = new_V
        iteration += 1
        
        # Check convergence
        if delta < threshold:
            print(f"Converged after {iteration} iterations with delta={delta:.6f}")
            break
        
        if iteration % 100 == 0:
            print(f"Iteration {iteration}, delta={delta:.6f}")
    
    # Extract optimal policy from optimal values
    optimal_policy = {}
    
    for state in mdp.states:
        best_action = None
        best_value = float('-inf')
        
        valid_actions = mdp.get_possible_actions(state)
        
        for action in valid_actions:
            action_value = 0
            
            # Calculate Q-value for this state-action pair
            next_state_probs = mdp.transitions.get((state, action), {})
            
            for next_state, trans_prob in next_state_probs.items():
                reward = mdp.rewards.get((state, action, next_state), 0)
                
                action_value += trans_prob * (reward + gamma * V[next_state])
            
            if action_value > best_value:
                best_value = action_value
                best_action = action
        
        if best_action is not None:
            optimal_policy[state] = {best_action: 1.0}
        else:
            # No valid actions (terminal state)
            optimal_policy[state] = {}
    
    return V, optimal_policy
```

### 3.3 Finding Optimal Policies

**Optimal Value Functions:**
- $V^*(s) = \max_\pi V^\pi(s)$
- $Q^*(s,a) = \max_\pi Q^\pi(s,a)$

**Optimal Policy:**
$\pi^*(s) = \arg\max_a Q^*(s,a)$

```python
class OptimalPolicyFinder:
    """Methods for finding optimal policies"""
    
    @staticmethod
    def value_iteration(mdp, gamma=0.9, threshold=1e-4):
        """Value iteration algorithm"""
        return bellman_optimality_iteration(mdp, gamma, threshold)
    
    @staticmethod
    def policy_iteration(mdp, gamma=0.9, threshold=1e-4):
        """Policy iteration algorithm"""
        # Start with random policy
        policy = {}
        for state in mdp.states:
            valid_actions = mdp.get_possible_actions(state)
            if valid_actions:
                # Uniform random policy
                policy[state] = {action: 1.0/len(valid_actions) for action in valid_actions}
            else:
                policy[state] = {}
        
        iteration = 0
        while True:
            iteration += 1
            
            # Policy Evaluation
            V = bellman_expectation_iteration(mdp, policy, gamma, threshold)
            
            # Policy Improvement
            policy_stable = True
            new_policy = {}
            
            for state in mdp.states:
                valid_actions = mdp.get_possible_actions(state)
                
                if not valid_actions:
                    new_policy[state] = {}
                    continue
                
                # Find best action(s)
                best_actions = []
                best_value = float('-inf')
                
                for action in valid_actions:
                    action_value = 0
                    
                    # Calculate Q-value
                    next_state_probs = mdp.transitions.get((state, action), {})
                    
                    for next_state, trans_prob in next_state_probs.items():
                        reward = mdp.rewards.get((state, action, next_state), 0)
                        action_value += trans_prob * (reward + gamma * V[next_state])
                    
                    if action_value > best_value:
                        best_value = action_value
                        best_actions = [action]
                    elif abs(action_value - best_value) < 1e-6:
                        best_actions.append(action)
                
                # Greedy policy: equal probability for all best actions
                new_action_dist = {action: 1.0/len(best_actions) for action in best_actions}
                new_policy[state] = new_action_dist
                
                # Check if policy changed
                if state in policy:
                    old_best = max(policy[state].items(), key=lambda x: x[1])[0]
                    new_best = max(new_action_dist.items(), key=lambda x: x[1])[0]
                    
                    if old_best != new_best:
                        policy_stable = False
            
            policy = new_policy
            
            if policy_stable:
                print(f"Policy converged after {iteration} iterations")
                break
        
        # Convert to deterministic policy
        deterministic_policy = {}
        for state, action_dist in policy.items():
            if action_dist:
                best_action = max(action_dist.items(), key=lambda x: x[1])[0]
                deterministic_policy[state] = best_action
            else:
                deterministic_policy[state] = None
        
        return V, deterministic_policy
    
    @staticmethod
    def compare_algorithms(mdp, gamma=0.9):
        """Compare value iteration and policy iteration"""
        import time
        
        print("="*60)
        print("COMPARING OPTIMAL POLICY FINDING ALGORITHMS")
        print("="*60)
        
        # Value Iteration
        print("\n1. VALUE ITERATION")
        start_time = time.time()
        V_vi, policy_vi = OptimalPolicyFinder.value_iteration(mdp, gamma)
        vi_time = time.time() - start_time
        
        # Policy Iteration
        print("\n2. POLICY ITERATION")
        start_time = time.time()
        V_pi, policy_pi = OptimalPolicyFinder.policy_iteration(mdp, gamma)
        pi_time = time.time() - start_time
        
        # Compare results
        print("\n" + "="*60)
        print("COMPARISON RESULTS")
        print("="*60)
        print(f"Value Iteration Time:    {vi_time:.4f} seconds")
        print(f"Policy Iteration Time:   {pi_time:.4f} seconds")
        
        # Check if policies are equivalent
        policy_match = True
        for state in mdp.states:
            if state in policy_vi and state in policy_pi:
                if policy_vi[state] != policy_pi[state]:
                    policy_match = False
                    print(f"Policy mismatch at state {state}: VI={policy_vi[state]}, PI={policy_pi[state]}")
        
        if policy_match:
            print("\n✓ Both algorithms found the same optimal policy!")
        else:
            print("\n✗ Algorithms found different policies")
        
        # Compare value functions
        value_diff = 0
        for state in mdp.states:
            if state in V_vi and state in V_pi:
                diff = abs(V_vi[state] - V_pi[state])
                value_diff = max(value_diff, diff)
        
        print(f"Maximum value difference: {value_diff:.6f}")
        
        return V_vi, policy_vi, V_pi, policy_pi
```

### 3.4 Solving Small MDPs Manually

**The 3-State Maze Example:**

```python
def solve_3_state_maze_manually():
    """
    Solve a simple 3-state maze manually
    States: A -- B -- C
    Start: A, Goal: C (reward +10)
    Each move: cost -1
    γ = 0.9
    """
    
    print("="*60)
    print("SOLVING 3-STATE MAZE MANUALLY")
    print("="*60)
    
    print("\nMaze Layout:")
    print("A -- B -- C")
    print("Start: A, Goal: C")
    print("Move cost: -1, Goal reward: +10, γ = 0.9")
    
    print("\n" + "-"*60)
    print("STEP 1: Define terminal state values")
    print("-"*60)
    
    # Terminal state: C (goal reached)
    V_C = 0  # No future rewards from terminal state
    print(f"V(C) = 0 (terminal state)")
    
    print("\n" + "-"*60)
    print("STEP 2: Work backwards from the goal")
    print("-"*60)
    
    # State B: Can only go to C
    print("\nState B:")
    print("Only action: go to C")
    print("Reward: -1 (move cost) + 10 (goal reward) = 9")
    print("V(B) = R + γV(C)")
    print(f"     = 9 + 0.9 * 0")
    V_B = 9
    print(f"     = {V_B}")
    
    print("\n" + "-"*60)
    print("STEP 3: Continue working backwards")
    print("-"*60)
    
    # State A: Can go to B
    print("\nState A:")
    print("Only action: go to B")
    print("Reward: -1 (move cost)")
    print("V(A) = R + γV(B)")
    print(f"     = -1 + 0.9 * {V_B}")
    V_A = -1 + 0.9 * V_B
    print(f"     = {V_A:.1f}")
    
    print("\n" + "-"*60)
    print("FINAL VALUE FUNCTION")
    print("-"*60)
    
    print(f"V(A) = {V_A:.1f}")
    print(f"V(B) = {V_B}")
    print(f"V(C) = {V_C}")
    
    print("\n" + "-"*60)
    print("OPTIMAL POLICY")
    print("-"*60)
    
    print("From A: go to B (only choice)")
    print("From B: go to C (only choice)")
    print("From C: terminal state")
    
    return {"A": V_A, "B": V_B, "C": V_C}

# Run the manual solution
maze_values = solve_3_state_maze_manually()
```

### 3.5 Visualizing Value Functions

```python
def visualize_value_function(mdp, V, title="Value Function"):
    """Visualize value function for grid-like MDPs"""
    import matplotlib.pyplot as plt
    import numpy as np
    
    # Check if states are grid coordinates
    sample_state = next(iter(V.keys()))
    
    if isinstance(sample_state, tuple) and len(sample_state) == 2:
        # Extract grid dimensions
        rows = max(s[0] for s in V.keys()) + 1
        cols = max(s[1] for s in V.keys()) + 1
        
        # Create grid
        grid = np.zeros((rows, cols))
        
        for (r, c), value in V.items():
            grid[r, c] = value
        
        # Plot
        plt.figure(figsize=(10, 8))
        
        # Heatmap
        plt.subplot(1, 2, 1)
        im = plt.imshow(grid, cmap='RdYlGn', aspect='auto')
        plt.colorbar(im, label='State Value')
        plt.title(f'{title} - Heatmap')
        plt.xlabel('Column')
        plt.ylabel('Row')
        
        # Add value annotations
        for i in range(rows):
            for j in range(cols):
                plt.text(j, i, f'{grid[i, j]:.1f}', 
                        ha='center', va='center', 
                        color='black' if abs(grid[i, j]) < 5 else 'white')
        
        # 3D surface plot
        plt.subplot(1, 2, 2, projection='3d')
        X, Y = np.meshgrid(range(cols), range(rows))
        surf = plt.gca().plot_surface(X, Y, grid, cmap='RdYlGn', 
                                      linewidth=0, antialiased=False)
        plt.colorbar(surf, label='State Value', shrink=0.5)
        plt.title(f'{title} - 3D Surface')
        plt.xlabel('Column')
        plt.ylabel('Row')
        plt.gca().set_zlabel('Value')
        
        plt.tight_layout()
        plt.show()
        
    else:
        # Bar chart for non-grid states
        plt.figure(figsize=(12, 6))
        
        states = list(V.keys())
        values = [V[s] for s in states]
        
        # Convert states to strings for labeling
        state_labels = [str(s) for s in states]
        
        plt.bar(range(len(states)), values, color='steelblue', alpha=0.7)
        plt.xticks(range(len(states)), state_labels, rotation=45, ha='right')
        plt.ylabel('State Value')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

def plot_value_iteration_convergence(mdp, gamma=0.9):
    """Plot convergence of value iteration"""
    import matplotlib.pyplot as plt
    
    V = {state: 0 for state in mdp.states}
    deltas = []
    values_history = []
    
    iteration = 0
    while True:
        delta = 0
        new_V = {}
        
        for state in mdp.states:
            max_value = float('-inf')
            valid_actions = mdp.get_possible_actions(state)
            
            for action in valid_actions:
                action_value = 0
                next_state_probs = mdp.transitions.get((state, action), {})
                
                for next_state, trans_prob in next_state_probs.items():
                    reward = mdp.rewards.get((state, action, next_state), 0)
                    action_value += trans_prob * (reward + gamma * V[next_state])
                
                max_value = max(max_value, action_value)
            
            new_V[state] = max_value
            delta = max(delta, abs(new_V[state] - V[state]))
        
        V = new_V
        deltas.append(delta)
        values_history.append(V.copy())
        
        iteration += 1
        
        if delta < 1e-6 or iteration > 100:
            break
    
    # Plot convergence
    plt.figure(figsize=(15, 5))
    
    # Delta plot
    plt.subplot(1, 3, 1)
    plt.plot(deltas, 'b-', linewidth=2)
    plt.yscale('log')
    plt.xlabel('Iteration')
    plt.ylabel('Max Delta (log scale)')
    plt.title('Value Iteration Convergence')
    plt.grid(True, alpha=0.3)
    
    # Value evolution for some states
    plt.subplot(1, 3, 2)
    sample_states = list(mdp.states)[:5]  # First 5 states
    for i, state in enumerate(sample_states):
        state_values = [values[state] for values in values_history]
        plt.plot(state_values, label=f'State {state}', linewidth=2)
    
    plt.xlabel('Iteration')
    plt.ylabel('State Value')
    plt.title('Value Evolution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Final value distribution
    plt.subplot(1, 3, 3)
    final_values = list(V.values())
    plt.hist(final_values, bins=20, color='steelblue', alpha=0.7, edgecolor='black')
    plt.xlabel('Final State Value')
    plt.ylabel('Frequency')
    plt.title('Distribution of Final Values')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"Converged in {iteration} iterations")
    print(f"Final max delta: {deltas[-1]:.6f}")
    print(f"Average state value: {np.mean(final_values):.4f}")
    
    return V, deltas
```

### 3.6 Chapter Project: Value Iteration for Taxi Problem

```python
class TaxiWorld:
    """Taxi environment for value iteration project"""
    
    def __init__(self, grid_size=4):
        self.grid_size = grid_size
        
        # States: (taxi_row, taxi_col, passenger_location, destination)
        # passenger_location: 0=in taxi, 1=location1, 2=location2, 3=location3, 4=location4
        # destination: 1-4
        self.states = []
        
        for r in range(grid_size):
            for c in range(grid_size):
                for passenger_loc in range(5):  # 0-4
                    for destination in range(1, 5):
                        self.states.append((r, c, passenger_loc, destination))
        
        # Actions: 0=up, 1=right, 2=down, 3=left, 4=pickup, 5=dropoff
        self.actions = list(range(6))
        
        # Special locations
        self.passenger_locations = {
            1: (0, 0),
            2: (0, grid_size-1),
            3: (grid_size-1, 0),
            4: (grid_size-1, grid_size-1)
        }
        
        self.destinations = self.passenger_locations
        
        # Build transition model
        self.transitions = self._build_transition_model()
        
        # Build reward model
        self.rewards = self._build_reward_model()
        
        self.gamma = 0.9
    
    def _build_transition_model(self):
        """Build transition probabilities"""
        transitions = {}
        
        for state in self.states:
            taxi_r, taxi_c, passenger_loc, destination = state
            
            for action in self.actions:
                next_state_probs = {}
                
                if action < 4:  # Movement
                    # Determine new taxi position
                    if action == 0:  # up
                        new_r, new_c = max(0, taxi_r - 1), taxi_c
                    elif action == 1:  # right
                        new_r, new_c = taxi_r, min(self.grid_size-1, taxi_c + 1)
                    elif action == 2:  # down
                        new_r, new_c = min(self.grid_size-1, taxi_r + 1), taxi_c
                    else:  # left
                        new_r, new_c = taxi_r, max(0, taxi_c - 1)
                    
                    # Passenger location unchanged
                    new_passenger_loc = passenger_loc
                
                elif action == 4:  # pickup
                    new_r, new_c = taxi_r, taxi_c
                    
                    # Check if taxi is at passenger location
                    if passenger_loc > 0:  # Passenger at a location
                        passenger_loc_coords = self.passenger_locations[passenger_loc]
                        if (taxi_r, taxi_c) == passenger_loc_coords:
                            # Successful pickup
                            new_passenger_loc = 0  # Passenger in taxi
                        else:
                            # Failed pickup
                            new_passenger_loc = passenger_loc
                    else:
                        # Passenger already in taxi
                        new_passenger_loc = passenger_loc
                
                else:  # dropoff
                    new_r, new_c = taxi_r, taxi_c
                    
                    # Check if passenger is in taxi and at destination
                    if passenger_loc == 0:  # Passenger in taxi
                        destination_coords = self.destinations[destination]
                        if (taxi_r, taxi_c) == destination_coords:
                            # Successful dropoff
                            new_passenger_loc = destination  # Passenger delivered
                        else:
                            # Failed dropoff
                            new_passenger_loc = passenger_loc
                    else:
                        # Passenger not in taxi
                        new_passenger_loc = passenger_loc
                
                # Create next state
                next_state = (new_r, new_c, new_passenger_loc, destination)
                next_state_probs[next_state] = 1.0
                
                transitions[(state, action)] = next_state_probs
        
        return transitions
    
    def _build_reward_model(self):
        """Build reward function"""
        rewards = {}
        
        for (state, action), next_states in self.transitions.items():
            taxi_r, taxi_c, passenger_loc, destination = state
            
            for next_state, prob in next_states.items():
                new_r, new_c, new_passenger_loc, new_destination = next_state
                
                # Base reward
                reward = -1  # Cost for each step
                
                # Pickup reward/penalty
                if action == 4:  # pickup
                    if passenger_loc > 0 and (taxi_r, taxi_c) == self.passenger_locations[passenger_loc]:
                        if new_passenger_loc == 0:
                            reward += 5  # Successful pickup
                    else:
                        reward -= 10  # Failed pickup
                
                # Dropoff reward/penalty
                elif action == 5:  # dropoff
                    if passenger_loc == 0 and (taxi_r, taxi_c) == self.destinations[destination]:
                        if new_passenger_loc == destination:
                            reward += 20  # Successful dropoff
                    else:
                        reward -= 10  # Failed dropoff
                
                rewards[(state, action, next_state)] = reward
        
        return rewards
    
    def get_possible_actions(self, state):
        """Get valid actions for a state"""
        return self.actions  # All actions valid in all states
    
    def visualize_policy(self, policy):
        """Visualize policy for different passenger/destination configurations"""
        fig, axes = plt.subplots(4, 4, figsize=(20, 16))
        
        destination_names = {1: 'R', 2: 'G', 3: 'Y', 4: 'B'}
        action_symbols = {
            0: '↑',  # up
            1: '→',  # right
            2: '↓',  # down
            3: '←',  # left
            4: 'P',  # pickup
            5: 'D'   # dropoff
        }
        
        for dest_idx, destination in enumerate(range(1, 5)):
            for pass_idx, passenger_loc in enumerate(range(5)):
                ax = axes[dest_idx, pass_idx]
                
                # Create grid for this configuration
                grid = np.full((self.grid_size, self.grid_size), '', dtype=object)
                
                # Fill grid with actions
                for r in range(self.grid_size):
                    for c in range(self.grid_size):
                        state = (r, c, passenger_loc, destination)
                        
                        if state in policy:
                            action = policy[state]
                            if action is not None:
                                grid[r, c] = action_symbols.get(action, '?')
                
                # Plot grid
                im = ax.imshow(np.ones((self.grid_size, self.grid_size)), 
                              cmap='Blues', vmin=0, vmax=1)
                
                # Add action symbols
                for r in range(self.grid_size):
                    for c in range(self.grid_size):
                        if grid[r, c]:
                            ax.text(c, r, grid[r, c], 
                                   ha='center', va='center', 
                                   fontsize=14, fontweight='bold')
                
                # Mark special locations
                for loc_num, (lr, lc) in self.passenger_locations.items():
                    color = ['red', 'green', 'yellow', 'blue'][loc_num-1]
                    ax.add_patch(plt.Rectangle((lc-0.5, lr-0.5), 1, 1, 
                                              fill=False, edgecolor=color, 
                                              linewidth=3))
                
                # Title
                if passenger_loc == 0:
                    pass_text = "In taxi"
                else:
                    pass_text = f"At {destination_names[passenger_loc]}"
                
                ax.set_title(f"Dest: {destination_names[destination]}, Pass: {pass_text}")
                ax.set_xticks([])
                ax.set_yticks([])
        
        plt.suptitle("Taxi Policy Visualization", fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()

def taxi_value_iteration_project():
    """Complete project: Solve taxi problem with value iteration"""
    print("="*70)
    print("TAXI VALUE ITERATION PROJECT")
    print("="*70)
    
    # Create environment
    print("\n1. Creating Taxi Environment...")
    taxi_env = TaxiWorld(grid_size=4)
    print(f"   Number of states: {len(taxi_env.states):,}")
    print(f"   Number of actions: {len(taxi_env.actions)}")
    
    # Run value iteration
    print("\n2. Running Value Iteration...")
    V, policy = OptimalPolicyFinder.value_iteration(taxi_env, gamma=0.9)
    
    print(f"\n3. Results:")
    print(f"   Optimal value for sample state (0,0,1,4): {V.get((0,0,1,4), 'N/A'):.2f}")
    print(f"   Optimal action for sample state: {policy.get((0,0,1,4), 'N/A')}")
    
    # Visualize
    print("\n4. Visualizing Results...")
    taxi_env.visualize_policy(policy)
    
    # Test policy
    print("\n5. Testing Policy...")
    test_scenarios = [
        ((1, 1, 1, 4), "Taxi at (1,1), passenger at R, destination B"),
        ((3, 2, 0, 2), "Taxi at (3,2), passenger in taxi, destination G"),
        ((0, 3, 3, 1), "Taxi at (0,3), passenger at Y, destination R")
    ]
    
    for state, description in test_scenarios:
        if state in policy:
            action = policy[state]
            action_name = ['up', 'right', 'down', 'left', 'pickup', 'dropoff'][action]
            print(f"   {description}: Action = {action_name}")
        else:
            print(f"   {description}: State not in policy")
    
    return taxi_env, V, policy

# Run the project
if __name__ == "__main__":
    taxi_env, V, policy = taxi_value_iteration_project()
```

---

## Chapter 4: Dynamic Programming: Planning with a Model

### 4.1 The Luxury of Having a Model

**When you know P(s'|s,a) and R(s,a,s'), you can plan before acting!**

```python
class DynamicProgramming:
    """Collection of Dynamic Programming algorithms"""
    
    def __init__(self, mdp):
        self.mdp = mdp
        
    def iterative_policy_evaluation(self, policy, gamma=0.9, theta=1e-4):
        """
        Evaluate a policy through iteration
        
        V_{k+1}(s) = Σ_a π(a|s) Σ_s' P(s'|s,a) [R(s,a,s') + γV_k(s')]
        """
        # Initialize value function
        V = {state: 0 for state in self.mdp.states}
        
        iteration = 0
        while True:
            delta = 0
            new_V = {}
            
            for state in self.mdp.states:
                v = V[state]
                
                # Calculate new value using Bellman expectation equation
                new_v = 0
                valid_actions = self.mdp.get_possible_actions(state)
                
                for action in valid_actions:
                    # Get action probability from policy
                    if state in policy and action in policy[state]:
                        action_prob = policy[state][action]
                    else:
                        action_prob = 0
                    
                    if action_prob == 0:
                        continue
                    
                    # Sum over next states
                    next_state_probs = self.mdp.transitions.get((state, action), {})
                    
                    for next_state, trans_prob in next_state_probs.items():
                        reward = self.mdp.rewards.get((state, action, next_state), 0)
                        new_v += action_prob * trans_prob * (reward + gamma * V[next_state])
                
                new_V[state] = new_v
                delta = max(delta, abs(v - new_v))
            
            # Update value function
            V = new_V
            iteration += 1
            
            # Check convergence
            if delta < theta:
                print(f"Policy evaluation converged in {iteration} iterations (delta={delta:.6f})")
                break
            
            if iteration % 100 == 0:
                print(f"Iteration {iteration}, delta={delta:.6f}")
        
        return V
    
    def policy_improvement(self, V, gamma=0.9):
        """
        Improve policy by acting greedily with respect to V
        
        π'(s) = argmax_a Σ_s' P(s'|s,a) [R(s,a,s') + γV(s')]
        """
        new_policy = {}
        
        for state in self.mdp.states:
            best_action = None
            best_value = float('-inf')
            
            valid_actions = self.mdp.get_possible_actions(state)
            
            for action in valid_actions:
                # Calculate Q-value for this state-action pair
                action_value = 0
                next_state_probs = self.mdp.transitions.get((state, action), {})
                
                for next_state, trans_prob in next_state_probs.items():
                    reward = self.mdp.rewards.get((state, action, next_state), 0)
                    action_value += trans_prob * (reward + gamma * V[next_state])
                
                if action_value > best_value:
                    best_value = action_value
                    best_action = action
            
            if best_action is not None:
                new_policy[state] = {best_action: 1.0}  # Deterministic policy
            else:
                new_policy[state] = {}  # No valid actions
        
        return new_policy
    
    def policy_iteration(self, initial_policy=None, gamma=0.9, theta=1e-4):
        """
        Full policy iteration algorithm
        
        π₀ → Evaluate → Vπ₀ → Improve → π₁ → Evaluate → Vπ₁ → ...
        """
        # Start with initial policy (random if not provided)
        if initial_policy is None:
            policy = self._create_random_policy()
        else:
            policy = initial_policy
        
        iteration = 0
        policy_history = [policy.copy()]
        value_history = []
        
        while True:
            iteration += 1
            print(f"\nPolicy Iteration {iteration}")
            print("-" * 40)
            
            # Policy Evaluation
            print("Step 1: Policy Evaluation...")
            V = self.iterative_policy_evaluation(policy, gamma, theta)
            value_history.append(V.copy())
            
            # Policy Improvement
            print("Step 2: Policy Improvement...")
            new_policy = self.policy_improvement(V, gamma)
            
            # Check if policy has changed
            policy_changed = False
            for state in self.mdp.states:
                if state in policy and state in new_policy:
                    old_best = max(policy[state].items(), key=lambda x: x[1])[0] if policy[state] else None
                    new_best = max(new_policy[state].items(), key=lambda x: x[1])[0] if new_policy[state] else None
                    
                    if old_best != new_best:
                        policy_changed = True
                        break
            
            policy = new_policy
            policy_history.append(policy.copy())
            
            # Check convergence
            if not policy_changed:
                print(f"\n✓ Policy converged after {iteration} iterations!")
                break
        
        return policy, V, policy_history, value_history
    
    def value_iteration(self, gamma=0.9, theta=1e-4):
        """
        Value iteration algorithm
        
        V_{k+1}(s) = max_a Σ_s' P(s'|s,a) [R(s,a,s') + γV_k(s')]
        """
        # Initialize value function
        V = {state: 0 for state in self.mdp.states}
        
        iteration = 0
        value_history = [V.copy()]
        deltas = []
        
        while True:
            delta = 0
            new_V = {}
            
            for state in self.mdp.states:
                v = V[state]
                
                # Find maximum over actions
                max_value = float('-inf')
                valid_actions = self.mdp.get_possible_actions(state)
                
                for action in valid_actions:
                    action_value = 0
                    next_state_probs = self.mdp.transitions.get((state, action), {})
                    
                    for next_state, trans_prob in next_state_probs.items():
                        reward = self.mdp.rewards.get((state, action, next_state), 0)
                        action_value += trans_prob * (reward + gamma * V[next_state])
                    
                    max_value = max(max_value, action_value)
                
                new_V[state] = max_value
                delta = max(delta, abs(v - max_value))
            
            # Update value function
            V = new_V
            value_history.append(V.copy())
            deltas.append(delta)
            
            iteration += 1
            
            # Check convergence
            if delta < theta:
                print(f"Value iteration converged in {iteration} iterations (delta={delta:.6f})")
                break
            
            if iteration % 100 == 0:
                print(f"Iteration {iteration}, delta={delta:.6f}")
        
        # Extract optimal policy
        optimal_policy = self.policy_improvement(V, gamma)
        
        return optimal_policy, V, value_history, deltas
    
    def _create_random_policy(self):
        """Create a random policy for initialization"""
        policy = {}
        
        for state in self.mdp.states:
            valid_actions = self.mdp.get_possible_actions(state)
            
            if valid_actions:
                # Uniform random policy
                action_prob = 1.0 / len(valid_actions)
                policy[state] = {action: action_prob for action in valid_actions}
            else:
                policy[state] = {}  # No valid actions
        
        return policy
    
    def compare_dp_algorithms(self, gamma=0.9):
        """Compare policy iteration and value iteration"""
        import time
        
        print("="*70)
        print("COMPARING DYNAMIC PROGRAMMING ALGORITHMS")
        print("="*70)
        
        # Policy Iteration
        print("\n1. POLICY ITERATION")
        start_time = time.time()
        pi_policy, pi_V, pi_history, pi_values = self.policy_iteration(gamma=gamma)
        pi_time = time.time() - start_time
        
        # Value Iteration
        print("\n2. VALUE ITERATION")
        start_time = time.time()
        vi_policy, vi_V, vi_values, vi_deltas = self.value_iteration(gamma=gamma)
        vi_time = time.time() - start_time
        
        # Results
        print("\n" + "="*70)
        print("RESULTS")
        print("="*70)
        
        print(f"\nPolicy Iteration:")
        print(f"  Time: {pi_time:.3f} seconds")
        print(f"  Iterations: {len(pi_history) - 1}")
        
        print(f"\nValue Iteration:")
        print(f"  Time: {vi_time:.3f} seconds")
        print(f"  Iterations: {len(vi_values) - 1}")
        
        # Compare optimal values
        print(f"\nValue Comparison:")
        sample_states = list(self.mdp.states)[:5]  # First 5 states
        
        for state in sample_states:
            pi_value = pi_V.get(state, 0)
            vi_value = vi_V.get(state, 0)
            diff = abs(pi_value - vi_value)
            
            print(f"  State {state}: PI={pi_value:.4f}, VI={vi_value:.4f}, Diff={diff:.6f}")
        
        # Compare policies
        print(f"\nPolicy Comparison:")
        policy_match = True
        for state in self.mdp.states:
            if state in pi_policy and state in vi_policy:
                pi_best = max(pi_policy[state].items(), key=lambda x: x[1])[0] if pi_policy[state] else None
                vi_best = max(vi_policy[state].items(), key=lambda x: x[1])[0] if vi_policy[state] else None
                
                if pi_best != vi_best:
                    policy_match = False
                    print(f"  State {state}: PI={pi_best}, VI={vi_best}")
        
        if policy_match:
            print("  ✓ Policies match perfectly!")
        else:
            print("  ✗ Policies differ")
        
        return pi_policy, pi_V, vi_policy, vi_V
```

### 4.2 Policy Evaluation in Detail

```python
def demonstrate_policy_evaluation():
    """Step-by-step demonstration of policy evaluation"""
    print("="*70)
    print("POLICY EVALUATION DEMONSTRATION")
    print("="*70)
    
    # Create a simple MDP
    class SimpleDemoMDP:
        def __init__(self):
            self.states = ['s1', 's2', 's3']
            self.actions = ['a1', 'a2']
            
            # Transition probabilities
            self.transitions = {
                ('s1', 'a1'): {'s2': 0.7, 's1': 0.3},
                ('s1', 'a2'): {'s3': 1.0},
                ('s2', 'a1'): {'s3': 1.0},
                ('s2', 'a2'): {'s1': 0.5, 's2': 0.5},
                ('s3', 'a1'): {'s3': 1.0},
                ('s3', 'a2'): {'s1': 1.0}
            }
            
            # Rewards
            self.rewards = {
                ('s1', 'a1', 's2'): 5,
                ('s1', 'a1', 's1'): -1,
                ('s1', 'a2', 's3'): 10,
                ('s2', 'a1', 's3'): -2,
                ('s2', 'a2', 's1'): 1,
                ('s2', 'a2', 's2'): -1,
                ('s3', 'a1', 's3'): 0,
                ('s3', 'a2', 's1'): 0
            }
        
        def get_possible_actions(self, state):
            return [a for a in self.actions if (state, a) in self.transitions]
    
    mdp = SimpleDemoMDP()
    dp = DynamicProgramming(mdp)
    
    # Define a policy to evaluate
    policy = {
        's1': {'a1': 0.6, 'a2': 0.4},
        's2': {'a1': 0.3, 'a2': 0.7},
        's3': {'a1': 0.5, 'a2': 0.5}
    }
    
    print("\nInitial Policy:")
    for state, actions in policy.items():
        print(f"  π({state}) = {actions}")
    
    print("\n" + "-"*70)
    print("STEP 1: Initialize Value Function")
    print("-"*70)
    
    V = {state: 0 for state in mdp.states}
    print(f"V₀ = {V}")
    
    print("\n" + "-"*70)
    print("STEP 2: First Iteration (k=1)")
    print("-"*70)
    
    gamma = 0.9
    V1 = {}
    
    for state in mdp.states:
        print(f"\nCalculating V₁({state}):")
        state_value = 0
        
        for action, action_prob in policy[state].items():
            print(f"  Action {action} (probability {action_prob}):")
            
            next_state_probs = mdp.transitions.get((state, action), {})
            
            for next_state, trans_prob in next_state_probs.items():
                reward = mdp.rewards.get((state, action, next_state), 0)
                term = action_prob * trans_prob * (reward + gamma * V[next_state])
                state_value += term
                
                print(f"    P({next_state}|{state},{action}) = {trans_prob}")
                print(f"    R({state},{action},{next_state}) = {reward}")
                print(f"    Contribution: {action_prob} × {trans_prob} × ({reward} + 0.9×{V[next_state]}) = {term:.3f}")
        
        V1[state] = state_value
        print(f"  V₁({state}) = {state_value:.3f}")
    
    print(f"\nV₁ = { {s: f'{v:.3f}' for s, v in V1.items()} }")
    
    print("\n" + "-"*70)
    print("STEP 3: Second Iteration (k=2)")
    print("-"*70)
    
    V2 = {}
    
    for state in mdp.states:
        state_value = 0
        
        for action, action_prob in policy[state].items():
            next_state_probs = mdp.transitions.get((state, action), {})
            
            for next_state, trans_prob in next_state_probs.items():
                reward = mdp.rewards.get((state, action, next_state), 0)
                state_value += action_prob * trans_prob * (reward + gamma * V1[next_state])
        
        V2[state] = state_value
    
    print(f"V₂ = { {s: f'{v:.3f}' for s, v in V2.items()} }")
    
    print("\n" + "-"*70)
    print("STEP 4: Continue Until Convergence")
    print("-"*70)
    
    # Use the DP algorithm
    final_V = dp.iterative_policy_evaluation(policy, gamma=0.9)
    print(f"Final V^π = { {s: f'{v:.3f}' for s, v in final_V.items()} }")
    
    print("\n" + "-"*70)
    print("INTERPRETATION")
    print("-"*70)
    
    print("\nThe value function tells us:")
    for state, value in final_V.items():
        print(f"  Starting from {state} and following policy π,")
        print(f"  the agent can expect {value:.2f} total discounted reward")
    
    return mdp, policy, final_V

# Run the demonstration
mdp, policy, V = demonstrate_policy_evaluation()
```

### 4.3 Policy Improvement Theorem

```python
def demonstrate_policy_improvement():
    """Demonstrate the policy improvement theorem"""
    print("="*70)
    print("POLICY IMPROVEMENT THEOREM DEMONSTRATION")
    print("="*70)
    
    # Create a simple MDP
    class ImprovementMDP:
        def __init__(self):
            self.states = ['A', 'B', 'C']
            self.actions = ['left', 'right']
            
            self.transitions = {
                ('A', 'left'): {'B': 1.0},
                ('A', 'right'): {'C': 1.0},
                ('B', 'left'): {'A': 1.0},
                ('B', 'right'): {'C': 1.0},
                ('C', 'left'): {'B': 1.0},
                ('C', 'right'): {'A': 1.0}
            }
            
            self.rewards = {
                ('A', 'left', 'B'): 1,
                ('A', 'right', 'C'): 2,
                ('B', 'left', 'A'): 3,
                ('B', 'right', 'C'): 4,
                ('C', 'left', 'B'): 5,
                ('C', 'right', 'A'): 6
            }
        
        def get_possible_actions(self, state):
            return [a for a in self.actions if (state, a) in self.transitions]
    
    mdp = ImprovementMDP()
    dp = DynamicProgramming(mdp)
    
    # Initial policy: always go left
    π = {
        'A': {'left': 1.0},
        'B': {'left': 1.0},
        'C': {'left': 1.0}
    }
    
    print("\nInitial Policy π (always go left):")
    for state, actions in π.items():
        print(f"  π({state}) = {actions}")
    
    print("\n" + "-"*70)
    print("STEP 1: Evaluate Initial Policy")
    print("-"*70)
    
    gamma = 0.9
    V_π = dp.iterative_policy_evaluation(π, gamma)
    
    print(f"\nValue function V^π:")
    for state, value in V_π.items():
        print(f"  V^π({state}) = {value:.3f}")
    
    print("\n" + "-"*70)
    print("STEP 2: Compute Q^π(s,a) for all state-action pairs")
    print("-"*70)
    
    Q_π = {}
    for state in mdp.states:
        for action in mdp.get_possible_actions(state):
            q_value = 0
            next_state_probs = mdp.transitions.get((state, action), {})
            
            for next_state, trans_prob in next_state_probs.items():
                reward = mdp.rewards.get((state, action, next_state), 0)
                q_value += trans_prob * (reward + gamma * V_π[next_state])
            
            Q_π[(state, action)] = q_value
            
            print(f"  Q^π({state}, {action}) = {q_value:.3f}")
    
    print("\n" + "-"*70)
    print("STEP 3: Create Greedy Policy π'")
    print("-"*70)
    
    π_prime = {}
    for state in mdp.states:
        valid_actions = mdp.get_possible_actions(state)
        
        if valid_actions:
            # Find action with maximum Q-value
            q_values = [Q_π[(state, a)] for a in valid_actions]
            max_q = max(q_values)
            best_actions = [a for a, q in zip(valid_actions, q_values) if q == max_q]
            
            # Deterministic greedy policy
            π_prime[state] = {best_actions[0]: 1.0}
            
            print(f"  At state {state}:")
            print(f"    Q-values: { {a: Q_π[(state, a)]:.3f} for a in valid_actions }")
            print(f"    Best action(s): {best_actions}")
            print(f"    π'({state}) = {best_actions[0]}")
        else:
            π_prime[state] = {}
    
    print("\n" + "-"*70)
    print("STEP 4: Verify Policy Improvement Theorem")
    print("-"*70)
    
    print("\nThe Policy Improvement Theorem states:")
    print("If Q^π(s, π'(s)) ≥ V^π(s) for all s, then V^π'(s) ≥ V^π(s) for all s")
    
    print("\nChecking condition:")
    for state in mdp.states:
        if state in π_prime and π_prime[state]:
            greedy_action = list(π_prime[state].keys())[0]
            Q_greedy = Q_π[(state, greedy_action)]
            V_current = V_π[state]
            
            condition_met = Q_greedy >= V_current
            symbol = "✓" if condition_met else "✗"
            
            print(f"  {symbol} State {state}: Q^π({state}, {greedy_action}) = {Q_greedy:.3f} ≥ V^π({state}) = {V_current:.3f}")
    
    print("\n" + "-"*70)
    print("STEP 5: Evaluate Improved Policy")
    print("-"*70)
    
    V_π_prime = dp.iterative_policy_evaluation(π_prime, gamma)
    
    print(f"\nValue function V^π':")
    for state, value in V_π_prime.items():
        print(f"  V^π'({state}) = {value:.3f}")
    
    print(f"\nValue function V^π:")
    for state, value in V_π.items():
        print(f"  V^π({state}) = {value:.3f}")
    
    print("\nImprovement:")
    for state in mdp.states:
        improvement = V_π_prime[state] - V_π[state]
        symbol = "↑" if improvement > 0 else ("↓" if improvement < 0 else "→")
        print(f"  State {state}: {V_π[state]:.3f} → {V_π_prime[state]:.3f} ({symbol}{abs(improvement):.3f})")
    
    return mdp, π, V_π, π_prime, V_π_prime
```

### 4.4 Complete Policy Iteration

```python
def complete_policy_iteration_example():
    """Complete example of policy iteration"""
    print("="*70)
    print("COMPLETE POLICY ITERATION EXAMPLE")
    print("="*70)
    
    # Create a grid world MDP
    class GridMDP:
        def __init__(self, rows=3, cols=3):
            self.rows = rows
            self.cols = cols
            self.states = [(r, c) for r in range(rows) for c in range(cols)]
            
            # Actions: 0=up, 1=right, 2=down, 3=left
            self.actions = [0, 1, 2, 3]
            
            # Special states
            self.goal = (rows-1, cols-1)
            self.trap = (1, 1)
            
            # Build transitions
            self.transitions = self._build_transitions()
            
            # Build rewards
            self.rewards = self._build_rewards()
        
        def _build_transitions(self):
            transitions = {}
            
            for state in self.states:
                r, c = state
                
                for action in self.actions:
                    next_state_probs = {}
                    
                    if state == self.goal or state == self.trap:
                        # Terminal states
                        next_state_probs[state] = 1.0
                    else:
                        # Movement with 80% success, 10% left, 10% right of intended
                        if action == 0:  # up
                            intended = (max(0, r-1), c)
                            left = (r, max(0, c-1))
                            right = (r, min(self.cols-1, c+1))
                        elif action == 1:  # right
                            intended = (r, min(self.cols-1, c+1))
                            left = (max(0, r-1), c)
                            right = (min(self.rows-1, r+1), c)
                        elif action == 2:  # down
                            intended = (min(self.rows-1, r+1), c)
                            left = (r, min(self.cols-1, c+1))
                            right = (r, max(0, c-1))
                        else:  # left
                            intended = (r, max(0, c-1))
                            left = (min(self.rows-1, r+1), c)
                            right = (max(0, r-1), c)
                        
                        next_state_probs[intended] = 0.8
                        next_state_probs[left] = 0.1
                        next_state_probs[right] = 0.1
                    
                    transitions[(state, action)] = next_state_probs
            
            return transitions
        
        def _build_rewards(self):
            rewards = {}
            
            for (state, action), next_states in self.transitions.items():
                for next_state, prob in next_states.items():
                    if next_state == self.goal:
                        reward = 10
                    elif next_state == self.trap:
                        reward = -10
                    else:
                        reward = -1  # Cost for each step
                    
                    rewards[(state, action, next_state)] = reward
            
            return rewards
        
        def get_possible_actions(self, state):
            return self.actions  # All actions always available
        
        def visualize(self, V=None, policy=None):
            """Visualize grid with values and/or policy"""
            import matplotlib.pyplot as plt
            
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Create grid
            for r in range(self.rows):
                for c in range(self.cols):
                    # Cell color
                    if (r, c) == self.goal:
                        color = 'lightgreen'
                    elif (r, c) == self.trap:
                        color = 'lightcoral'
                    else:
                        color = 'lightblue'
                    
                    rect = plt.Rectangle((c-0.5, r-0.5), 1, 1, 
                                       facecolor=color, edgecolor='black', linewidth=2)
                    ax.add_patch(rect)
                    
                    # Add value if provided
                    if V is not None and (r, c) in V:
                        value = V[(r, c)]
                        ax.text(c, r, f'{value:.1f}', 
                               ha='center', va='center', fontsize=12, fontweight='bold')
                    
                    # Add policy if provided
                    if policy is not None and (r, c) in policy:
                        action = list(policy[(r, c)].keys())[0] if policy[(r, c)] else None
                        if action is not None:
                            action_symbols = {0: '↑', 1: '→', 2: '↓', 3: '←'}
                            symbol = action_symbols.get(action, '?')
                            ax.text(c, r-0.3, symbol, ha='center', va='center', 
                                   fontsize=20, color='red')
            
            ax.set_xlim(-0.5, self.cols-0.5)
            ax.set_ylim(-0.5, self.rows-0.5)
            ax.set_aspect('equal')
            ax.invert_yaxis()  # So (0,0) is at top-left
            ax.set_xticks(range(self.cols))
            ax.set_yticks(range(self.rows))
            ax.set_xlabel('Column')
            ax.set_ylabel('Row')
            ax.set_title('Grid World MDP')
            ax.grid(True, alpha=0.3)
            
            # Legend
            legend_elements = [
                plt.Rectangle((0,0),1,1, facecolor='lightgreen', edgecolor='black', label='Goal (+10)'),
                plt.Rectangle((0,0),1,1, facecolor='lightcoral', edgecolor='black', label='Trap (-10)'),
                plt.Rectangle((0,0),1,1, facecolor='lightblue', edgecolor='black', label='Normal (-1 per step)')
            ]
            ax.legend(handles=legend_elements, loc='upper right')
            
            plt.tight_layout()
            plt.show()
    
    # Create MDP and DP solver
    mdp = GridMDP(rows=3, cols=3)
    dp = DynamicProgramming(mdp)
    
    print("Grid World MDP created:")
    print(f"  States: {mdp.rows} × {mdp.cols} = {len(mdp.states)}")
    print(f"  Actions: {len(mdp.actions)}")
    print(f"  Goal: {mdp.goal} (reward +10)")
    print(f"  Trap: {mdp.trap} (reward -10)")
    print(f"  Step cost: -1")
    
    print("\n" + "-"*70)
    print("INITIAL VISUALIZATION")
    print("-"*70)
    
    mdp.visualize()
    
    print("\n" + "-"*70)
    print("RUNNING POLICY ITERATION")
    print("-"*70)
    
    # Run policy iteration
    final_policy, final_V, policy_history, value_history = dp.policy_iteration(gamma=0.9)
    
    print("\n" + "-"*70)
    print("FINAL RESULTS")
    print("-"*70)
    
    print(f"\nOptimal Value Function:")
    for r in range(mdp.rows):
        row_vals = []
        for c in range(mdp.cols):
            val = final_V.get((r, c), 0)
            row_vals.append(f"{val:6.2f}")
        print("  " + " ".join(row_vals))
    
    print(f"\nOptimal Policy (arrows show best action):")
    mdp.visualize(V=final_V, policy=final_policy)
    
    print("\n" + "-"*70)
    print("POLICY EVOLUTION")
    print("-"*70)
    
    # Show how policy changed during iteration
    action_symbols = {0: '↑', 1: '→', 2: '↓', 3: '←'}
    
    for i, policy in enumerate(policy_history[:4]):  # Show first 4 iterations
        print(f"\nIteration {i}:")
        for r in range(mdp.rows):
            row_actions = []
            for c in range(mdp.cols):
                state = (r, c)
                if state in policy and policy[state]:
                    action = list(policy[state].keys())[0]
                    row_actions.append(action_symbols.get(action, '?'))
                else:
                    row_actions.append('·')
            print("  " + " ".join(row_actions))
    
    print("\n" + "-"*70)
    print("VALUE CONVERGENCE")
    print("-"*70)
    
    # Plot convergence
    import matplotlib.pyplot as plt
    
    # Calculate max value change per iteration
    max_deltas = []
    for i in range(1, len(value_history)):
        max_delta = 0
        for state in mdp.states:
            delta = abs(value_history[i][state] - value_history[i-1][state])
            max_delta = max(max_delta, delta)
        max_deltas.append(max_delta)
    
    plt.figure(figsize=(10, 5))
    plt.plot(max_deltas, 'b-o', linewidth=2, markersize=4)
    plt.yscale('log')
    plt.xlabel('Iteration')
    plt.ylabel('Max Value Change (log scale)')
    plt.title('Policy Iteration Convergence')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    print(f"\nConverged in {len(policy_history)-1} policy iterations")
    print(f"Final max value change: {max_deltas[-1]:.6f}")
    
    return mdp, dp, final_policy, final_V

# Run the example
grid_mdp, dp_solver, optimal_policy, optimal_values = complete_policy_iteration_example()
```

### 4.5 Value Iteration Details

```python
def value_iteration_deep_dive():
    """Deep dive into value iteration algorithm"""
    print("="*70)
    print("VALUE ITERATION DEEP DIVE")
    print("="*70)
    
    # Create a simple MDP for demonstration
    class SimpleMDP:
        def __init__(self):
            self.states = ['A', 'B']
            self.actions = ['stay', 'switch']
            
            self.transitions = {
                ('A', 'stay'): {'A': 1.0},
                ('A', 'switch'): {'B': 1.0},
                ('B', 'stay'): {'B': 1.0},
                ('B', 'switch'): {'A': 1.0}
            }
            
            self.rewards = {
                ('A', 'stay', 'A'): 1,
                ('A', 'switch', 'B'): 3,
                ('B', 'stay', 'B'): 2,
                ('B', 'switch', 'A'): 0
            }
        
        def get_possible_actions(self, state):
            return self.actions
    
    mdp = SimpleMDP()
    dp = DynamicProgramming(mdp)
    
    gamma = 0.9
    
    print("\nMDP Description:")
    print("  States: A, B")
    print("  Actions: stay, switch")
    print("  Discount factor γ = 0.9")
    
    print("\n" + "-"*70)
    print("INITIALIZATION")
    print("-"*70)
    
    # Initialize value function
    V = {state: 0 for state in mdp.states}
    print(f"V₀ = {V}")
    
    print("\n" + "-"*70)
    print("ITERATION 1")
    print("-"*70)
    
    V1 = {}
    for state in mdp.states:
        print(f"\nState {state}:")
        
        # Calculate Q-values for each action
        q_values = {}
        for action in mdp.actions:
            q = 0
            next_state_probs = mdp.transitions.get((state, action), {})
            
            for next_state, prob in next_state_probs.items():
                reward = mdp.rewards.get((state, action, next_state), 0)
                q += prob * (reward + gamma * V[next_state])
            
            q_values[action] = q
            print(f"  Q({state}, {action}) = {q:.3f}")
        
        # Take maximum
        best_action = max(q_values, key=q_values.get)
        best_value = q_values[best_action]
        V1[state] = best_value
        
        print(f"  max_a Q({state}, a) = {best_value:.3f} (action: {best_action})")
    
    print(f"\nV₁ = {V1}")
    
    print("\n" + "-"*70)
    print("ITERATION 2")
    print("-"*70)
    
    V2 = {}
    for state in mdp.states:
        print(f"\nState {state}:")
        
        q_values = {}
        for action in mdp.actions:
            q = 0
            next_state_probs = mdp.transitions.get((state, action), {})
            
            for next_state, prob in next_state_probs.items():
                reward = mdp.rewards.get((state, action, next_state), 0)
                q += prob * (reward + gamma * V1[next_state])
            
            q_values[action] = q
            print(f"  Q({state}, {action}) = {q:.3f}")
        
        best_action = max(q_values, key=q_values.get)
        best_value = q_values[best_action]
        V2[state] = best_value
        
        print(f"  max_a Q({state}, a) = {best_value:.3f} (action: {best_action})")
    
    print(f"\nV₂ = {V2}")
    
    print("\n" + "-"*70)
    print("CONTINUING TO CONVERGENCE")
    print("-"*70)
    
    # Run full value iteration
    optimal_policy, optimal_V, value_history, deltas = dp.value_iteration(gamma=0.9, theta=1e-6)
    
    print(f"\nConverged after {len(value_history)} iterations")
    print(f"Optimal value function: { {s: f'{v:.3f}' for s, v in optimal_V.items()} }")
    
    print(f"\nOptimal policy:")
    for state in mdp.states:
        action = list(optimal_policy[state].keys())[0] if optimal_policy[state] else None
        print(f"  π*({state}) = {action}")
    
    print("\n" + "-"*70)
    print("MATHEMATICAL INSIGHTS")
    print("-"*70)
    
    print("\nThe Bellman Optimality Equation:")
    print("  V*(s) = max_a Σ_s' P(s'|s,a) [R(s,a,s') + γV*(s')]")
    
    print("\nValue iteration update rule:")
    print("  V_{k+1}(s) = max_a Σ_s' P(s'|s,a) [R(s,a,s') + γV_k(s')]")
    
    print("\nKey properties:")
    print("  1. Contraction mapping: Guarantees convergence")
    print("  2. Monotonic improvement: V_{k+1}(s) ≥ V_k(s) for all s")
    print("  3. Finds optimal value function V*")
    
    print("\n" + "-"*70)
    print("CONVERGENCE PLOT")
    print("-"*70)
    
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(12, 5))
    
    # Plot value evolution
    plt.subplot(1, 2, 1)
    iterations = range(len(value_history))
    
    for state in mdp.states:
        values = [vh[state] for vh in value_history]
        plt.plot(iterations, values, 'o-', linewidth=2, markersize=4, label=f'State {state}')
    
    plt.xlabel('Iteration')
    plt.ylabel('State Value')
    plt.title('Value Iteration Convergence')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot deltas
    plt.subplot(1, 2, 2)
    plt.plot(range(1, len(deltas)+1), deltas, 'r-o', linewidth=2, markersize=4)
    plt.yscale('log')
    plt.xlabel('Iteration')
    plt.ylabel('Max Delta (log scale)')
    plt.title('Convergence Rate')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return mdp, optimal_V, optimal_policy, value_history, deltas
```

### 4.6 Chapter Project: Solve the Frozen Lake

```python
def frozen_lake_dp_project():
    """Dynamic Programming solution for Frozen Lake environment"""
    print("="*70)
    print("FROZEN LAKE DYNAMIC PROGRAMMING PROJECT")
    print("="*70)
    
    try:
        import gymnasium as gym
        gym_available = True
    except ImportError:
        print("gymnasium not available. Installing...")
        import subprocess
        import sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "gymnasium"])
        import gymnasium as gym
        gym_available = True
    
    if not gym_available:
        print("Could not import gymnasium. Using custom implementation.")
        return
    
    print("\n1. Creating Frozen Lake Environment...")
    
    # Create environment
    env = gym.make('FrozenLake-v1', map_name="4x4", is_slippery=True)
    
    print(f"   State space size: {env.observation_space.n}")
    print(f"   Action space size: {env.action_space.n}")
    
    # Extract MDP from environment
    print("\n2. Extracting MDP parameters...")
    
    # Note: In practice, we'd need to estimate P and R from the environment
    # For this demo, we'll create a simplified MDP
    
    class FrozenLakeMDP:
        def __init__(self, env):
            self.env = env
            self.n_states = env.observation_space.n
            self.n_actions = env.action_space.n
            
            # We'll estimate transition probabilities by sampling
            print("   Estimating transition probabilities...")
            self.transitions = self._estimate_transitions(samples_per_state=1000)
            
            print("   Estimating reward function...")
            self.rewards = self._estimate_rewards(samples_per_state=1000)
            
            # States are just integers 0..n_states-1
            self.states = list(range(self.n_states))
            self.actions = list(range(self.n_actions))
        
        def _estimate_transitions(self, samples_per_state=100):
            """Estimate transition probabilities by sampling"""
            transitions = {}
            
            for s in range(self.n_states):
                for a in range(self.n_actions):
                    next_state_counts = {}
                    
                    # Reset to specific state (requires custom reset)
                    # For simplicity, we'll sample from the environment
                    env_copy = gym.make('FrozenLake-v1', map_name="4x4", is_slippery=True)
                    
                    # Sample transitions
                    for _ in range(samples_per_state):
                        # We need to set the state - in real implementation use env.unwrapped
                        # For now, we'll use a simpler approach
                        env_copy.reset()
                        # This is simplified - real implementation would use env.unwrapped.set_state()
                        pass
                    
                    # Simplified: assume deterministic transitions for demo
                    # In real DP, you need the exact model
                    transitions[(s, a)] = {(s+1) % self.n_states: 1.0}
            
            return transitions
        
        def _estimate_rewards(self, samples_per_state=100):
            """Estimate reward function by sampling"""
            rewards = {}
            
            # Simplified: FrozenLake gives reward 1 for reaching goal, 0 otherwise
            for s in range(self.n_states):
                for a in range(self.n_actions):
                    for s_prime in range(self.n_states):
                        # Goal is state 15 in 4x4 map
                        if s_prime == 15:
                            reward = 1.0
                        else:
                            reward = 0.0
                        
                        rewards[(s, a, s_prime)] = reward
            
            return rewards
        
        def get_possible_actions(self, state):
            return self.actions
    
    # Create MDP
    mdp = FrozenLakeMDP(env)
    
    print("\n3. Running Dynamic Programming...")
    
    # Since we don't have exact model, we'll use a simpler approach
    # In real DP, you need the exact transition probabilities
    
    print("   Note: For exact DP solution, we need the complete transition model.")
    print("   In practice, Frozen Lake is slippery (non-deterministic),")
    print("   so we need to know the exact probabilities.")
    
    print("\n   Creating simplified deterministic version...")
    
    # Create a deterministic version for demonstration
    class DeterministicFrozenLake:
        def __init__(self, size=4):
            self.size = size
            self.n_states = size * size
            self.states = list(range(self.n_states))
            self.actions = [0, 1, 2, 3]  # 0: left, 1: down, 2: right, 3: up
            
            # Build deterministic transitions
            self.transitions = self._build_transitions()
            self.rewards = self._build_rewards()
        
        def _build_transitions(self):
            transitions = {}
            
            for s in self.states:
                row = s // self.size
                col = s % self.size
                
                for a in self.actions:
                    next_state_probs = {}
                    
                    if a == 0:  # left
                        new_col = max(0, col - 1)
                        new_state = row * self.size + new_col
                    elif a == 1:  # down
                        new_row = min(self.size - 1, row + 1)
                        new_state = new_row * self.size + col
                    elif a == 2:  # right
                        new_col = min(self.size - 1, col + 1)
                        new_state = row * self.size + new_col
                    else:  # up
                        new_row = max(0, row - 1)
                        new_state = new_row * self.size + col
                    
                    next_state_probs[new_state] = 1.0
                    transitions[(s, a)] = next_state_probs
            
            return transitions
        
        def _build_rewards(self):
            rewards = {}
            goal_state = self.n_states - 1  # Bottom-right corner
            hole_states = [5, 7, 11, 12]  # Example hole positions for 4x4
            
            for (s, a), next_states in self.transitions.items():
                for s_prime, prob in next_states.items():
                    if s_prime == goal_state:
                        reward = 1.0
                    elif s_prime in hole_states:
                        reward = -1.0
                    else:
                        reward = 0.0
                    
                    rewards[(s, a, s_prime)] = reward
            
            return rewards
        
        def get_possible_actions(self, state):
            return self.actions
        
        def visualize_policy(self, policy, title="Policy"):
            """Visualize policy on grid"""
            import matplotlib.pyplot as plt
            import numpy as np
            
            action_symbols = {0: '←', 1: '↓', 2: '→', 3: '↑'}
            
            grid = np.full((self.size, self.size), '', dtype=object)
            
            for s in self.states:
                row = s // self.size
                col = s % self.size
                
                if s in policy and policy[s]:
                    action = list(policy[s].keys())[0]
                    grid[row, col] = action_symbols.get(action, '?')
                else:
                    grid[row, col] = '·'
            
            # Mark goal and holes
            goal_state = self.n_states - 1
            goal_row, goal_col = goal_state // self.size, goal_state % self.size
            grid[goal_row, goal_col] = 'G'
            
            hole_states = [5, 7, 11, 12]
            for hs in hole_states:
                hr, hc = hs // self.size, hs % self.size
                grid[hr, hc] = 'H'
            
            # Start state
            grid[0, 0] = 'S'
            
            # Plot
            fig, ax = plt.subplots(figsize=(8, 8))
            
            # Create grid lines
            for i in range(self.size + 1):
                ax.axhline(i - 0.5, color='black', linewidth=2)
                ax.axvline(i - 0.5, color='black', linewidth=2)
            
            # Add text
            for i in range(self.size):
                for j in range(self.size):
                    ax.text(j, i, grid[i, j], ha='center', va='center', 
                           fontsize=20, fontweight='bold')
            
            ax.set_xlim(-0.5, self.size - 0.5)
            ax.set_ylim(-0.5, self.size - 0.5)
            ax.invert_yaxis()
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title)
            
            # Add legend
            legend_text = "S: Start, G: Goal, H: Hole, Arrows: Optimal action"
            ax.text(0.5, -0.1, legend_text, transform=ax.transAxes,
                   ha='center', fontsize=10)
            
            plt.tight_layout()
            plt.show()
    
    print("\n4. Creating and solving deterministic version...")
    det_mdp = DeterministicFrozenLake(size=4)
    dp = DynamicProgramming(det_mdp)
    
    # Run value iteration
    optimal_policy, optimal_V, value_history, deltas = dp.value_iteration(gamma=0.9)
    
    print(f"\n5. Results:")
    print(f"   Number of iterations: {len(value_history)}")
    print(f"   Optimal value at start state: {optimal_V.get(0, 0):.3f}")
    
    print("\n6. Visualizing optimal policy...")
    det_mdp.visualize_policy(optimal_policy, title="Optimal Policy (Deterministic)")
    
    print("\n7. Testing policy in actual environment...")
    
    # Test in stochastic environment
    def test_policy_in_env(policy, n_episodes=100):
        env = gym.make('FrozenLake-v1', map_name="4x4", is_slippery=True, render_mode=None)
        
        successes = 0
        total_rewards = []
        
        for episode in range(n_episodes):
            state, _ = env.reset()
            total_reward = 0
            done = False
            
            while not done:
                # Get action from policy
                if state in policy and policy[state]:
                    action = list(policy[state].keys())[0]
                else:
                    action = env.action_space.sample()
                
                # Take action
                state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                total_reward += reward
            
            if reward == 1.0:  # Reached goal
                successes += 1
            
            total_rewards.append(total_reward)
        
        success_rate = successes / n_episodes
        avg_reward = sum(total_rewards) / n_episodes
        
        print(f"   Success rate: {success_rate:.1%} ({successes}/{n_episodes})")
        print(f"   Average reward: {avg_reward:.3f}")
        
        return success_rate, avg_reward
    
    print("\n   Testing deterministic policy in slippery environment:")
    success_rate, avg_reward = test_policy_in_env(optimal_policy, n_episodes=1000)
    
    print("\n" + "="*70)
    print("KEY INSIGHTS")
    print("="*70)
    
    print("\n1. Dynamic Programming requires a complete model:")
    print("   - Need exact P(s'|s,a) and R(s,a,s')")
    print("   - Not practical for unknown environments")
    
    print("\n2. Value Iteration vs Policy Iteration:")
    print("   - Value iteration: Updates values directly")
    print("   - Policy iteration: Alternates evaluation and improvement")
    print("   - Both converge to optimal solution with complete model")
    
    print("\n3. Limitations in practice:")
    print("   - Need to know environment dynamics exactly")
    print("   - Doesn't work for large state spaces (curse of dimensionality)")
    print("   - Deterministic solutions may fail in stochastic environments")
    
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    
    print("\nIn next chapters, we'll learn model-free methods:")
    print("1. Monte Carlo: Learn from complete episodes")
    print("2. Temporal Difference: Learn from incomplete episodes")
    print("3. Q-learning: Learn optimal policy without model")
    
    return det_mdp, optimal_policy, optimal_V, success_rate

# Run the project
if __name__ == "__main__":
    frozen_lake_mdp, policy, values, success = frozen_lake_dp_project()
```

**Chapter 4 Key Takeaways:**
- Dynamic Programming requires complete knowledge of the environment
- Policy Iteration alternates between evaluation and improvement
- Value Iteration directly updates the value function
- Both methods guarantee convergence to optimal policy
- DP is powerful for planning but impractical for large/unknown environments

---
