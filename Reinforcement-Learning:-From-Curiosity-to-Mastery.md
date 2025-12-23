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

# **Reinforcement Learning: From Curiosity to Mastery**
## **A Complete Beginner's Guide**

*Continuing from Chapter 4...*

---

## **PART II: CLASSICAL METHODS - LEARNING BY INTERACTION**

### **CHAPTER 5: Monte Carlo Methods: Learning from Experience**

#### **5.1 The Essence of Monte Carlo Learning**

**Analogy: Learning to Bake Without a Recipe**
Imagine learning to bake cookies through trial and error:
- **DP approach:** Read all baking theory first, calculate exact oven times
- **MC approach:** Actually bake cookies, taste them, learn what works

**Monte Carlo Principle:** Learn from complete episodes of experience.

```python
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

class MonteCarloLearning:
    """Monte Carlo methods for RL"""
    
    def __init__(self, env, gamma=0.9):
        self.env = env
        self.gamma = gamma
        
        # Initialize value function and returns
        self.V = defaultdict(float)  # State values
        self.returns = defaultdict(list)  # Returns for each state
        
    def generate_episode(self, policy):
        """Generate an episode following policy"""
        episode = []
        state = self.env.reset()
        done = False
        
        while not done:
            # Get action from policy
            if isinstance(policy, dict):
                # Deterministic policy
                action = policy[state]
            else:
                # Stochastic policy function
                action = policy(state)
            
            # Take action
            next_state, reward, done = self.env.step(action)
            
            # Store transition
            episode.append((state, action, reward))
            state = next_state
        
        return episode
    
    def first_visit_mc_prediction(self, policy, num_episodes=1000):
        """
        First-visit MC prediction
        Average returns following first visit to each state
        """
        for episode_num in range(num_episodes):
            # Generate episode
            episode = self.generate_episode(policy)
            states_in_episode = [step[0] for step in episode]
            rewards = [step[2] for step in episode]
            
            # Calculate returns
            G = 0
            visited_states = set()
            
            # Work backwards through episode
            for t in reversed(range(len(episode))):
                state, action, reward = episode[t]
                
                # Update return
                G = self.gamma * G + reward
                
                # First-visit: only update if state not visited earlier in episode
                if state not in visited_states:
                    visited_states.add(state)
                    self.returns[state].append(G)
                    self.V[state] = np.mean(self.returns[state])
            
            if (episode_num + 1) % 100 == 0:
                print(f"Episode {episode_num + 1}/{num_episodes}")
        
        return self.V
    
    def every_visit_mc_prediction(self, policy, num_episodes=1000):
        """
        Every-visit MC prediction
        Average returns following every visit to each state
        """
        for episode_num in range(num_episodes):
            episode = self.generate_episode(policy)
            rewards = [step[2] for step in episode]
            
            # Calculate returns
            G = 0
            
            # Work backwards
            for t in reversed(range(len(episode))):
                state, action, reward = episode[t]
                
                # Update return
                G = self.gamma * G + reward
                
                # Every-visit: update on every visit
                self.returns[state].append(G)
                self.V[state] = np.mean(self.returns[state])
        
        return self.V
    
    def mc_exploring_starts(self, num_episodes=10000, epsilon=0.1):
        """
        Monte Carlo with Exploring Starts
        For control (finding optimal policy)
        """
        # Initialize Q-function and policy
        Q = defaultdict(lambda: np.zeros(self.env.action_space.n))
        policy = defaultdict(lambda: np.random.randint(self.env.action_space.n))
        
        # Keep track of returns
        returns = defaultdict(list)
        
        for episode_num in range(num_episodes):
            # Exploring start: random initial state-action pair
            state = self.env.reset()
            
            # Generate episode with exploring starts
            episode = []
            done = False
            
            while not done:
                # Epsilon-greedy action selection
                if np.random.random() < epsilon:
                    action = np.random.randint(self.env.action_space.n)
                else:
                    action = np.argmax(Q[state])
                
                next_state, reward, done = self.env.step(action)
                episode.append((state, action, reward))
                state = next_state
            
            # Process episode
            G = 0
            visited_state_actions = set()
            
            # Work backwards through episode
            for t in reversed(range(len(episode))):
                state, action, reward = episode[t]
                G = self.gamma * G + reward
                
                # First-visit for state-action pairs
                if (state, action) not in visited_state_actions:
                    visited_state_actions.add((state, action))
                    returns[(state, action)].append(G)
                    Q[state][action] = np.mean(returns[(state, action)])
                    
                    # Update policy (greedy)
                    policy[state] = np.argmax(Q[state])
        
        return policy, Q
```

#### **5.2 MC Prediction: Estimating Value Functions**

**First-Visit vs Every-Visit MC:**

```python
def compare_mc_methods():
    """Compare first-visit and every-visit MC"""
    # Simple environment
    class SimpleEnv:
        def __init__(self):
            self.states = ['A', 'B', 'C', 'Terminal']
            self.current_state = 'A'
        
        def reset(self):
            self.current_state = 'A'
            return self.current_state
        
        def step(self, action):
            """Simple deterministic transitions"""
            transitions = {
                'A': {'right': 'B', 'down': 'C'},
                'B': {'right': 'Terminal', 'down': 'C'},
                'C': {'right': 'Terminal', 'up': 'A'},
                'Terminal': {}
            }
            
            if self.current_state == 'Terminal':
                return self.current_state, 0, True
            
            # Simple deterministic policy: always go right
            action = 'right'
            next_state = transitions[self.current_state][action]
            
            # Rewards
            rewards = {
                ('A', 'right', 'B'): 1,
                ('B', 'right', 'Terminal'): 10,
                ('C', 'right', 'Terminal'): 5
            }
            
            reward = rewards.get((self.current_state, action, next_state), 0)
            self.current_state = next_state
            
            done = (next_state == 'Terminal')
            return next_state, reward, done
    
    env = SimpleEnv()
    mc = MonteCarloLearning(env, gamma=0.9)
    
    # Fixed policy: always go right
    policy = {'A': 'right', 'B': 'right', 'C': 'right'}
    
    print("="*60)
    print("COMPARING MONTE CARLO PREDICTION METHODS")
    print("="*60)
    
    # First-visit MC
    print("\n1. First-Visit MC Prediction:")
    V_first_visit = mc.first_visit_mc_prediction(policy, num_episodes=1000)
    print(f"   V(A) = {V_first_visit.get('A', 0):.3f}")
    print(f"   V(B) = {V_first_visit.get('B', 0):.3f}")
    print(f"   V(C) = {V_first_visit.get('C', 0):.3f}")
    
    # Reset for every-visit
    mc.V = defaultdict(float)
    mc.returns = defaultdict(list)
    
    # Every-visit MC
    print("\n2. Every-Visit MC Prediction:")
    V_every_visit = mc.every_visit_mc_prediction(policy, num_episodes=1000)
    print(f"   V(A) = {V_every_visit.get('A', 0):.3f}")
    print(f"   V(B) = {V_every_visit.get('B', 0):.3f}")
    print(f"   V(C) = {V_every_visit.get('C', 0):.3f}")
    
    # Theoretical values (for comparison)
    print("\n3. Theoretical Values (for comparison):")
    print("   From A: A→B (1) then B→Terminal (10)")
    print("   Return = 1 + 0.9×10 = 10.0")
    print("   From B: B→Terminal (10)")
    print("   Return = 10.0")
    print("   From C: C→Terminal (5)")
    print("   Return = 5.0")
    
    return V_first_visit, V_every_visit

# Run comparison
V_first, V_every = compare_mc_methods()
```

#### **5.3 MC Control: Finding Optimal Policies**

**On-Policy vs Off-Policy Learning:**

```python
class MonteCarloControl:
    """Monte Carlo control methods"""
    
    def __init__(self, env, gamma=0.9):
        self.env = env
        self.gamma = gamma
        self.n_actions = env.action_space.n
        
    def create_epsilon_greedy_policy(self, Q, epsilon):
        """Create epsilon-greedy policy based on Q-values"""
        def policy(state):
            if np.random.random() < epsilon:
                # Explore: random action
                return np.random.randint(self.n_actions)
            else:
                # Exploit: best action
                return np.argmax(Q[state])
        return policy
    
    def on_policy_mc_control(self, num_episodes=10000, epsilon=0.1):
        """
        On-policy MC control with epsilon-greedy policy
        """
        # Initialize
        Q = defaultdict(lambda: np.zeros(self.n_actions))
        returns = defaultdict(list)
        
        # Create initial policy
        policy = self.create_epsilon_greedy_policy(Q, epsilon)
        
        # Track performance
        rewards_history = []
        
        for episode_num in range(num_episodes):
            # Generate episode
            episode = []
            state = self.env.reset()
            done = False
            
            while not done:
                action = policy(state)
                next_state, reward, done = self.env.step(action)
                episode.append((state, action, reward))
                state = next_state
            
            # Calculate returns and update Q-values
            G = 0
            visited_state_actions = set()
            
            # Work backwards through episode
            for t in reversed(range(len(episode))):
                state, action, reward = episode[t]
                G = self.gamma * G + reward
                
                # First-visit MC
                if (state, action) not in visited_state_actions:
                    visited_state_actions.add((state, action))
                    returns[(state, action)].append(G)
                    Q[state][action] = np.mean(returns[(state, action)])
            
            # Track performance
            total_reward = sum([step[2] for step in episode])
            rewards_history.append(total_reward)
            
            # Decay epsilon over time
            epsilon = max(0.01, epsilon * 0.995)
            
            if (episode_num + 1) % 1000 == 0:
                avg_reward = np.mean(rewards_history[-1000:])
                print(f"Episode {episode_num + 1}: Avg reward (last 1000) = {avg_reward:.2f}")
        
        # Extract deterministic policy from Q-values
        deterministic_policy = {}
        for state in Q:
            deterministic_policy[state] = np.argmax(Q[state])
        
        return deterministic_policy, Q, rewards_history
    
    def off_policy_mc_control(self, num_episodes=10000, epsilon=0.1):
        """
        Off-policy MC control using importance sampling
        Target policy: greedy
        Behavior policy: epsilon-greedy
        """
        # Initialize Q-function
        Q = defaultdict(lambda: np.zeros(self.n_actions))
        C = defaultdict(float)  # Cumulative sum of weights
        
        # Behavior policy (epsilon-greedy)
        def behavior_policy(state):
            if np.random.random() < epsilon:
                return np.random.randint(self.n_actions)
            else:
                return np.argmax(Q[state])
        
        # Target policy (greedy)
        def target_policy(state):
            return np.argmax(Q[state])
        
        rewards_history = []
        
        for episode_num in range(num_episodes):
            # Generate episode using behavior policy
            episode = []
            state = self.env.reset()
            done = False
            
            while not done:
                action = behavior_policy(state)
                next_state, reward, done = self.env.step(action)
                episode.append((state, action, reward))
                state = next_state
            
            # Calculate importance sampling weights
            G = 0
            W = 1.0  # Importance sampling ratio
            
            # Work backwards through episode
            for t in reversed(range(len(episode))):
                state, action, reward = episode[t]
                G = self.gamma * G + reward
                
                # Update cumulative sum
                C[(state, action)] += W
                
                # Update Q-value
                Q[state][action] += (W / C[(state, action)]) * (G - Q[state][action])
                
                # If action not greedy under target policy, break
                if action != target_policy(state):
                    break
                
                # Update importance sampling ratio
                # For greedy target policy: probability = 1
                # For epsilon-greedy behavior policy:
                # P(action|state) = 1 - epsilon + epsilon/n_actions for greedy action
                behavior_prob = 1 - epsilon + epsilon/self.n_actions
                W = W * (1.0 / behavior_prob)
            
            # Track performance
            total_reward = sum([step[2] for step in episode])
            rewards_history.append(total_reward)
            
            # Decay epsilon
            epsilon = max(0.01, epsilon * 0.995)
        
        # Extract deterministic policy
        deterministic_policy = {}
        for state in Q:
            deterministic_policy[state] = np.argmax(Q[state])
        
        return deterministic_policy, Q, rewards_history
```

#### **5.4 Blackjack: A Classic MC Example**

```python
class BlackjackEnvironment:
    """Blackjack environment for Monte Carlo learning"""
    
    def __init__(self):
        self.reset()
        
    def reset(self):
        """Reset game"""
        self.player_hand = []
        self.dealer_hand = []
        
        # Deal initial cards
        self.player_hand.append(self._draw_card())
        self.dealer_hand.append(self._draw_card())
        self.player_hand.append(self._draw_card())
        self.dealer_hand.append(self._draw_card())
        
        self.done = False
        return self._get_state()
    
    def _draw_card(self):
        """Draw a card (1-13, face cards = 10)"""
        card = min(10, np.random.randint(1, 14))
        return card
    
    def _get_state(self):
        """Get current state"""
        player_sum = sum(self.player_hand)
        usable_ace = 1 in self.player_hand and player_sum <= 11
        dealer_card = self.dealer_hand[0]  # Only first card is visible
        
        return (player_sum, usable_ace, dealer_card)
    
    def step(self, action):
        """
        Take action
        0: stick (stop)
        1: hit (draw another card)
        """
        if action == 0:  # stick
            self.done = True
            
            # Dealer's turn
            while sum(self.dealer_hand) < 17:
                self.dealer_hand.append(self._draw_card())
            
            # Determine winner
            player_sum = sum(self.player_hand)
            dealer_sum = sum(self.dealer_hand)
            
            if player_sum > 21:  # Player bust
                reward = -1
            elif dealer_sum > 21:  # Dealer bust
                reward = 1
            elif player_sum > dealer_sum:  # Player wins
                reward = 1
            elif player_sum < dealer_sum:  # Dealer wins
                reward = -1
            else:  # Tie
                reward = 0
                
        else:  # hit
            self.player_hand.append(self._draw_card())
            player_sum = sum(self.player_hand)
            
            if player_sum > 21:  # Bust
                self.done = True
                reward = -1
            else:
                reward = 0
        
        return self._get_state(), reward, self.done
    
    def get_possible_actions(self):
        """Get valid actions"""
        return [0, 1]  # Always can stick or hit
    
    def simulate_episode(self, policy):
        """Simulate one episode following policy"""
        state = self.reset()
        episode = []
        done = False
        
        while not done:
            # Get action from policy
            if isinstance(policy, dict):
                action = policy.get(state, 0)  # Default to stick
            else:
                action = policy(state)
            
            # Take action
            next_state, reward, done = self.step(action)
            episode.append((state, action, reward))
            state = next_state
        
        return episode

def blackjack_monte_carlo_experiment():
    """Complete Blackjack MC experiment"""
    print("="*70)
    print("BLACKJACK MONTE CARLO EXPERIMENT")
    print("="*70)
    
    # Create environment
    env = BlackjackEnvironment()
    
    print("\n1. Initializing Monte Carlo Learning...")
    mc = MonteCarloLearning(env, gamma=1.0)  # No discount for episodic tasks
    
    # Define a simple policy: stick on 20 or 21, otherwise hit
    def simple_policy(state):
        player_sum, usable_ace, dealer_card = state
        if player_sum >= 20:
            return 0  # stick
        else:
            return 1  # hit
    
    print("\n2. Running First-Visit MC Prediction...")
    V = mc.first_visit_mc_prediction(simple_policy, num_episodes=50000)
    
    print("\n3. Value Function Results:")
    
    # Extract values for visualization
    player_sums = list(range(12, 22))
    dealer_cards = list(range(1, 11))
    
    # Create heatmap data
    data_no_ace = np.zeros((len(player_sums), len(dealer_cards)))
    data_ace = np.zeros((len(player_sums), len(dealer_cards)))
    
    for i, p_sum in enumerate(player_sums):
        for j, d_card in enumerate(dealer_cards):
            # Without usable ace
            state = (p_sum, False, d_card)
            data_no_ace[i, j] = V.get(state, 0)
            
            # With usable ace
            state = (p_sum, True, d_card)
            data_ace[i, j] = V.get(state, 0)
    
    # Plot heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # No usable ace
    im1 = axes[0].imshow(data_no_ace, cmap='RdYlGn', aspect='auto')
    axes[0].set_title('Value Function: No Usable Ace')
    axes[0].set_xlabel('Dealer Showing')
    axes[0].set_ylabel('Player Sum')
    axes[0].set_xticks(range(len(dealer_cards)))
    axes[0].set_xticklabels(dealer_cards)
    axes[0].set_yticks(range(len(player_sums)))
    axes[0].set_yticklabels(player_sums)
    plt.colorbar(im1, ax=axes[0])
    
    # Add value annotations
    for i in range(len(player_sums)):
        for j in range(len(dealer_cards)):
            axes[0].text(j, i, f'{data_no_ace[i, j]:.1f}', 
                       ha='center', va='center', color='black')
    
    # With usable ace
    im2 = axes[1].imshow(data_ace, cmap='RdYlGn', aspect='auto')
    axes[1].set_title('Value Function: With Usable Ace')
    axes[1].set_xlabel('Dealer Showing')
    axes[1].set_ylabel('Player Sum')
    axes[1].set_xticks(range(len(dealer_cards)))
    axes[1].set_xticklabels(dealer_cards)
    axes[1].set_yticks(range(len(player_sums)))
    axes[1].set_yticklabels(player_sums)
    plt.colorbar(im2, ax=axes[1])
    
    # Add value annotations
    for i in range(len(player_sums)):
        for j in range(len(dealer_cards)):
            axes[1].text(j, i, f'{data_ace[i, j]:.1f}', 
                       ha='center', va='center', color='black')
    
    plt.tight_layout()
    plt.show()
    
    print("\n4. Finding Optimal Policy with MC Control...")
    
    # Convert environment to standard interface
    class StandardBlackjack:
        def __init__(self):
            self.env = BlackjackEnvironment()
            self.action_space = type('ActionSpace', (), {'n': 2})()
            self.observation_space = None
        
        def reset(self):
            return self.env.reset()
        
        def step(self, action):
            return self.env.step(action)
    
    std_env = StandardBlackjack()
    mc_control = MonteCarloControl(std_env, gamma=1.0)
    
    print("   Running on-policy MC control...")
    policy, Q, rewards = mc_control.on_policy_mc_control(num_episodes=100000, epsilon=0.1)
    
    # Extract optimal policy for visualization
    optimal_policy_no_ace = np.zeros((len(player_sums), len(dealer_cards)))
    optimal_policy_ace = np.zeros((len(player_sums), len(dealer_cards)))
    
    for i, p_sum in enumerate(player_sums):
        for j, d_card in enumerate(dealer_cards):
            # Without usable ace
            state = (p_sum, False, d_card)
            optimal_policy_no_ace[i, j] = policy.get(state, 0)
            
            # With usable ace
            state = (p_sum, True, d_card)
            optimal_policy_ace[i, j] = policy.get(state, 0)
    
    # Plot optimal policies
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # No usable ace
    im1 = axes[0].imshow(optimal_policy_no_ace, cmap='coolwarm', aspect='auto', vmin=0, vmax=1)
    axes[0].set_title('Optimal Policy: No Usable Ace (0=Stick, 1=Hit)')
    axes[0].set_xlabel('Dealer Showing')
    axes[0].set_ylabel('Player Sum')
    axes[0].set_xticks(range(len(dealer_cards)))
    axes[0].set_xticklabels(dealer_cards)
    axes[0].set_yticks(range(len(player_sums)))
    axes[0].set_yticklabels(player_sums)
    plt.colorbar(im1, ax=axes[0], ticks=[0, 1])
    
    # With usable ace
    im2 = axes[1].imshow(optimal_policy_ace, cmap='coolwarm', aspect='auto', vmin=0, vmax=1)
    axes[1].set_title('Optimal Policy: With Usable Ace (0=Stick, 1=Hit)')
    axes[1].set_xlabel('Dealer Showing')
    axes[1].set_ylabel('Player Sum')
    axes[1].set_xticks(range(len(dealer_cards)))
    axes[1].set_xticklabels(dealer_cards)
    axes[1].set_yticks(range(len(player_sums)))
    axes[1].set_yticklabels(player_sums)
    plt.colorbar(im2, ax=axes[1], ticks=[0, 1])
    
    plt.tight_layout()
    plt.show()
    
    print("\n5. Performance Analysis:")
    print(f"   Final 1000 episodes average reward: {np.mean(rewards[-1000:]):.3f}")
    print(f"   Best single episode reward: {np.max(rewards)}")
    
    # Plot learning curve
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(rewards, alpha=0.5)
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title('Learning Curve (Raw)')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    window_size = 1000
    moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
    plt.plot(moving_avg)
    plt.xlabel('Episode')
    plt.ylabel('Average Reward (1000-episode window)')
    plt.title('Smoothed Learning Curve')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\n" + "="*70)
    print("KEY INSIGHTS FROM BLACKJACK")
    print("="*70)
    
    print("\n1. With usable ace:")
    print("   - Can hit more aggressively (ace can be 1 or 11)")
    print("   - Optimal to hit on lower sums")
    
    print("\n2. Without usable ace:")
    print("   - More conservative strategy")
    print("   - Stick earlier to avoid busting")
    
    print("\n3. Against high dealer cards (7-10):")
    print("   - More aggressive hitting")
    print("   - Need higher total to compete")
    
    print("\n4. Monte Carlo strengths:")
    print("   - Learns from actual experience")
    print("   - No model needed")
    print("   - Handles stochastic environments")
    
    return env, V, policy, Q, rewards

# Run the Blackjack experiment
blackjack_env, V_values, optimal_policy, Q_values, reward_history = blackjack_monte_carlo_experiment()
```

#### **5.5 Importance Sampling for Off-Policy Learning**

```python
def importance_sampling_demo():
    """Demonstrate importance sampling for off-policy MC"""
    print("="*70)
    print("IMPORTANCE SAMPLING DEMONSTRATION")
    print("="*70)
    
    # Simple environment with two actions
    class SimpleImportanceEnv:
        def __init__(self):
            self.states = ['s1', 's2', 's3']
            self.actions = [0, 1]  # 0=left, 1=right
        
        def reset(self):
            self.state = 's1'
            return self.state
        
        def step(self, action):
            transitions = {
                ('s1', 0): ('s2', 1),   # left gives +1
                ('s1', 1): ('s3', 10),  # right gives +10 (better!)
                ('s2', 0): ('s3', 2),
                ('s2', 1): ('s1', 1),
                ('s3', 0): ('s1', 0),
                ('s3', 1): ('s2', 0)
            }
            
            if (self.state, action) in transitions:
                next_state, reward = transitions[(self.state, action)]
            else:
                next_state, reward = self.state, 0
            
            self.state = next_state
            done = False
            return next_state, reward, done
    
    env = SimpleImportanceEnv()
    
    print("\n1. Understanding the Problem:")
    print("   Target policy π: always choose action 1 (right)")
    print("   Behavior policy b: choose action 0 with 0.8 prob, action 1 with 0.2 prob")
    print("   We want to learn Q^π from episodes generated by b")
    
    print("\n2. Importance Sampling Ratio:")
    print("   Weight = Π_{k=t}^{T-1} [π(A_k|S_k) / b(A_k|S_k)]")
    print("   For deterministic π and stochastic b:")
    print("   - If π would choose same action as b: weight increases")
    print("   - If π would choose different action: weight = 0")
    
    print("\n3. Implementation:")
    
    # Target policy (deterministic, always choose action 1)
    def target_policy(state):
        return 1
    
    # Behavior policy (stochastic)
    def behavior_policy(state):
        return np.random.choice([0, 1], p=[0.8, 0.2])
    
    # Generate episode with behavior policy
    def generate_episode_with_policy(policy):
        episode = []
        state = env.reset()
        done = False
        
        while not done and len(episode) < 10:  # Limit steps
            action = policy(state)
            next_state, reward, done = env.step(action)
            episode.append((state, action, reward))
            state = next_state
        
        return episode
    
    print("\n4. Example Episode from Behavior Policy:")
    episode = generate_episode_with_policy(behavior_policy)
    for i, (state, action, reward) in enumerate(episode):
        print(f"   Step {i}: State={state}, Action={action}, Reward={reward}")
    
    print("\n5. Calculating Importance Sampling Weights:")
    G = 0
    weights = []
    cumulative_weights = []
    
    # Work backwards
    for t in reversed(range(len(episode))):
        state, action, reward = episode[t]
        G = 0.9 * G + reward  # gamma = 0.9
        
        # Importance sampling ratio for this step
        if action == target_policy(state):
            # π(action|state) = 1 (deterministic)
            # b(action|state) = 0.2 for action 1, 0.8 for action 0
            behavior_prob = 0.2 if action == 1 else 0.8
            weight = 1.0 / behavior_prob
        else:
            weight = 0  # π would never take this action
        
        weights.insert(0, weight)
        cumulative_weights.insert(0, weight * (cumulative_weights[0] if cumulative_weights else 1))
    
    print("\n6. Results:")
    print("   Episode return G = {:.2f}".format(G))
    print("   Step-by-step weights:")
    for i, (state, action, reward) in enumerate(episode):
        print(f"   Step {i}: State={state}, Action={action}, "
              f"Weight={weights[i]:.2f}, CumWeight={cumulative_weights[i]:.2f}")
    
    print("\n7. Weighted Returns:")
    weighted_return = G * cumulative_weights[-1]
    print(f"   Weighted return = {G:.2f} × {cumulative_weights[-1]:.2f} = {weighted_return:.2f}")
    
    print("\n8. Ordinary Importance Sampling vs Weighted:")
    print("   Ordinary IS: average of weighted returns")
    print("   Weighted IS: weighted average of returns")
    print("   Weighted IS has lower variance but is biased")
    
    return episode, weights, cumulative_weights

# Run importance sampling demo
episode_data, is_weights, cum_weights = importance_sampling_demo()
```

#### **5.6 Chapter Project: Windy Gridworld**

```python
def windy_gridworld_project():
    """MC methods on Windy Gridworld"""
    print("="*70)
    print("WINDY GRIDWORLD PROJECT")
    print("="*70)
    
    class WindyGridworld:
        """Gridworld with wind that pushes agent upward"""
        
        def __init__(self, width=10, height=7):
            self.width = width
            self.height = height
            
            # Start and goal positions
            self.start = (3, 0)
            self.goal = (3, 7)
            
            # Wind strength for each column
            self.wind = [0, 0, 0, 1, 1, 1, 2, 2, 1, 0]
            
            # Actions: 0=up, 1=right, 2=down, 3=left
            self.actions = [0, 1, 2, 3]
            self.action_deltas = {
                0: (-1, 0),  # up
                1: (0, 1),   # right
                2: (1, 0),   # down
                3: (0, -1)   # left
            }
            
            self.reset()
        
        def reset(self):
            """Reset to start position"""
            self.position = list(self.start)
            self.steps = 0
            self.done = False
            return tuple(self.position)
        
        def step(self, action):
            """Take action, considering wind"""
            if self.done:
                return tuple(self.position), 0, True
            
            self.steps += 1
            
            # Move according to action
            dr, dc = self.action_deltas[action]
            new_r = self.position[0] + dr
            new_c = self.position[1] + dc
            
            # Apply wind
            wind_strength = self.wind[self.position[1]]
            new_r -= wind_strength  # Wind blows upward
            
            # Clip to grid bounds
            new_r = max(0, min(self.height - 1, new_r))
            new_c = max(0, min(self.width - 1, new_c))
            
            self.position = [new_r, new_c]
            
            # Check if reached goal
            if tuple(self.position) == self.goal:
                self.done = True
                reward = 0  # No penalty for reaching goal
            else:
                reward = -1  # Penalty for each step
            
            # Limit episode length
            if self.steps >= 100:
                self.done = True
            
            return tuple(self.position), reward, self.done
        
        def render(self):
            """Render current state"""
            grid = [['.' for _ in range(self.width)] for _ in range(self.height)]
            
            # Mark start and goal
            grid[self.start[0]][self.start[1]] = 'S'
            grid[self.goal[0]][self.goal[1]] = 'G'
            
            # Mark agent
            r, c = self.position
            grid[r][c] = 'A'
            
            # Print with wind indicators
            print("Windy Gridworld (wind blows ↑, strength shown below):")
            print("+" + "-" * (2*self.width + 1) + "+")
            
            for r in range(self.height):
                print("| " + " ".join(grid[r]) + " |")
            
            print("+" + "-" * (2*self.width + 1) + "+")
            print("Wind: " + " ".join(str(w) for w in self.wind))
            print(f"Steps: {self.steps}, Position: {self.position}")
    
    print("\n1. Creating Windy Gridworld Environment...")
    env = WindyGridworld()
    
    print("\n2. Testing Environment...")
    state = env.reset()
    env.render()
    
    # Test random actions
    print("\n3. Testing Random Policy for 5 steps:")
    for i in range(5):
        action = np.random.choice(env.actions)
        state, reward, done = env.step(action)
        print(f"   Step {i+1}: Action={action}, Reward={reward}, New state={state}")
        if done:
            break
    
    print("\n4. Implementing Monte Carlo Control...")
    
    # Convert to standard interface
    class StandardWindyGridworld:
        def __init__(self):
            self.env = WindyGridworld()
            self.action_space = type('ActionSpace', (), {'n': 4})()
            self.states = [(r, c) for r in range(env.height) for c in range(env.width)]
        
        def reset(self):
            return self.env.reset()
        
        def step(self, action):
            return self.env.step(action)
    
    std_env = StandardWindyGridworld()
    mc_control = MonteCarloControl(std_env, gamma=0.9)
    
    print("\n5. Training with On-Policy MC Control...")
    policy, Q, rewards = mc_control.on_policy_mc_control(
        num_episodes=2000, epsilon=0.1
    )
    
    print("\n6. Visualizing Learned Policy...")
    
    # Extract policy for visualization
    policy_grid = np.full((env.height, env.width), ' ', dtype=object)
    action_symbols = {0: '↑', 1: '→', 2: '↓', 3: '←'}
    
    for r in range(env.height):
        for c in range(env.width):
            state = (r, c)
            if state in policy:
                action = policy[state]
                policy_grid[r, c] = action_symbols.get(action, '?')
            else:
                policy_grid[r, c] = '.'
    
    # Mark special positions
    policy_grid[env.start] = 'S'
    policy_grid[env.goal] = 'G'
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Policy visualization
    ax1 = axes[0]
    im1 = ax1.imshow(np.zeros((env.height, env.width)), cmap='Blues', alpha=0.3)
    
    # Add wind indicators
    for c in range(env.width):
        wind_str = str(env.wind[c])
        ax1.text(c, env.height + 0.5, wind_str, ha='center', va='center', fontweight='bold')
    
    # Add policy arrows
    for r in range(env.height):
        for c in range(env.width):
            ax1.text(c, r, policy_grid[r, c], ha='center', va='center', 
                    fontsize=12, fontweight='bold')
    
    ax1.set_title('Learned Policy (Arrows show optimal action)')
    ax1.set_xlabel('Column')
    ax1.set_ylabel('Row')
    ax1.set_xticks(range(env.width))
    ax1.set_yticks(range(env.height))
    ax1.grid(True, alpha=0.3)
    
    # Learning curve
    ax2 = axes[1]
    window_size = 50
    moving_avg = np.convolve(rewards, np.ones(window_size)/window_size, mode='valid')
    
    ax2.plot(moving_avg, linewidth=2)
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Average Reward (50-episode window)')
    ax2.set_title('Learning Curve')
    ax2.grid(True, alpha=0.3)
    
    # Add horizontal line at optimal (shortest path ~15 steps = -15 reward)
    optimal_reward = -15
    ax2.axhline(y=optimal_reward, color='r', linestyle='--', alpha=0.5, 
               label=f'Optimal (~{optimal_reward})')
    ax2.legend()
    
    plt.tight_layout()
    plt.show()
    
    print("\n7. Testing Learned Policy...")
    
    def test_policy(policy, num_tests=10):
        """Test policy on environment"""
        test_rewards = []
        steps_to_goal = []
        
        for test in range(num_tests):
            state = env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            while not done:
                if state in policy:
                    action = policy[state]
                else:
                    action = np.random.choice(env.actions)
                
                state, reward, done = env.step(action)
                total_reward += reward
                steps += 1
            
            test_rewards.append(total_reward)
            steps_to_goal.append(steps)
        
        return test_rewards, steps_to_goal
    
    test_rewards, test_steps = test_policy(policy, num_tests=100)
    
    print(f"   Average reward: {np.mean(test_rewards):.2f}")
    print(f"   Average steps to goal: {np.mean(test_steps):.2f}")
    print(f"   Best performance: {np.max(test_rewards)} reward, {np.min(test_steps)} steps")
    print(f"   Worst performance: {np.min(test_rewards)} reward, {np.max(test_steps)} steps")
    
    print("\n8. Comparing with Optimal Path:")
    print("   Without wind, optimal path: 7 steps right = -7 reward")
    print("   With wind, need to account for upward drift")
    print("   Optimal strategy: move down in windy columns to compensate")
    
    print("\n" + "="*70)
    print("MONTE CARLO SUMMARY")
    print("="*70)
    
    print("\nAdvantages of Monte Carlo:")
    print("1. Model-free: Doesn't need P(s'|s,a)")
    print("2. Learns from actual experience")
    print("3. Handles stochastic policies naturally")
    print("4. Simple to implement")
    
    print("\nDisadvantages:")
    print("1. High variance (learns from complete episodes)")
    print("2. Must wait until end of episode to update")
    print("3. Exploring starts can be impractical")
    
    print("\nKey Concepts:")
    print("- First-visit vs every-visit MC")
    print("- Exploring starts for control")
    print("- Importance sampling for off-policy learning")
    print("- ε-greedy policies for exploration")
    
    return env, policy, Q, rewards

# Run Windy Gridworld project
windy_env, windy_policy, windy_Q, windy_rewards = windy_gridworld_project()
```

**Chapter 5 Key Takeaways:**
- Monte Carlo methods learn from complete episodes
- No model required - learn directly from experience
- First-visit MC averages returns after first visit to each state
- Every-visit MC averages returns after every visit
- On-policy methods learn the policy they're following
- Off-policy methods learn about a target policy from a behavior policy
- Importance sampling enables off-policy learning
- ε-greedy policies balance exploration and exploitation

---

# **CHAPTER 6: Temporal-Difference Learning: The RL Breakthrough**

#### **6.1 The TD Idea: Learning Guess-from-Guess**

**Analogy: Predicting the Weather**
Imagine predicting today's high temperature:
- **Monte Carlo:** Wait until midnight, then update based on actual high
- **Temporal Difference:** Update at noon based on noon temp and afternoon forecast

**The TD Breakthrough:** Update estimates based on other estimates!

```python
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, deque
import random

class TemporalDifferenceLearning:
    """Temporal Difference learning algorithms"""
    
    def __init__(self, env, gamma=0.9, alpha=0.1):
        self.env = env
        self.gamma = gamma
        self.alpha = alpha  # Learning rate
        
    def td_prediction(self, policy, num_episodes=1000):
        """
        TD(0) prediction algorithm
        V(s) ← V(s) + α[r + γV(s') - V(s)]
        """
        # Initialize value function
        V = defaultdict(float)
        
        for episode in range(num_episodes):
            state = self.env.reset()
            done = False
            
            while not done:
                # Get action from policy
                if isinstance(policy, dict):
                    action = policy.get(state, 0)
                else:
                    action = policy(state)
                
                # Take action
                next_state, reward, done = self.env.step(action)
                
                # TD update
                td_target = reward + self.gamma * V[next_state] * (not done)
                td_error = td_target - V[state]
                V[state] += self.alpha * td_error
                
                state = next_state
            
            if (episode + 1) % 100 == 0:
                print(f"Episode {episode + 1}/{num_episodes}")
        
        return V
    
    def sarsa(self, num_episodes=5000, epsilon=0.1):
        """
        SARSA algorithm: On-policy TD control
        Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]
        """
        # Initialize Q-function
        Q = defaultdict(lambda: np.zeros(self.env.action_space.n))
        
        # Create epsilon-greedy policy
        def epsilon_greedy_policy(state, epsilon):
            if np.random.random() < epsilon:
                return np.random.randint(self.env.action_space.n)
            else:
                return np.argmax(Q[state])
        
        # Track performance
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(num_episodes):
            state = self.env.reset()
            action = epsilon_greedy_policy(state, epsilon)
            total_reward = 0
            steps = 0
            done = False
            
            while not done:
                # Take action
                next_state, reward, done = self.env.step(action)
                total_reward += reward
                steps += 1
                
                # Choose next action
                next_action = epsilon_greedy_policy(next_state, epsilon)
                
                # SARSA update
                td_target = reward + self.gamma * Q[next_state][next_action] * (not done)
                td_error = td_target - Q[state][action]
                Q[state][action] += self.alpha * td_error
                
                # Update state and action
                state = next_state
                action = next_action
            
            episode_rewards.append(total_reward)
            episode_lengths.append(steps)
            
            # Decay epsilon
            epsilon = max(0.01, epsilon * 0.995)
            
            if (episode + 1) % 500 == 0:
                avg_reward = np.mean(episode_rewards[-500:])
                print(f"Episode {episode + 1}: Avg reward = {avg_reward:.2f}")
        
        # Extract deterministic policy
        policy = {}
        for state in Q:
            policy[state] = np.argmax(Q[state])
        
        return policy, Q, episode_rewards, episode_lengths
    
    def q_learning(self, num_episodes=5000, epsilon=0.1):
        """
        Q-learning algorithm: Off-policy TD control
        Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') - Q(s,a)]
        """
        # Initialize Q-function
        Q = defaultdict(lambda: np.zeros(self.env.action_space.n))
        
        # Track performance
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(num_episodes):
            state = self.env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            while not done:
                # Epsilon-greedy action selection
                if np.random.random() < epsilon:
                    action = np.random.randint(self.env.action_space.n)
                else:
                    action = np.argmax(Q[state])
                
                # Take action
                next_state, reward, done = self.env.step(action)
                total_reward += reward
                steps += 1
                
                # Q-learning update
                if done:
                    td_target = reward
                else:
                    td_target = reward + self.gamma * np.max(Q[next_state])
                
                td_error = td_target - Q[state][action]
                Q[state][action] += self.alpha * td_error
                
                # Update state
                state = next_state
            
            episode_rewards.append(total_reward)
            episode_lengths.append(steps)
            
            # Decay epsilon
            epsilon = max(0.01, epsilon * 0.995)
            
            if (episode + 1) % 500 == 0:
                avg_reward = np.mean(episode_rewards[-500:])
                print(f"Episode {episode + 1}: Avg reward = {avg_reward:.2f}")
        
        # Extract deterministic policy
        policy = {}
        for state in Q:
            policy[state] = np.argmax(Q[state])
        
        return policy, Q, episode_rewards, episode_lengths
    
    def expected_sarsa(self, num_episodes=5000, epsilon=0.1):
        """
        Expected SARSA algorithm
        Q(s,a) ← Q(s,a) + α[r + γ 𝔼[Q(s',a')] - Q(s,a)]
        """
        # Initialize Q-function
        Q = defaultdict(lambda: np.zeros(self.env.action_space.n))
        
        # Track performance
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(num_episodes):
            state = self.env.reset()
            total_reward = 0
            steps = 0
            done = False
            
            while not done:
                # Epsilon-greedy action selection
                if np.random.random() < epsilon:
                    action = np.random.randint(self.env.action_space.n)
                else:
                    action = np.argmax(Q[state])
                
                # Take action
                next_state, reward, done = self.env.step(action)
                total_reward += reward
                steps += 1
                
                # Expected SARSA update
                if done:
                    expected_next_q = 0
                else:
                    # Calculate expected value of next state
                    max_q = np.max(Q[next_state])
                    
                    # Count number of actions with max Q-value
                    n_max_actions = np.sum(Q[next_state] == max_q)
                    
                    # Calculate probabilities for epsilon-greedy policy
                    greedy_prob = 1 - epsilon + epsilon / self.env.action_space.n
                    non_greedy_prob = epsilon / self.env.action_space.n
                    
                    # Calculate expected value
                    expected_next_q = 0
                    for a in range(self.env.action_space.n):
                        if Q[next_state][a] == max_q:
                            prob = greedy_prob / n_max_actions if n_max_actions > 0 else 0
                        else:
                            prob = non_greedy_prob
                        expected_next_q += prob * Q[next_state][a]
                
                td_target = reward + self.gamma * expected_next_q
                td_error = td_target - Q[state][action]
                Q[state][action] += self.alpha * td_error
                
                # Update state
                state = next_state
            
            episode_rewards.append(total_reward)
            episode_lengths.append(steps)
            
            # Decay epsilon
            epsilon = max(0.01, epsilon * 0.995)
        
        # Extract deterministic policy
        policy = {}
        for state in Q:
            policy[state] = np.argmax(Q[state])
        
        return policy, Q, episode_rewards, episode_lengths
```

#### **6.2 TD(λ): Bridging Monte Carlo and TD(0)**

```python
class EligibilityTraces:
    """TD(λ) with eligibility traces"""
    
    def __init__(self, env, gamma=0.9, alpha=0.1, lambda_param=0.7):
        self.env = env
        self.gamma = gamma
        self.alpha = alpha
        self.lambda_param = lambda_param
        
    def td_lambda_prediction(self, policy, num_episodes=1000):
        """
        TD(λ) prediction with eligibility traces
        """
        V = defaultdict(float)  # State values
        e = defaultdict(float)  # Eligibility traces
        
        episode_rewards = []
        
        for episode in range(num_episodes):
            # Reset eligibility traces
            e.clear()
            
            state = self.env.reset()
            total_reward = 0
            done = False
            
            while not done:
                # Get action from policy
                if isinstance(policy, dict):
                    action = policy.get(state, 0)
                else:
                    action = policy(state)
                
                # Take action
                next_state, reward, done = self.env.step(action)
                total_reward += reward
                
                # Calculate TD error
                if done:
                    td_target = reward
                else:
                    td_target = reward + self.gamma * V[next_state]
                
                td_error = td_target - V[state]
                
                # Update eligibility trace for current state
                e[state] = e.get(state, 0) + 1
                
                # Update all states
                for s in list(e.keys()):
                    V[s] += self.alpha * td_error * e[s]
                    e[s] *= self.gamma * self.lambda_param
                
                state = next_state
            
            episode_rewards.append(total_reward)
        
        return V, episode_rewards
    
    def sarsa_lambda(self, num_episodes=2000, epsilon=0.1):
        """
        SARSA(λ) algorithm with eligibility traces
        """
        # Initialize Q-function and eligibility traces
        Q = defaultdict(lambda: np.zeros(self.env.action_space.n))
        E = defaultdict(lambda: np.zeros(self.env.action_space.n))
        
        episode_rewards = []
        episode_lengths = []
        
        for episode in range(num_episodes):
            # Reset eligibility traces
            E.clear()
            
            state = self.env.reset()
            
            # Choose action
            if np.random.random() < epsilon:
                action = np.random.randint(self.env.action_space.n)
            else:
                action = np.argmax(Q[state])
            
            total_reward = 0
            steps = 0
            done = False
            
            while not done:
                # Take action
                next_state, reward, done = self.env.step(action)
                total_reward += reward
                steps += 1
                
                # Choose next action
                if np.random.random() < epsilon:
                    next_action = np.random.randint(self.env.action_space.n)
                else:
                    next_action = np.argmax(Q[next_state])
                
                # Calculate TD error
                if done:
                    td_target = reward
                else:
                    td_target = reward + self.gamma * Q[next_state][next_action]
                
                td_error = td_target - Q[state][action]
                
                # Update eligibility trace
                E[state][action] = E[state][action] + 1
                
                # Update all state-action pairs
                for s in list(E.keys()):
                    for a in range(self.env.action_space.n):
                        Q[s][a] += self.alpha * td_error * E[s][a]
                        E[s][a] *= self.gamma * self.lambda_param
                
                # Move to next state-action pair
                state = next_state
                action = next_action
            
            episode_rewards.append(total_reward)
            episode_lengths.append(steps)
            
            # Decay epsilon
            epsilon = max(0.01, epsilon * 0.995)
            
            if (episode + 1) % 200 == 0:
                avg_reward = np.mean(episode_rewards[-200:])
                print(f"Episode {episode + 1}: Avg reward = {avg_reward:.2f}")
        
        # Extract deterministic policy
        policy = {}
        for state in Q:
            policy[state] = np.argmax(Q[state])
        
        return policy, Q, episode_rewards, episode_lengths
```

#### **6.3 The Great Comparison: DP, MC, and TD**

```python
def compare_rl_algorithms():
    """Comprehensive comparison of RL algorithms"""
    print("="*70)
    print("COMPARING REINFORCEMENT LEARNING ALGORITHMS")
    print("="*70)
    
    # Create a simple grid world for testing
    class ComparisonEnv:
        def __init__(self, size=5):
            self.size = size
            self.goal = (size-1, size-1)
            self.start = (0, 0)
            self.current = self.start
            
            # Actions: 0=up, 1=right, 2=down, 3=left
            self.actions = [0, 1, 2, 3]
            self.action_deltas = {
                0: (-1, 0),
                1: (0, 1),
                2: (1, 0),
                3: (0, -1)
            }
        
        def reset(self):
            self.current = self.start
            return self.current
        
        def step(self, action):
            r, c = self.current
            dr, dc = self.action_deltas[action]
            
            new_r = max(0, min(self.size-1, r + dr))
            new_c = max(0, min(self.size-1, c + dc))
            
            self.current = (new_r, new_c)
            
            # Rewards
            if self.current == self.goal:
                reward = 10
                done = True
            else:
                reward = -1  # Step penalty
                done = False
            
            return self.current, reward, done
        
        @property
        def action_space(self):
            return type('ActionSpace', (), {'n': 4})()
    
    env = ComparisonEnv(size=5)
    
    print("\n1. TEST ENVIRONMENT:")
    print(f"   Grid size: {env.size}×{env.size}")
    print(f"   Start: {env.start}, Goal: {env.goal}")
    print(f"   Step penalty: -1, Goal reward: +10")
    
    # Define a simple policy for prediction
    def simple_policy(state):
        """Move toward goal: right if column < goal column, else down"""
        r, c = state
        goal_r, goal_c = env.goal
        
        if c < goal_c:
            return 1  # right
        elif r < goal_r:
            return 2  # down
        else:
            return 0  # up
    
    print("\n2. ALGORITHM COMPARISON:")
    print("\n   A. Dynamic Programming (Value Iteration)")
    print("      - Requires complete model (P and R)")
    print("      - Updates all states simultaneously")
    print("      - Guaranteed convergence to optimal")
    
    print("\n   B. Monte Carlo Methods")
    print("      - Model-free: learns from episodes")
    print("      - High variance, zero bias")
    print("      - Must wait until end of episode")
    
    print("\n   C. Temporal Difference Learning")
    print("      - Model-free: learns from transitions")
    print("      - Low variance, some bias")
    print("      - Updates after each step")
    print("      - Bootstrapping: learns guess-from-guess")
    
    print("\n3. IMPLEMENTING AND COMPARING:")
    
    # Test TD prediction
    print("\n   Testing TD(0) Prediction...")
    td_learner = TemporalDifferenceLearning(env, gamma=0.9, alpha=0.1)
    V_td = td_learner.td_prediction(simple_policy, num_episodes=1000)
    
    # Test Monte Carlo prediction for comparison
    print("\n   Testing Monte Carlo Prediction...")
    
    class MonteCarloSimple:
        def __init__(self, env, gamma=0.9):
            self.env = env
            self.gamma = gamma
            self.V = defaultdict(float)
            self.returns = defaultdict(list)
        
        def mc_prediction(self, policy, num_episodes=1000):
            for episode in range(num_episodes):
                # Generate episode
                episode_history = []
                state = env.reset()
                done = False
                
                while not done:
                    action = policy(state)
                    next_state, reward, done = env.step(action)
                    episode_history.append((state, action, reward))
                    state = next_state
                
                # Calculate returns
                G = 0
                visited = set()
                
                for t in reversed(range(len(episode_history))):
                    state, action, reward = episode_history[t]
                    G = self.gamma * G + reward
                    
                    if state not in visited:
                        visited.add(state)
                        self.returns[state].append(G)
                        self.V[state] = np.mean(self.returns[state])
            
            return self.V
    
    mc_learner = MonteCarloSimple(env, gamma=0.9)
    V_mc = mc_learner.mc_prediction(simple_policy, num_episodes=1000)
    
    # Compare results
    print("\n4. COMPARISON RESULTS:")
    print("\n   Value estimates for start state (0,0):")
    print(f"   TD(0): {V_td.get((0,0), 0):.3f}")
    print(f"   Monte Carlo: {V_mc.get((0,0), 0):.3f}")
    
    # Theoretical optimal value (for comparison)
    print("\n   Theoretical optimal (shortest path):")
    print("   Shortest path: 8 steps (7 right + 1 down)")
    print("   Reward: 7×(-1) + 10 = 3")
    print("   Discounted: -1 -0.9 -0.81 -0.73 -0.66 -0.59 -0.53 + 10×0.48 = 1.68")
    
    print("\n5. CONTROL ALGORITHMS COMPARISON:")
    
    # Test different control algorithms
    print("\n   Testing SARSA (on-policy TD control)...")
    policy_sarsa, Q_sarsa, rewards_sarsa, lengths_sarsa = td_learner.sarsa(
        num_episodes=2000, epsilon=0.1
    )
    
    print("\n   Testing Q-learning (off-policy TD control)...")
    policy_q, Q_q, rewards_q, lengths_q = td_learner.q_learning(
        num_episodes=2000, epsilon=0.1
    )
    
    print("\n   Testing Expected SARSA...")
    policy_expected, Q_expected, rewards_expected, lengths_expected = td_learner.expected_sarsa(
        num_episodes=2000, epsilon=0.1
    )
    
    # Plot comparison
    plt.figure(figsize=(15, 10))
    
    # Learning curves
    plt.subplot(2, 3, 1)
    window = 50
    sarsa_smooth = np.convolve(rewards_sarsa, np.ones(window)/window, mode='valid')
    q_smooth = np.convolve(rewards_q, np.ones(window)/window, mode='valid')
    expected_smooth = np.convolve(rewards_expected, np.ones(window)/window, mode='valid')
    
    plt.plot(sarsa_smooth, label='SARSA', alpha=0.8)
    plt.plot(q_smooth, label='Q-learning', alpha=0.8)
    plt.plot(expected_smooth, label='Expected SARSA', alpha=0.8)
    plt.xlabel('Episode')
    plt.ylabel('Average Reward (50-episode window)')
    plt.title('Learning Curves Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Final performance
    plt.subplot(2, 3, 2)
    final_rewards = [
        np.mean(rewards_sarsa[-100:]),
        np.mean(rewards_q[-100:]),
        np.mean(rewards_expected[-100:])
    ]
    algorithms = ['SARSA', 'Q-learning', 'Expected SARSA']
    colors = ['blue', 'red', 'green']
    
    bars = plt.bar(algorithms, final_rewards, color=colors, alpha=0.7)
    plt.ylabel('Average Reward (last 100 episodes)')
    plt.title('Final Performance Comparison')
    
    # Add value labels on bars
    for bar, reward in zip(bars, final_rewards):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{reward:.2f}', ha='center', va='bottom')
    
    # Episode lengths
    plt.subplot(2, 3, 3)
    final_lengths = [
        np.mean(lengths_sarsa[-100:]),
        np.mean(lengths_q[-100:]),
        np.mean(lengths_expected[-100:])
    ]
    
    bars = plt.bar(algorithms, final_lengths, color=colors, alpha=0.7)
    plt.ylabel('Average Steps (last 100 episodes)')
    plt.title('Efficiency Comparison')
    
    # Add value labels
    for bar, length in zip(bars, final_lengths):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{length:.1f}', ha='center', va='bottom')
    
    # Q-value distributions
    plt.subplot(2, 3, 4)
    q_values = []
    for Q_dict, label in [(Q_sarsa, 'SARSA'), (Q_q, 'Q-learning'), (Q_expected, 'Expected SARSA')]:
        values = []
        for state in Q_dict:
            values.extend(Q_dict[state])
        q_values.append(values)
    
    plt.boxplot(q_values, labels=algorithms)
    plt.ylabel('Q-value')
    plt.title('Q-value Distribution')
    plt.grid(True, alpha=0.3)
    
    # Convergence speed
    plt.subplot(2, 3, 5)
    convergence_points = []
    
    for rewards, label in [(rewards_sarsa, 'SARSA'), (rewards_q, 'Q-learning'), (rewards_expected, 'Expected SARSA')]:
        target = final_rewards[algorithms.index(label)] * 0.9  # 90% of final performance
        for i in range(len(rewards)):
            if np.mean(rewards[max(0, i-49):i+1]) >= target:
                convergence_points.append(i)
                break
    
    bars = plt.bar(algorithms, convergence_points, color=colors, alpha=0.7)
    plt.ylabel('Episodes to 90% convergence')
    plt.title('Convergence Speed')
    
    for bar, point in zip(bars, convergence_points):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                f'{point}', ha='center', va='bottom')
    
    # Policy visualization (heatmap)
    plt.subplot(2, 3, 6)
    
    def create_policy_grid(policy):
        grid = np.zeros((env.size, env.size))
        for r in range(env.size):
            for c in range(env.size):
                state = (r, c)
                if state in policy:
                    grid[r, c] = policy[state]
                else:
                    grid[r, c] = -1
        return grid
    
    policy_grid = create_policy_grid(policy_q)
    im = plt.imshow(policy_grid, cmap='viridis', interpolation='nearest')
    plt.colorbar(im, label='Action (0-3)')
    plt.title('Q-learning Policy (example)')
    plt.xlabel('Column')
    plt.ylabel('Row')
    
    plt.tight_layout()
    plt.show()
    
    print("\n6. KEY DIFFERENCES:")
    print("\n   SARSA (on-policy):")
    print("   - Learns Q-values for the policy being followed")
    print("   - More conservative (accounts for exploration)")
    print("   - Better for stochastic environments")
    
    print("\n   Q-learning (off-policy):")
    print("   - Learns optimal Q-values directly")
    print("   - More aggressive (always assumes optimal action next)")
    print("   - Can be more efficient but may overestimate")
    
    print("\n   Expected SARSA:")
    print("   - Takes expectation over next actions")
    print("   - Reduces variance compared to SARSA")
    print("   - Can be used on-policy or off-policy")
    
    print("\n7. PRACTICAL RECOMMENDATIONS:")
    print("   - Use SARSA when exploration affects next action")
    print("   - Use Q-learning for deterministic environments")
    print("   - Use Expected SARSA to reduce variance")
    print("   - TD methods generally faster than Monte Carlo")
    print("   - Eligibility traces (TD(λ)) can speed up learning")
    
    return {
        'SARSA': (policy_sarsa, rewards_sarsa, lengths_sarsa),
        'Q-learning': (policy_q, rewards_q, lengths_q),
        'Expected SARSA': (policy_expected, rewards_expected, lengths_expected)
    }

# Run the comparison
comparison_results = compare_rl_algorithms()
```

#### **6.4 n-step TD Methods**

```python
class NStepTD:
    """n-step TD methods"""
    
    def __init__(self, env, gamma=0.9, alpha=0.1):
        self.env = env
        self.gamma = gamma
        self.alpha = alpha
    
    def n_step_td_prediction(self, policy, n=3, num_episodes=1000):
        """
        n-step TD prediction
        """
        V = defaultdict(float)
        
        for episode in range(num_episodes):
            # Initialize
            states = [self.env.reset()]
            rewards = [0]
            
            T = float('inf')
            t = 0
            
            while True:
                if t < T:
                    # Take action
                    state = states[t]
                    if isinstance(policy, dict):
                        action = policy.get(state, 0)
                    else:
                        action = policy(state)
                    
                    next_state, reward, done = self.env.step(action)
                    
                    # Store
                    states.append(next_state)
                    rewards.append(reward)
                    
                    if done:
                        T = t + 1
                
                # Update time of interest
                tau = t - n + 1
                
                if tau >= 0:
                    # Calculate n-step return
                    G = 0
                    for i in range(tau + 1, min(tau + n, T) + 1):
                        G += (self.gamma ** (i - tau - 1)) * rewards[i]
                    
                    if tau + n < T:
                        G += (self.gamma ** n) * V[states[tau + n]]
                    
                    # Update value
                    V[states[tau]] += self.alpha * (G - V[states[tau]])
                
                if tau == T - 1:
                    break
                
                t += 1
        
        return V
    
    def n_step_sarsa(self, n=3, num_episodes=2000, epsilon=0.1):
        """
        n-step SARSA algorithm
        """
        Q = defaultdict(lambda: np.zeros(self.env.action_space.n))
        
        episode_rewards = []
        
        for episode in range(num_episodes):
            # Initialize
            states = [self.env.reset()]
            actions = []
            rewards = [0]
            
            # Choose initial action
            state = states[0]
            if np.random.random() < epsilon:
                action = np.random.randint(self.env.action_space.n)
            else:
                action = np.argmax(Q[state])
            actions.append(action)
            
            T = float('inf')
            t = 0
            
            while True:
                if t < T:
                    # Take action
                    next_state, reward, done = self.env.step(actions[t])
                    
                    # Store
                    states.append(next_state)
                    rewards.append(reward)
                    
                    if done:
                        T = t + 1
                    else:
                        # Choose next action
                        if np.random.random() < epsilon:
                            next_action = np.random.randint(self.env.action_space.n)
                        else:
                            next_action = np.argmax(Q[next_state])
                        actions.append(next_action)
                
                # Update time
                tau = t - n + 1
                
                if tau >= 0:
                    # Calculate n-step return
                    G = 0
                    for i in range(tau + 1, min(tau + n, T) + 1):
                        G += (self.gamma ** (i - tau - 1)) * rewards[i]
                    
                    if tau + n < T:
                        state_tau_n = states[tau + n]
                        action_tau_n = actions[tau + n]
                        G += (self.gamma ** n) * Q[state_tau_n][action_tau_n]
                    
                    # Update Q-value
                    state_tau = states[tau]
                    action_tau = actions[tau]
                    Q[state_tau][action_tau] += self.alpha * (G - Q[state_tau][action_tau])
                
                if tau == T - 1:
                    break
                
                t += 1
            
            # Calculate episode reward
            episode_reward = sum(rewards[1:])  # rewards[0] is 0
            episode_rewards.append(episode_reward)
            
            # Decay epsilon
            epsilon = max(0.01, epsilon * 0.995)
        
        # Extract policy
        policy = {}
        for state in Q:
            policy[state] = np.argmax(Q[state])
        
        return policy, Q, episode_rewards
    
    def tree_backup(self, n=3, num_episodes=2000, epsilon=0.1):
        """
        Tree Backup algorithm (n-step off-policy without importance sampling)
        """
        Q = defaultdict(lambda: np.zeros(self.env.action_space.n))
        
        episode_rewards = []
        
        for episode in range(num_episodes):
            # Initialize
            states = [self.env.reset()]
            actions = []
            rewards = [0]
            
            # Choose initial action
            state = states[0]
            if np.random.random() < epsilon:
                action = np.random.randint(self.env.action_space.n)
            else:
                action = np.argmax(Q[state])
            actions.append(action)
            
            T = float('inf')
            t = 0
            
            while True:
                if t < T:
                    # Take action
                    next_state, reward, done = self.env.step(actions[t])
                    
                    # Store
                    states.append(next_state)
                    rewards.append(reward)
                    
                    if done:
                        T = t + 1
                    else:
                        # Choose next action
                        if np.random.random() < epsilon:
                            next_action = np.random.randint(self.env.action_space.n)
                        else:
                            next_action = np.argmax(Q[next_state])
                        actions.append(next_action)
                
                # Update time
                tau = t - n + 1
                
                if tau >= 0:
                    if t + 1 >= T:
                        G = rewards[T]
                    else:
                        # Calculate expected value for next state
                        next_state = states[tau + 1]
                        next_action = actions[tau + 1]
                        
                        # Probability of greedy action
                        max_q = np.max(Q[next_state])
                        n_max = np.sum(Q[next_state] == max_q)
                        greedy_prob = 1 - epsilon + epsilon / n_max if n_max > 0 else 0
                        non_greedy_prob = epsilon / self.env.action_space.n
                        
                        # Calculate expected Q-value
                        expected_q = 0
                        for a in range(self.env.action_space.n):
                            if Q[next_state][a] == max_q:
                                prob = greedy_prob
                            else:
                                prob = non_greedy_prob
                            expected_q += prob * Q[next_state][a]
                        
                        G = rewards[tau + 1] + self.gamma * expected_q
                    
                    # Backup through tree
                    for k in range(min(t, T-1), tau, -1):
                        state_k = states[k]
                        action_k = actions[k]
                        
                        # Calculate expected value for state_k
                        max_q = np.max(Q[state_k])
                        n_max = np.sum(Q[state_k] == max_q)
                        greedy_prob = 1 - epsilon + epsilon / n_max if n_max > 0 else 0
                        non_greedy_prob = epsilon / self.env.action_space.n
                        
                        expected_q = 0
                        for a in range(self.env.action_space.n):
                            if a != action_k:
                                if Q[state_k][a] == max_q:
                                    prob = greedy_prob
                                else:
                                    prob = non_greedy_prob
                                expected_q += prob * Q[state_k][a]
                        
                        G = rewards[k] + self.gamma * expected_q
                    
                    # Update Q-value
                    state_tau = states[tau]
                    action_tau = actions[tau]
                    Q[state_tau][action_tau] += self.alpha * (G - Q[state_tau][action_tau])
                
                if tau == T - 1:
                    break
                
                t += 1
            
            episode_rewards.append(sum(rewards[1:]))
            epsilon = max(0.01, epsilon * 0.995)
        
        policy = {}
        for state in Q:
            policy[state] = np.argmax(Q[state])
        
        return policy, Q, episode_rewards
```

#### **6.5 Chapter Project: Cliff Walking**

```python
def cliff_walking_project():
    """Cliff Walking environment for TD learning comparison"""
    print("="*70)
    print("CLIFF WALKING PROJECT")
    print("="*70)
    
    class CliffWalkingEnv:
        """Cliff Walking environment from Sutton & Barto"""
        
        def __init__(self, width=12, height=4):
            self.width = width
            self.height = height
            
            # Start position (bottom-left)
            self.start = (height-1, 0)
            
            # Goal position (bottom-right)
            self.goal = (height-1, width-1)
            
            # Cliff positions (all cells in bottom row except start and goal)
            self.cliff = [(height-1, c) for c in range(1, width-1)]
            
            # Current position
            self.position = list(self.start)
            
            # Actions: 0=up, 1=right, 2=down, 3=left
            self.actions = [0, 1, 2, 3]
            self.action_deltas = {
                0: (-1, 0),
                1: (0, 1),
                2: (1, 0),
                3: (0, -1)
            }
            
            # For compatibility with TD learning class
            self.action_space = type('ActionSpace', (), {'n': 4})()
        
        def reset(self):
            """Reset to start position"""
            self.position = list(self.start)
            return tuple(self.position)
        
        def step(self, action):
            """Take action"""
            r, c = self.position
            dr, dc = self.action_deltas[action]
            
            # Move
            new_r = max(0, min(self.height-1, r + dr))
            new_c = max(0, min(self.width-1, c + dc))
            
            self.position = [new_r, new_c]
            current_pos = tuple(self.position)
            
            # Check for cliff
            if current_pos in self.cliff:
                # Fall off cliff
                reward = -100
                self.position = list(self.start)  # Reset to start
                done = False  # Not terminal, just reset
            elif current_pos == self.goal:
                # Reached goal
                reward = 0  # No penalty for reaching goal
                done = True
            else:
                # Normal step
                reward = -1  # Step penalty
                done = False
            
            return tuple(self.position), reward, done
        
        def render(self):
            """Render current state"""
            grid = [['.' for _ in range(self.width)] for _ in range(self.height)]
            
            # Mark cliff
            for r, c in self.cliff:
                grid[r][c] = 'C'  # Cliff
            
            # Mark start and goal
            grid[self.start[0]][self.start[1]] = 'S'
            grid[self.goal[0]][self.goal[1]] = 'G'
            
            # Mark agent
            r, c = self.position
            if (r, c) != self.start and (r, c) != self.goal and (r, c) not in self.cliff:
                grid[r][c] = 'A'
            
            # Print
            print("Cliff Walking Environment:")
            print("S = Start, G = Goal, C = Cliff, A = Agent, . = Safe")
            print("+" + "-" * (2*self.width + 1) + "+")
            
            for row in grid:
                print("| " + " ".join(row) + " |")
            
            print("+" + "-" * (2*self.width + 1) + "+")
            print(f"Position: {self.position}")
    
    print("\n1. CREATING CLIFF WALKING ENVIRONMENT...")
    env = CliffWalkingEnv(width=12, height=4)
    
    print("\n2. ENVIRONMENT LAYOUT:")
    env.render()
    
    print("\n3. THE DILEMMA:")
    print("   Safe path: Go up, right across top, then down")
    print("   Risky path: Walk along edge of cliff")
    print("   Optimal depends on learning algorithm!")
    
    print("\n4. TESTING DIFFERENT TD ALGORITHMS...")
    
    # Create TD learner
    td_learner = TemporalDifferenceLearning(env, gamma=1.0, alpha=0.1)
    
    # Test SARSA (on-policy)
    print("\n   A. SARSA (on-policy)...")
    policy_sarsa, Q_sarsa, rewards_sarsa, lengths_sarsa = td_learner.sarsa(
        num_episodes=500, epsilon=0.1
    )
    
    # Test Q-learning (off-policy)
    print("\n   B. Q-learning (off-policy)...")
    policy_q, Q_q, rewards_q, lengths_q = td_learner.q_learning(
        num_episodes=500, epsilon=0.1
    )
    
    # Test Expected SARSA
    print("\n   C. Expected SARSA...")
    policy_expected, Q_expected, rewards_expected, lengths_expected = td_learner.expected_sarsa(
        num_episodes=500, epsilon=0.1
    )
    
    print("\n5. RESULTS ANALYSIS:")
    
    # Calculate statistics
    def calculate_path_stats(policy):
        """Calculate statistics for a given policy"""
        env_test = CliffWalkingEnv(width=12, height=4)
        num_tests = 100
        rewards = []
        cliff_falls = []
        paths = []
        
        for test in range(num_tests):
            state = env_test.reset()
            path = [state]
            total_reward = 0
            cliff_count = 0
            done = False
            
            while not done and len(path) < 100:
                if state in policy:
                    action = policy[state]
                else:
                    action = np.random.randint(4)
                
                state, reward, done = env_test.step(action)
                path.append(state)
                total_reward += reward
                
                if tuple(state) in env_test.cliff:
                    cliff_count += 1
            
            rewards.append(total_reward)
            cliff_falls.append(cliff_count)
            paths.append(path)
        
        return {
            'avg_reward': np.mean(rewards),
            'std_reward': np.std(rewards),
            'avg_cliff_falls': np.mean(cliff_falls),
            'avg_path_length': np.mean([len(p) for p in paths]),
            'paths': paths
        }
    
    stats_sarsa = calculate_path_stats(policy_sarsa)
    stats_q = calculate_path_stats(policy_q)
    stats_expected = calculate_path_stats(policy_expected)
    
    print("\n   Performance Statistics (100 test episodes):")
    print("\n   Algorithm     | Avg Reward | Cliff Falls | Path Length")
    print("   " + "-"*48)
    print(f"   SARSA         | {stats_sarsa['avg_reward']:10.2f} | "
          f"{stats_sarsa['avg_cliff_falls']:11.2f} | {stats_sarsa['avg_path_length']:11.2f}")
    print(f"   Q-learning    | {stats_q['avg_reward']:10.2f} | "
          f"{stats_q['avg_cliff_falls']:11.2f} | {stats_q['avg_path_length']:11.2f}")
    print(f"   Expected SARSA| {stats_expected['avg_reward']:10.2f} | "
          f"{stats_expected['avg_cliff_falls']:11.2f} | {stats_expected['avg_path_length']:11.2f}")
    
    print("\n6. VISUALIZING LEARNED POLICIES...")
    
    # Create policy visualization
    def visualize_policy(policy, title):
        """Visualize policy on cliff walking grid"""
        fig, ax = plt.subplots(figsize=(12, 4))
        
        # Create grid
        grid = np.zeros((env.height, env.width))
        
        # Mark different areas
        for r in range(env.height):
            for c in range(env.width):
                pos = (r, c)
                if pos == env.start:
                    grid[r, c] = 0.8  # Start (light blue)
                elif pos == env.goal:
                    grid[r, c] = 0.6  # Goal (green)
                elif pos in env.cliff:
                    grid[r, c] = 0.2  # Cliff (red)
                else:
                    grid[r, c] = 0.4  # Safe (blue)
        
        # Show grid
        im = ax.imshow(grid, cmap='tab20c', aspect='auto')
        
        # Add policy arrows
        action_symbols = {0: '↑', 1: '→', 2: '↓', 3: '←'}
        
        for r in range(env.height):
            for c in range(env.width):
                pos = (r, c)
                if pos in policy and pos not in env.cliff and pos != env.goal:
                    action = policy[pos]
                    symbol = action_symbols.get(action, '?')
                    
                    # Color based on safety
                    if r == env.height - 1 and c > 0 and c < env.width - 1:
                        color = 'white'  # Cliff edge
                    else:
                        color = 'black'
                    
                    ax.text(c, r, symbol, ha='center', va='center', 
                           fontsize=10, fontweight='bold', color=color)
        
        ax.set_title(title)
        ax.set_xlabel('Column')
        ax.set_ylabel('Row')
        ax.set_xticks(range(env.width))
        ax.set_yticks(range(env.height))
        
        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='lightblue', edgecolor='black', label='Start'),
            Patch(facecolor='lightgreen', edgecolor='black', label='Goal'),
            Patch(facecolor='lightcoral', edgecolor='black', label='Cliff'),
            Patch(facecolor='skyblue', edgecolor='black', label='Safe')
        ]
        ax.legend(handles=legend_elements, loc='upper right')
        
        return fig, ax
    
    # Create comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, (policy, title) in enumerate([
        (policy_sarsa, 'SARSA Policy (On-policy)'),
        (policy_q, 'Q-learning Policy (Off-policy)'),
        (policy_expected, 'Expected SARSA Policy')
    ]):
        ax = axes[idx]
        
        # Create grid
        grid = np.zeros((env.height, env.width))
        
        for r in range(env.height):
            for c in range(env.width):
                pos = (r, c)
                if pos == env.start:
                    grid[r, c] = 0.8
                elif pos == env.goal:
                    grid[r, c] = 0.6
                elif pos in env.cliff:
                    grid[r, c] = 0.2
                else:
                    grid[r, c] = 0.4
        
        ax.imshow(grid, cmap='tab20c', aspect='auto')
        
        # Add policy arrows
        action_symbols = {0: '↑', 1: '→', 2: '↓', 3: '←'}
        
        for r in range(env.height):
            for c in range(env.width):
                pos = (r, c)
                if pos in policy and pos not in env.cliff and pos != env.goal:
                    action = policy[pos]
                    symbol = action_symbols.get(action, '?')
                    color = 'white' if r == env.height - 1 and c > 0 and c < env.width - 1 else 'black'
                    ax.text(c, r, symbol, ha='center', va='center', 
                           fontsize=10, fontweight='bold', color=color)
        
        ax.set_title(title)
        ax.set_xlabel('Column')
        ax.set_ylabel('Row')
        ax.set_xticks(range(env.width))
        ax.set_yticks(range(env.height))
    
    plt.tight_layout()
    plt.show()
    
    print("\n7. LEARNING CURVES COMPARISON...")
    
    # Plot learning curves
    plt.figure(figsize=(15, 5))
    
    # Raw rewards
    plt.subplot(1, 3, 1)
    plt.plot(rewards_sarsa, alpha=0.5, label='SARSA')
    plt.plot(rewards_q, alpha=0.5, label='Q-learning')
    plt.plot(rewards_expected, alpha=0.5, label='Expected SARSA')
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title('Raw Learning Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Smoothed rewards
    plt.subplot(1, 3, 2)
    window = 20
    
    sarsa_smooth = np.convolve(rewards_sarsa, np.ones(window)/window, mode='valid')
    q_smooth = np.convolve(rewards_q, np.ones(window)/window, mode='valid')
    expected_smooth = np.convolve(rewards_expected, np.ones(window)/window, mode='valid')
    
    plt.plot(sarsa_smooth, label='SARSA', linewidth=2)
    plt.plot(q_smooth, label='Q-learning', linewidth=2)
    plt.plot(expected_smooth, label='Expected SARSA', linewidth=2)
    plt.xlabel('Episode')
    plt.ylabel('Average Reward (20-episode window)')
    plt.title('Smoothed Learning Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Path lengths
    plt.subplot(1, 3, 3)
    length_smooth_sarsa = np.convolve(lengths_sarsa, np.ones(window)/window, mode='valid')
    length_smooth_q = np.convolve(lengths_q, np.ones(window)/window, mode='valid')
    length_smooth_expected = np.convolve(lengths_expected, np.ones(window)/window, mode='valid')
    
    plt.plot(length_smooth_sarsa, label='SARSA', linewidth=2)
    plt.plot(length_smooth_q, label='Q-learning', linewidth=2)
    plt.plot(length_smooth_expected, label='Expected SARSA', linewidth=2)
    plt.xlabel('Episode')
    plt.ylabel('Average Path Length')
    plt.title('Convergence of Path Length')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\n8. KEY INSIGHTS FROM CLIFF WALKING:")
    
    print("\n   SARSA (On-policy):")
    print("   - Learns safe path away from cliff")
    print("   - Accounts for exploration (epsilon-greedy)")
    print("   - More conservative but safer")
    
    print("\n   Q-learning (Off-policy):")
    print("   - Learns optimal (shortest) path")
    print("   - May walk along cliff edge")
    print("   - Can fall off cliff during exploration")
    print("   - More efficient but riskier")
    
    print("\n   Expected SARSA:")
    print("   - Compromise between SARSA and Q-learning")
    print("   - Takes expectation over possible next actions")
    print("   - Often best of both worlds")
    
    print("\n9. PRACTICAL IMPLICATIONS:")
    print("   - Use on-policy methods (SARSA) for safety-critical applications")
    print("   - Use off-policy methods (Q-learning) for maximum efficiency")
    print("   - Consider Expected SARSA for balanced performance")
    print("   - The choice depends on exploration strategy and risk tolerance")
    
    return {
        'env': env,
        'SARSA': (policy_sarsa, rewards_sarsa, stats_sarsa),
        'Q-learning': (policy_q, rewards_q, stats_q),
        'Expected SARSA': (policy_expected, rewards_expected, stats_expected)
    }

# Run Cliff Walking project
cliff_results = cliff_walking_project()
```

**Chapter 6 Key Takeaways:**

1. **TD Learning Combines MC and DP:**
   - Like MC: Model-free, learns from experience
   - Like DP: Bootstraps, updates estimates from other estimates

2. **TD(0) Update:**
   ```
   V(s) ← V(s) + α[r + γV(s') - V(s)]
   ```
   - α: Learning rate
   - r + γV(s'): TD target
   - r + γV(s') - V(s): TD error

3. **SARSA vs Q-learning:**
   - **SARSA (on-policy):** `Q(s,a) ← Q(s,a) + α[r + γQ(s',a') - Q(s,a)]`
   - **Q-learning (off-policy):** `Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') - Q(s,a)]`
   - SARSA learns the policy being followed
   - Q-learning learns the optimal policy directly

4. **Expected SARSA:**
   - Takes expectation over next actions
   - Reduces variance compared to SARSA
   - Can be on-policy or off-policy

5. **TD(λ) and Eligibility Traces:**
   - λ = 0: Pure TD(0)
   - λ = 1: Monte Carlo
   - 0 < λ < 1: Intermediate, combines MC and TD
   - Eligibility traces credit recent states

6. **n-step Methods:**
   - n = 1: TD(0)
   - n = ∞: Monte Carlo
   - Intermediate n: Tradeoff between bias and variance

7. **Practical Considerations:**
   - On-policy methods safer for exploration
   - Off-policy methods more efficient
   - Expected SARSA often provides best balance
   - TD methods converge faster than MC in practice

---
