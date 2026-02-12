import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt



class Game2048(gym.Env):

    metadata = {'render_modes': ['human', 'rgb_array']}

    def __init__(self, render_mode):
        super().__init__()
        self.grid_size = 4 # Setting 4x4 grid for game
        
        # action space - 4 available - up, down, left, right
        self.action_space = spaces.Discrete(4) 

        # Defining observation space
        self.observation_space = spaces.Box(
            low=0,
            high=2**17, 
            shape=(4, 4),
            dtype=np.float32
        )

        self.game_grid = np.zeros([self.grid_size, self.grid_size])

        self.render_mode = render_mode

        self.fig = None
        self.ax = None


    def reset(self, seed=None):
        super().reset(seed=seed)
        
        self.game_grid = np.zeros([self.grid_size, self.grid_size])
        self._add_tile()
        self._add_tile()

        return self._get_obs(), self._get_info

    
    def step(self, action):

        # Take the action:
        self._combine_action(action)

        # Check if game is over:
        terminated = self._check_gameover()

        # Add a new tile 
        self._add_tile()

        # Reward
        reward = self._calculate_reward()

        #Truncated - does something?
        truncated = False

        return self._get_obs(), reward, terminated, truncated, self._get_info



    


    def _add_tile(self):
        _tiles = [2,4] #Tiles that can be added to grid

       # Testing if tiles are empty
        _empty_test = self.game_grid == 0
        _free_tiles = []

        # Returns list of empty tile_coordinates

        for row, i in enumerate(self.game_grid):
            for col, k in enumerate(i):
                if _empty_test[row, col]:
                    _free_tiles.append((row, col))
        
        #Add random tile from selection to the grid
        if _free_tiles:
            self.game_grid[_free_tiles[np.random.choice(len(_free_tiles))-1]] = np.random.choice(_tiles)
    

    def _combine_action(self, action, test = False):
        action += 1
        """ Actions: 1 -> up, 2 -> right, 3 -> down, 4 -> left"""

        _updated_grid = []

        # Rotating grid so merge is occuring right -> left

        _acting_grid = np.rot90(self.game_grid, k = 4-action)

        # Iterate through and apply combine action:
        for row in _acting_grid:
            _acting_row = np.append(row[row != 0], row[row == 0]) # Shift once to left
            for i in range(1, self.grid_size):
                if _acting_row[i] == 0:
                    continue
                if _acting_row[i] == _acting_row[i-1]:
                    _acting_row[i] = 0
                    _acting_row[i-1] = 2* _acting_row[i-1]
            
            _acting_row = np.append(_acting_row[_acting_row != 0], _acting_row[_acting_row == 0]) # Shift left again
            _updated_grid.append(_acting_row)
        
        _acting_grid = np.rot90(np.array(_updated_grid), k = action) # rotate back to original position

        if test:
            # For testing if there is any space in the grid
            return np.any(_acting_grid == 0)
        else:
            self.game_grid = _acting_grid

    
    def _check_gameover(self):

        game_actions = [1,2,3,4]

        # Checks every action to see if a space will be created.
        for action in game_actions:
            if self._combine_action(action, test = True):
                return False
        
        return True


    
    def _calculate_reward(self):
        '''calculating reward to pass to network for each state'''
        reward = np.sum(self.game_grid) # reward is the total sum of all tiles

        return reward
    
    def _get_obs(self):
        return self.game_grid.copy()
    
    def _get_info(self):
        'I will write this later'
        return {}
    
    def render(self):
        if self.render_mode == 'human':
            if self.fig is None:
                 self.fig, self.ax = plt.subplots()
                 plt.ion()
                 plt.show()
            
            self.ax.clear

            












        
    












    

        



    
