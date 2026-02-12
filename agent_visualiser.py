import torch
import pygame
import sys
import argparse
import torch.nn as nn
from py2048 import Game2048




DEFAULT_MODEL_PATH = "2048_dqn.pth"
DEFAULT_FPS        = 5          # Moves per second (lower = slower/easier to watch)
DEFAULT_NUM_GAMES  = 0          # 0 = play forever

class DQN(nn.Module):
    def __init__(self, state_size=16, action_size=4, hidden_size=128):  # Add parameters here
        super(DQN, self).__init__()
        
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size)
        )
    
    def forward(self, x):
        return self.network(x)



def load_agent(path, state_size=16, action_size=4):
    """Load a trained DQN from a .pth file."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model from '{path}' onto {device}...")

    model = DQN(state_size, action_size).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()   # Disable dropout / batchnorm training behaviour

    print("Model loaded successfully.")
    return model, device


def select_action(model, state, device):
    """Greedily pick the best action — no exploration."""
    state_tensor = torch.FloatTensor(state.copy()).unsqueeze(0).to(device)
    with torch.no_grad():
        q_values = model(state_tensor)
    return q_values.argmax().item()



CELL      = 110
GAP       = 12
BORDER    = 16
HEADER_H  = 100
GRID_N    = 4

WINDOW_W = GRID_N * CELL + (GRID_N + 1) * GAP + BORDER * 2
WINDOW_H = WINDOW_W + HEADER_H

BG_OUTER  = (250, 248, 239)
BG_GRID   = (187, 173, 160)

TILE_COLORS = {
    0:    (205, 193, 180),
    2:    (238, 228, 218),
    4:    (237, 224, 200),
    8:    (242, 177, 121),
    16:   (245, 149,  99),
    32:   (246, 124,  95),
    64:   (246,  94,  59),
    128:  (237, 207, 114),
    256:  (237, 204,  97),
    512:  (237, 200,  80),
    1024: (237, 197,  63),
    2048: (237, 194,  46),
}
TILE_COLOR_HIGH = (60, 58, 50)
TEXT_DARK  = (119, 110, 101)
TEXT_LIGHT = (249, 246, 242)


def draw_rounded_rect(surface, color, rect, radius=8):
    pygame.draw.rect(surface, color, rect, border_radius=radius)


def draw_grid(screen, env, fonts):
    grid_x = BORDER
    grid_y = HEADER_H
    grid_rect = (grid_x, grid_y, WINDOW_W - 2*BORDER, WINDOW_W - 2*BORDER)
    draw_rounded_rect(screen, BG_GRID, grid_rect, radius=10)

    for row in range(GRID_N):
        for col in range(GRID_N):
            value = int(env.game_grid[row, col])
            tx = grid_x + GAP + col * (CELL + GAP)
            ty = grid_y + GAP + row * (CELL + GAP)
            color = TILE_COLORS.get(value, TILE_COLOR_HIGH)
            draw_rounded_rect(screen, color, (tx, ty, CELL, CELL), radius=6)

            if value != 0:
                text_color = TEXT_DARK if value <= 4 else TEXT_LIGHT
                font = fonts["large"] if value < 100 else (fonts["medium"] if value < 1000 else fonts["small"])
                text = font.render(str(value), True, text_color)
                screen.blit(text, (tx + CELL//2 - text.get_width()//2,
                                   ty + CELL//2 - text.get_height()//2))


def draw_header(screen, fonts, score, best, moves, max_tile, game_num, fps):
    screen.fill(BG_OUTER)

    title = fonts["title"].render("2048", True, (119, 110, 101))
    screen.blit(title, (BORDER, 18))

    # Score boxes
    def score_box(label, value, x):
        draw_rounded_rect(screen, (187, 173, 160), (x, 14, 90, 52), radius=6)
        lbl = fonts["label"].render(label, True, (238, 228, 218))
        val = fonts["score"].render(str(value), True, (249, 246, 242))
        screen.blit(lbl, (x + 45 - lbl.get_width()//2, 21))
        screen.blit(val, (x + 45 - val.get_width()//2, 40))

    score_box("SCORE", int(score), WINDOW_W - BORDER - 190)
    score_box("BEST",  int(best),  WINDOW_W - BORDER - 95)

    # Info bar
    info = f"Game {game_num}  |  Moves: {moves}  |  Max tile: {int(max_tile)}  |  Speed: {fps} fps  |  Q to quit  |  R to restart"
    surf = fonts["hint"].render(info, True, (160, 150, 140))
    screen.blit(surf, (BORDER, HEADER_H - 22))


def draw_game_over(screen, fonts, score, max_tile):
    overlay = pygame.Surface((WINDOW_W - 2*BORDER, WINDOW_W - 2*BORDER), pygame.SRCALPHA)
    overlay.fill((238, 228, 218, 190))
    screen.blit(overlay, (BORDER, HEADER_H))

    cx = WINDOW_W // 2
    cy = HEADER_H + (WINDOW_W - 2*BORDER) // 2

    for text, y_off, font in [
        ("Game Over!",                         -55, fonts["big"]),
        (f"Score: {int(score)}  |  Max: {int(max_tile)}",  5, fonts["sub"]),
        ("Starting next game...",               40, fonts["sub"]),
    ]:
        surf = font.render(text, True, (119, 110, 101))
        screen.blit(surf, (cx - surf.get_width()//2, cy + y_off))

def main():
    parser = argparse.ArgumentParser(description="Watch your trained 2048 agent play.")
    parser.add_argument("--model",  default=DEFAULT_MODEL_PATH, help="Path to .pth file")
    parser.add_argument("--speed",  type=int, default=DEFAULT_FPS, help="Moves per second")
    parser.add_argument("--games",  type=int, default=DEFAULT_NUM_GAMES, help="Games to play (0 = forever)")
    args = parser.parse_args()

    # Load model
    model, device = load_agent(args.model)

    # Environment
    env = Game2048(render_mode=None)

    # Pygame setup
    pygame.init()
    pygame.display.set_caption("2048 — Watching AI Agent")
    screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
    clock  = pygame.time.Clock()

    fonts = {
        "title":  pygame.font.SysFont("Arial Rounded MT Bold", 52, bold=True),
        "label":  pygame.font.SysFont("Arial", 18, bold=True),
        "score":  pygame.font.SysFont("Arial", 22, bold=True),
        "hint":   pygame.font.SysFont("Arial", 14),
        "large":  pygame.font.SysFont("Arial Rounded MT Bold", 42, bold=True),
        "medium": pygame.font.SysFont("Arial Rounded MT Bold", 34, bold=True),
        "small":  pygame.font.SysFont("Arial Rounded MT Bold", 26, bold=True),
        "big":    pygame.font.SysFont("Arial Rounded MT Bold", 52, bold=True),
        "sub":    pygame.font.SysFont("Arial", 22),
    }

    fps       = args.speed
    game_num  = 1
    score     = 0
    best      = 0
    moves     = 0

    state, _ = env.reset()

    print(f"\nWatching agent play at {fps} moves/sec. Press Q to quit, R to restart.\n")

    while True:
        clock.tick(fps)

        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    pygame.quit(); sys.exit()
                if event.key == pygame.K_r:
                    state, _ = env.reset()
                    score = 0; moves = 0; game_num += 1
                # Speed controls
                if event.key == pygame.K_UP   and fps < 60: fps += 1
                if event.key == pygame.K_DOWN and fps > 1:  fps -= 1

        
        action = select_action(model, state, device)
        state, reward, terminated, truncated, _ = env.step(action)
        score += reward
        moves += 1
        done = terminated or truncated

        
        draw_header(screen, fonts, score, max(score, best), moves, env.game_grid.max(), game_num, fps)
        draw_grid(screen, env, fonts)

        if done:
            draw_game_over(screen, fonts, score, env.game_grid.max())
            pygame.display.flip()
            pygame.time.wait(2000)

            
            print(f"Game {game_num:>4} | Score: {int(score):>8} | Max tile: {int(env.game_grid.max()):>5} | Moves: {moves}")

            best = max(best, score)

            
            if args.games > 0 and game_num >= args.games:
                print("\nDone.")
                pygame.quit(); sys.exit()

            
            state, _ = env.reset()
            score = 0; moves = 0; game_num += 1

        pygame.display.flip()


if __name__ == "__main__":
    main()