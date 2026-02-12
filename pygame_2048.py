

import pygame
import sys
import numpy as np


CELL        = 110        
GAP         = 12         
BORDER      = 16        
HEADER_H    = 100        
GRID_N      = 4

WINDOW_W = GRID_N * CELL + (GRID_N + 1) * GAP + BORDER * 2
WINDOW_H = WINDOW_W + HEADER_H

FPS = 60


BG_OUTER   = (250, 248, 239)   
BG_GRID    = (187, 173, 160)   
BG_EMPTY   = (205, 193, 180)   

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

HEADER_TEXT_COLOR = (119, 110, 101)
SCORE_BOX_BG      = (187, 173, 160)
SCORE_BOX_TEXT    = (238, 228, 218)
SCORE_VAL_COLOR   = (249, 246, 242)



def draw_rounded_rect(surface, color, rect, radius=8):
    pygame.draw.rect(surface, color, rect, border_radius=radius)



class Visualiser:

    def __init__(self, env):
        pygame.init()
        pygame.display.set_caption("2048 — Environment Tester")

        self.env = env
        self.screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        self.clock  = pygame.time.Clock()

        # Fonts
        self.font_title  = pygame.font.SysFont("Arial Rounded MT Bold", 52, bold=True)
        self.font_label  = pygame.font.SysFont("Arial", 18, bold=True)
        self.font_score  = pygame.font.SysFont("Arial", 22, bold=True)
        self.font_tile   = {
            "large":  pygame.font.SysFont("Arial Rounded MT Bold", 42, bold=True),
            "medium": pygame.font.SysFont("Arial Rounded MT Bold", 34, bold=True),
            "small":  pygame.font.SysFont("Arial Rounded MT Bold", 26, bold=True),
        }
        self.font_hint   = pygame.font.SysFont("Arial", 15)

        # Game state
        self.state, _  = env.reset()
        self.score      = 0
        self.best       = 0
        self.moves      = 0
        self.game_over  = False

        # Action map: arrow keys → gym actions
        # Matches your _combine_action: 0=up,1=right,2=down,3=left
        self.key_to_action = {
            pygame.K_UP:    0,
            pygame.K_RIGHT: 1,
            pygame.K_DOWN:  2,
            pygame.K_LEFT:  3,
        }



    def run(self):
        while True:
            self.clock.tick(FPS)
            self._handle_events()
            self._draw()

   
    def _handle_events(self):
        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                self._quit()

            if event.type == pygame.KEYDOWN:

                if event.key in (pygame.K_q, pygame.K_ESCAPE):
                    self._quit()

                if event.key == pygame.K_r:
                    self._reset()

                if not self.game_over and event.key in self.key_to_action:
                    action = self.key_to_action[event.key]
                    self._step(action)

    def _step(self, action):
        next_state, reward, terminated, truncated, _ = self.env.step(action)
        self.state      = next_state
        self.score     += reward
        self.best       = max(self.best, self.score)
        self.moves     += 1
        self.game_over  = terminated or truncated

    def _reset(self):
        self.state, _ = self.env.reset()
        self.score     = 0
        self.moves     = 0
        self.game_over = False

    def _quit(self):
        pygame.quit()
        sys.exit()

    # ──────────────────────────────────────────────────────
    #  DRAWING
    # ──────────────────────────────────────────────────────
    def _draw(self):
        self.screen.fill(BG_OUTER)
        self._draw_header()
        self._draw_grid()
        if self.game_over:
            self._draw_game_over_overlay()
        pygame.display.flip()

    def _draw_header(self):
        # ── Title ──
        title = self.font_title.render("2048", True, (119, 110, 101))
        self.screen.blit(title, (BORDER, 18))

        # ── Score boxes ──
        box_w, box_h = 90, 52
        self._draw_score_box("SCORE", int(self.score), WINDOW_W - BORDER - 2*box_w - 8, 14, box_w, box_h)
        self._draw_score_box("BEST",  int(self.best),  WINDOW_W - BORDER - box_w,       14, box_w, box_h)

        # ── Hint bar ──
        hints = [
            "↑ ↓ ← →  move",
            "R  reset",
            "Q  quit",
            f"Moves: {self.moves}",
            f"Max: {int(self.env.game_grid.max())}",
        ]
        x = BORDER
        for hint in hints:
            surf = self.font_hint.render(hint, True, (160, 150, 140))
            self.screen.blit(surf, (x, HEADER_H - 22))
            x += surf.get_width() + 18

    def _draw_score_box(self, label, value, x, y, w, h):
        draw_rounded_rect(self.screen, SCORE_BOX_BG, (x, y, w, h), radius=6)
        lbl = self.font_label.render(label, True, SCORE_BOX_TEXT)
        val = self.font_score.render(str(value), True, SCORE_VAL_COLOR)
        self.screen.blit(lbl, (x + w//2 - lbl.get_width()//2, y + 7))
        self.screen.blit(val, (x + w//2 - val.get_width()//2, y + h//2 + 2))

    def _draw_grid(self):
        grid_x = BORDER
        grid_y = HEADER_H

        # Grid background
        grid_rect = (grid_x, grid_y, WINDOW_W - 2*BORDER, WINDOW_W - 2*BORDER)
        draw_rounded_rect(self.screen, BG_GRID, grid_rect, radius=10)

        grid = self.env.game_grid

        for row in range(GRID_N):
            for col in range(GRID_N):
                value = int(grid[row, col])

                # Tile position
                tile_x = grid_x + GAP + col * (CELL + GAP)
                tile_y = grid_y + GAP + row * (CELL + GAP)

                # Tile colour
                color = TILE_COLORS.get(value, TILE_COLOR_HIGH)
                draw_rounded_rect(self.screen, color, (tile_x, tile_y, CELL, CELL), radius=6)

                # Number
                if value != 0:
                    text_color = TEXT_DARK if value <= 4 else TEXT_LIGHT

                    if value < 100:
                        font = self.font_tile["large"]
                    elif value < 1000:
                        font = self.font_tile["medium"]
                    else:
                        font = self.font_tile["small"]

                    text = font.render(str(value), True, text_color)
                    tx = tile_x + CELL//2 - text.get_width()//2
                    ty = tile_y + CELL//2 - text.get_height()//2
                    self.screen.blit(text, (tx, ty))

    def _draw_game_over_overlay(self):
        # Semi-transparent overlay
        overlay = pygame.Surface((WINDOW_W - 2*BORDER, WINDOW_W - 2*BORDER), pygame.SRCALPHA)
        overlay.fill((238, 228, 218, 180))
        self.screen.blit(overlay, (BORDER, HEADER_H))

        # "Game Over!" text
        font_big = pygame.font.SysFont("Arial Rounded MT Bold", 52, bold=True)
        font_sub = pygame.font.SysFont("Arial", 22)

        msg   = font_big.render("Game Over!", True, (119, 110, 101))
        sub   = font_sub.render("Press R to play again", True, (119, 110, 101))
        score = font_sub.render(f"Score: {int(self.score)}  |  Max tile: {int(self.env.game_grid.max())}", True, (119, 110, 101))

        cx = WINDOW_W // 2
        cy = HEADER_H + (WINDOW_W - 2*BORDER) // 2

        self.screen.blit(msg,   (cx - msg.get_width()//2,   cy - 55))
        self.screen.blit(score, (cx - score.get_width()//2, cy + 5))
        self.screen.blit(sub,   (cx - sub.get_width()//2,   cy + 40))


# ══════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    from py2048 import Game2048

    env = Game2048(render_mode=None)
    viz = Visualiser(env)
    viz.run()