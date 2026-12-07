"""Audience-controlled live demonstration. Set a shot, then press Play.

python -m scripts.demo_interactive
Mouse tools place the puck/paddle, add or drag blocks, and aim incoming velocity.
Space: play/pause. E: edit original setup. R: replay exact setup. N: random setup.
Right-click a block to remove it. No shots are preselected for success.
"""
from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.demo_live import Demo, ROOT, sg

WINDOW = "Precision Striker - build your own shot"
DEFAULT_MODEL = ROOT / "models/tacc-2026-11/imitation-hints/Imitation_plus_PPO"


class InteractiveDemo(Demo):
    def __init__(self, rl_run=DEFAULT_MODEL, width=1000, seed=0):
        self.layout = None
        self.editing = True
        self.tool = "Puck"
        self.drag_index = None
        self.buttons = []
        super().__init__(width, rl_run, seed, "November imitation + PPO", True)
        if self._rl is None:
            raise RuntimeError(self.message)
        self.paused = True

    def new_shot(self, replay=False):
        if self.layout is None:
            super().new_shot(replay)
            self.layout = dict(puck_position=self.obs[4:6].astype(float).tolist(),
                               paddle_position=self.obs[:2].astype(float).tolist(),
                               puck_velocity=self.obs[6:8].astype(float).tolist(),
                               blocks=[list(b) for b in self.env.user_block_positions])
        else:
            self.custom_blocks = copy.deepcopy(self.layout["blocks"])
            self.obstacles = len(self.custom_blocks)
            self._make_env()
            self.obs, info = self.env.reset(seed=self.seed, options=copy.deepcopy(self.layout))
            self.planner.reset()
            self.trail, self.t, self.done = [], 0, False
            self.info, self.done_at = {"hit": False}, None
            if not info.get("scorable", True):
                self.flash("No clear scoring path for this layout", 4)
        self.editing, self.paused, self.auto = True, True, False

    @staticmethod
    def validate(layout):
        puck = np.asarray(layout["puck_position"])
        paddle = np.asarray(layout["paddle_position"])
        if not (-0.15 <= puck[0] <= 0.60 and abs(puck[1]) <= 0.25):
            raise ValueError("Puck must be inside the highlighted start area")
        if not (0.0508 <= paddle[0] <= 0.88 and abs(paddle[1]) <= 0.35):
            raise ValueError("Paddle must stay inside the highlighted robot area")
        if np.linalg.norm(paddle - puck) <= 0.0508 + sg.PUCK_R:
            raise ValueError("Puck and paddle cannot overlap")
        blocks = layout["blocks"]
        if len(blocks) > 3:
            raise ValueError("Maximum 3 blocks; drag or right-click to remove one")
        for i, (x, y) in enumerate(blocks):
            if not (-0.8 <= x <= -0.22 and abs(y) <= 0.32):
                raise ValueError("Blocks must stay inside the highlighted far-half area")
            if any(max(abs(x-bx), abs(y-by)) < sg.BLOCK_W + .02 for bx, by in blocks[:i]):
                raise ValueError("Leave a small gap between blocks")

    def apply_layout(self, candidate):
        try:
            self.validate(candidate)
        except ValueError as exc:
            self.flash(str(exc), 4)
            return False
        self.layout = candidate
        self.new_shot(replay=True)
        return True

    def action(self, name):
        if name in ("Puck", "Paddle", "Blocks", "Direction"):
            if not self.editing:
                self.new_shot(replay=True)
            self.tool = name
        elif name == "Play / Pause":
            if self.done:
                self.new_shot(replay=True)
            if self.editing:
                self.editing, self.paused = False, False
            else:
                self.paused = not self.paused
        elif name == "Edit setup":
            self.new_shot(replay=True)
        elif name == "Replay":
            self.new_shot(replay=True)
            self.editing, self.paused = False, False
        elif name == "Random setup":
            self.layout, self.custom_blocks = None, []
            self.obstacles = max(1, self.obstacles)
            self.new_shot()
        elif name == "Clear blocks":
            candidate = copy.deepcopy(self.layout)
            candidate["blocks"] = []
            self.apply_layout(candidate)
        elif name in ("Slower", "Faster"):
            candidate = copy.deepcopy(self.layout)
            v = np.asarray(candidate["puck_velocity"])
            speed = np.linalg.norm(v)
            new_speed = float(np.clip(speed + (-.1 if name == "Slower" else .1), .1, 2.0))
            candidate["puck_velocity"] = (v / max(speed, 1e-8) * new_speed).tolist()
            self.apply_layout(candidate)

    def click(self, event, u, v, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            for name, (x1, y1, x2, y2) in self.buttons:
                if x1 <= u <= x2 and y1 <= v <= y2:
                    self.action(name)
                    return
        c = self.canvas
        if u >= c.width or not (c.band + c.margin <= v <= c.height-c.margin):
            return
        x = (u-c.margin)/c.scale-sg.LENGTH/2
        y = sg.WIDTH/2-(v-c.band-c.margin)/c.scale
        if not self.editing:
            if event == cv2.EVENT_LBUTTONDOWN:
                self.flash("Click Edit setup before moving pieces", 3)
            return
        candidate = copy.deepcopy(self.layout)
        nearest = next((i for i,b in enumerate(candidate["blocks"])
                        if np.linalg.norm(np.subtract(b, (x,y))) < .065), None)
        if event == cv2.EVENT_RBUTTONDOWN:
            if nearest is not None:
                candidate["blocks"].pop(nearest)
                self.apply_layout(candidate)
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_index = nearest if self.tool == "Blocks" else None
        if event != cv2.EVENT_LBUTTONUP:
            return
        if self.tool in ("Puck", "Paddle"):
            candidate["puck_position" if self.tool == "Puck" else "paddle_position"] = [x,y]
        elif self.tool == "Blocks":
            if self.drag_index is None:
                candidate["blocks"].append([x,y])
            else:
                candidate["blocks"][self.drag_index] = [x,y]
            self.drag_index = None
        else:
            delta = np.subtract((x,y), candidate["puck_position"])
            if np.linalg.norm(delta) < .01:
                return
            speed = np.linalg.norm(candidate["puck_velocity"])
            candidate["puck_velocity"] = (delta/np.linalg.norm(delta)*speed).tolist()
        self.apply_layout(candidate)

    def frame(self):
        base = super().frame()[:self.canvas.height].copy()
        panel_width, height = 330, max(790, base.shape[0]+150)
        image = np.full((height, self.canvas.width+panel_width, 3), 245, np.uint8)
        image[:base.shape[0], :base.shape[1]] = base
        f = cv2.FONT_HERSHEY_SIMPLEX
        def label(msg, x, y, scale=.56, color=(45,45,45)):
            cv2.putText(image,msg,(x,y),f,scale,color,1,cv2.LINE_AA)
        if self.editing:
            bounds = {"Puck":(-.15,.60,.25), "Paddle":(.0508,.88,.35), "Blocks":(-.8,-.22,.32)}
            if self.tool in bounds:
                lo,hi,lim = bounds[self.tool]
                p1=tuple((np.array(self.canvas.px(lo,lim))/16).astype(int))
                p2=tuple((np.array(self.canvas.px(hi,-lim))/16).astype(int))
                cv2.rectangle(image,p1,p2,(80,160,80),2)
            puck=np.asarray(self.layout["puck_position"])
            velocity=np.asarray(self.layout["puck_velocity"])
            start=tuple((np.array(self.canvas.px(*puck))/16).astype(int))
            end=tuple((np.array(self.canvas.px(*(puck+velocity*.12)))/16).astype(int))
            cv2.arrowedLine(image,start,end,(210,95,40),2,cv2.LINE_AA,tipLength=.15)
        x=self.canvas.width+15
        label("BUILD YOUR OWN SHOT",x,35,.65)
        label("SETUP" if self.editing else "PAUSED" if self.paused else "FINISHED" if self.done else "PLAYING",x,67,.7)
        self.buttons=[]
        names=["Puck","Paddle","Blocks","Direction","Slower","Faster","Play / Pause","Edit setup","Replay","Random setup","Clear blocks"]
        for i,name in enumerate(names):
            top=86+i*43
            rect=(x,top,x+298,top+35)
            self.buttons.append((name,rect))
            cv2.rectangle(image,rect[:2],rect[2:],(190,225,200) if self.editing and name==self.tool else (223,223,223),-1)
            label(name,x+10,top+24,.6)
        velocity=self.layout["puck_velocity"]
        label(f"Speed: {np.linalg.norm(velocity):.1f} m/s",x,590)
        label(f"Direction: {math.degrees(math.atan2(velocity[1],velocity[0])):.0f} deg",x,618)
        label("0 deg = toward the paddle",x,646,.47)
        goals,shots=self.tally[self.mode]
        label(f"Goals: {goals} / {shots} attempts",x,683)
        label("Custom shots are not a benchmark",x,710,.45)
        label("Space: play/pause   E: edit",x,746,.47)
        label("R: replay   N: random   Q: quit",x,774,.46)
        y=base.shape[0]+30
        label("Choose a tool, then click to place. Drag existing blocks. Right-click removes a block.",22,y,.56)
        label("Direction tool: click where the incoming puck should travel. Press Play when ready.",22,y+28,.56)
        label("Editing restores your starting layout. Replay uses exactly the same positions and velocity.",22,y+56,.53)
        if self.message and time.time()<self.message_until:
            label(self.message,22,y+94,.52,(40,40,190))
        return image

    def key(self,k):
        if k in (27,ord('q')):
            return False
        actions={32:"Play / Pause",ord('e'):"Edit setup",ord('r'):"Replay",ord('n'):"Random setup",
                 ord('1'):"Puck",ord('2'):"Paddle",ord('3'):"Blocks",ord('4'):"Direction"}
        if k in actions:
            self.action(actions[k])
        return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rl-run',type=Path,default=DEFAULT_MODEL)
    args=parser.parse_args()
    demo=InteractiveDemo(args.rl_run)
    cv2.namedWindow(WINDOW,cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW,demo.click)
    try:
        while True:
            started=time.perf_counter()
            demo.step()
            cv2.imshow(WINDOW,demo.frame())
            k=cv2.waitKey(max(1,int((.05-(time.perf_counter()-started))*1000))) & 255
            if not demo.key(k) or cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1:
                break
    finally:
        demo.env.close()
        cv2.destroyAllWindows()


if __name__=='__main__':
    main()
