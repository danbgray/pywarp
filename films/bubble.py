"""How a warp bubble carries a ship: a silent film of about 80 seconds.

    cargo run --release -p warp_physics --example bubble_paths -- films/build
    python films/check_paths.py
    manim -qh --fps 30 --media_dir films/build/media films/bubble.py Bubble

Every moving thing is read from the Rust core's output. Lengths are in bubble radii.
"""
import json
from pathlib import Path

import numpy as np
from manim import (DOWN, BackgroundRectangle, ORIGIN, RIGHT, UP, DashedLine, FadeIn, FadeOut, ImageMobject, Line,
                   Polygon, Scene, Text, ValueTracker, VGroup, VMobject, config, linear, tempconfig)

BUILD = Path(__file__).parent / "build"
FACTS = json.loads((BUILD / "facts.json").read_text())
# the simulator's colours
DARK, INK, DIM, GRID = "#0b1018", "#e6ebf2", "#8793a5", "#56637a"
BLUE, GREY, ORANGE = (0x33, 0x8C, 0xED), (0x3A, 0x3F, 0x47), (0xE7, 0x66, 0x24)
LIGHT = "#ffe9a8"
FONT = "Helvetica Neue"
FINISH, TRACK = 10.0, -2.3      # in radii: where the race ends, and light's lane, well outside the bubble
AXIS = 0.75                     # how far above the middle of the picture the ship flies
JUPITERS = 1047.35              # in 1 Sun
config.background_color = DARK


def load(name, *shape):
    return np.fromfile(BUILD / name, "<f4").reshape(shape)


X0, Y0 = np.linspace(*FACTS["lines"]), np.linspace(*FACTS["rows"])
MARKERS = load("markers.f32", len(X0), len(Y0), FACTS["frames"])
FLASH = load("flash.f32", FACTS["frames"])
SPEED = FACTS["speed"]


def at(track, t):
    """`track` at time t, between the 2 nearest frames."""
    k = np.clip(t / FACTS["end"], 0, 1) * (FACTS["frames"] - 1)
    i = min(int(k), FACTS["frames"] - 2)
    return track[..., i] + (k - i) * (track[..., i + 1] - track[..., i])


def picture(name):
    """A field around the ship: blue below 0, orange above, clear where it is 0."""
    half, n = FACTS["field"]
    v = load(name, n, n)
    v = v / np.abs(v).max()
    strength = np.abs(v) ** 0.6
    ends = np.where(v[..., None] < 0, BLUE, ORANGE)
    rgba = np.zeros((n, n, 4))
    rgba[..., :3] = np.array(GREY) + (ends - GREY) * strength[..., None]
    rgba[..., 3] = 235 * strength
    return ImageMobject(np.uint8(rgba[::-1])), 2 * half


def words(text, size=30, color=INK):
    """Centred lines. Set large and scaled down, because small letters are spaced unevenly;
    on a very wide sheet, because manim wraps a line wider than the film."""
    with tempconfig({"pixel_width": 20000}):
        lines = [Text(line, font=FONT, font_size=4 * size, color=color).scale(0.25) for line in text.split("\n")]
    return VGroup(*[line.move_to([0, -0.0165 * size * i, 0]) for i, line in enumerate(lines)])


class Bubble(Scene):
    def construct(self):
        self.time_now, self.middle, self.zoom = ValueTracker(0), ValueTracker(FINISH / 2), ValueTracker(1.15)
        self.said = None
        self.title()
        self.ordinary_race()
        self.carried()
        self.inside()
        self.race()
        self.price()
        self.end()

    # ---- where things are on the screen

    def place(self, x, y):
        z = self.zoom.get_value()
        return np.array([(x - self.middle.get_value()) * z, AXIS + y * z, 0])

    def say(self, text, wait=0.0):
        new = words(text).move_to([0, -3.25, 0])
        new.set_z_index(9)
        if new.width > 12.6:
            raise ValueError("too wide for the picture: " + text)
        old, self.said = self.said, new
        self.play(*([FadeOut(old, run_time=0.25)] if old else []), FadeIn(new, run_time=0.4))
        if wait:
            self.wait(wait)

    def label(self, text, x, y):
        name = words(text, 22, DIM).move_to(self.place(x, y))
        return VGroup(BackgroundRectangle(name, color=DARK, fill_opacity=0.9, buff=0.07), name)

    def run(self, to, seconds):
        self.play(self.time_now.animate(rate_func=linear, run_time=seconds).set_value(to))

    def ship(self, where):
        body = Polygon([-0.2, 0.11, 0], [0.22, 0, 0], [-0.2, -0.11, 0], color=INK, fill_color=INK, fill_opacity=1, stroke_width=0)
        body.set_z_index(6)
        return body.add_updater(lambda m: m.move_to(self.place(where(self.time_now.get_value()), 0)))

    def flash(self, where, y, start):
        """A flash of light and the way it has come."""
        def draw(m):
            x = where(self.time_now.get_value())
            m[0].put_start_and_end_on(self.place(start(self.time_now.get_value()), y), self.place(x, y) + [1e-3, 0, 0])
            m[1].move_to(self.place(x, y))
        tail = Line(ORIGIN, RIGHT, color=LIGHT, stroke_width=3, stroke_opacity=0.35)
        head = Line(0.2 * DOWN, 0.2 * UP, color=LIGHT, stroke_width=6)
        return VGroup(tail, head).set_z_index(5).add_updater(draw)

    def grid(self):
        """Lines drawn on space: each goes where free-floating markers on it go."""
        ys = np.concatenate([[-4], -Y0[:0:-1], Y0, [4]])       # straight beyond the last row
        lines = VGroup(*[VMobject(stroke_width=1.6, stroke_color=GRID) for _ in X0])
        lines[int(np.argmin(np.abs(X0)))].set_stroke(INK, 3)       # the ship's own line

        def draw(group):
            now = at(MARKERS, self.time_now.get_value())
            xs = np.concatenate([now[:, -1:], now[:, :0:-1], now, now[:, -1:]], axis=1)
            z = self.zoom.get_value()
            for line, x in zip(group, xs):
                points = np.zeros((len(ys), 3))
                points[:, 0], points[:, 1] = (x - self.middle.get_value()) * z, np.clip(AXIS + ys * z, -2.6, 4)
                line.set_points_as_corners(points)
        rows = VGroup(*[Line([-7.2, 0, 0], [7.2, 0, 0], stroke_width=1, color=GRID, stroke_opacity=0.45) for _ in range(17)])

        def level(group):
            for i, row in enumerate(group):
                y = self.place(0, (i - 8) / 2)[1]
                row.move_to([0, y if abs(y - 0.7) < 3.3 else 20, 0])
        draw(lines)
        level(rows)
        return VGroup(rows.add_updater(level), lines.add_updater(draw))

    def field(self, name):
        image, width = picture(name)
        image.set_z_index(2)

        def draw(m):
            m.width = width * self.zoom.get_value()
            m.move_to(self.place(SPEED * self.time_now.get_value(), 0))
        draw(image)
        return image.add_updater(draw)

    def course(self):
        ends = VGroup()
        for name, x in (("start", 0), ("finish", FINISH)):
            ends.add(DashedLine(self.place(x, -2.75), self.place(x, 1.9), color=DIM, stroke_width=2, dash_length=0.08),
                     self.label(name, x, 2.1))
        return ends.set_z_index(4)

    # ---- the scenes

    def title(self):
        name = words("How a warp bubble carries a ship", 50)
        under = words("The Alcubierre drive, drawn from its equations", 27, DIM).next_to(name, DOWN, buff=0.35)
        self.play(FadeIn(name), FadeIn(under), run_time=0.8)
        self.wait(2.4)
        self.play(FadeOut(name), FadeOut(under), run_time=0.5)

    def ordinary_race(self):
        slow = 0.9
        course = self.course()
        light = self.flash(lambda t: min(t, FINISH), TRACK, lambda t: 0)
        ship = self.ship(lambda t: min(slow * t, FINISH))
        names = VGroup(self.label("light", 0.5, TRACK + 0.35), self.label("ship at 0.9 c", 0.95, 0.35))
        self.play(FadeIn(course), FadeIn(ship), FadeIn(light), FadeIn(names), run_time=0.6)
        self.say("Nothing overtakes light through space.", 0.8)
        self.run(FINISH, 4.5)
        self.run(FINISH / slow, 0.5)
        self.say("A ship at 0.9 times the speed of light comes second.", 2.0)
        self.play(*[FadeOut(m) for m in (light, ship, names, course)], run_time=0.5)

    def carried(self):
        self.time_now.set_value(0)
        grid, ship, course = self.grid(), self.ship(lambda t: SPEED * t), self.course()
        self.play(FadeIn(grid), run_time=0.8)
        self.say("Draw a grid on space itself. The ship's line is white.\nAnything floating free stays on its own line.", 2.6)
        bubble = self.field("stretching.f32")
        self.play(FadeIn(course), FadeIn(ship), run_time=0.5)
        self.say("Alcubierre's idea, 1994: let the space around the ship move.", 1.6)
        self.play(FadeIn(bubble), run_time=0.6)
        self.say("Blue: space contracts ahead of the ship.\nOrange: space expands behind it.", 1.2)
        self.run(3.0, 6.0)
        self.say("The bubble of space between them is carried along.")
        self.run(FINISH / SPEED, 4.0)
        self.wait(0.8)
        self.play(*[FadeOut(m) for m in (course, bubble)], run_time=0.4)
        self.kept = VGroup(grid, ship)

    def inside(self):
        """Riding along. The picture around the ship settles, so the trip can start again."""
        ride = lambda m: m.set_value(SPEED * self.time_now.get_value())
        self.play(FadeOut(self.kept), run_time=0.3)
        self.time_now.set_value(1.0)
        self.zoom.set_value(2.3)
        self.middle.add_updater(ride)
        self.add(self.middle)
        ride(self.middle)
        grid, ship, bubble = self.grid(), self.ship(lambda t: SPEED * t), self.field("stretching.f32")
        self.play(FadeIn(grid), FadeIn(bubble), FadeIn(ship), run_time=0.5)
        self.say("Ride along. The ship stays on its own grid line:\nit never moves through the space it sits in.")
        self.run(2.2, 4.6)
        self.say("The crew feels no push, and its clock keeps time with home.")
        self.run(3.0, 3.4)
        start = 3.0
        light = self.flash(lambda t: SPEED * t + (at(FLASH, t - start) - SPEED * (t - start)), 0, lambda t: SPEED * t)
        self.add(light)
        self.say("Inside, light still outruns the ship, as far as the front wall.")
        self.run(5.0, 5.5)
        self.play(*[FadeOut(m) for m in (grid, ship, bubble, light)], run_time=0.5)
        self.middle.remove_updater(ride)
        self.remove(self.middle)

    def race(self):
        self.time_now.set_value(0)
        self.zoom.set_value(1.15)
        self.middle.set_value(FINISH / 2)
        grid, ship, course = self.grid(), self.ship(lambda t: SPEED * t), self.course()
        bubble = self.field("stretching.f32")
        light = self.flash(lambda t: t, TRACK, lambda t: 0)
        name = self.label("light", 0.5, TRACK + 0.35).set_z_index(5)
        self.play(*[FadeIn(m) for m in (grid, course, bubble, ship, light, name)], run_time=0.6)
        self.say("So run the race again, with light outside the bubble.", 0.8)
        self.run(FINISH / SPEED, 5.0)
        self.say("This bubble gets there in half the time light takes.", 2.4)
        self.play(*[FadeOut(m) for m in (grid, course, bubble, ship, light, name)], run_time=0.5)

    def price(self):
        self.time_now.set_value(0)
        self.zoom.set_value(1.9)
        self.middle.set_value(0)
        grid, ship, energy = self.grid(), self.ship(lambda t: 0), self.field("energy.f32")
        grid.set_stroke(opacity=0.5)
        grid[1].set_stroke(GRID, 1.6)
        self.play(*[FadeIn(m) for m in (grid, ship, energy)], run_time=0.6)
        self.say("The price is in the bubble's wall.\nIt must hold negative energy, shown in blue.", 3.2)
        suns = -FACTS["solar_masses"]
        size = f"{FACTS['radius_m']} m in radius at {SPEED:g} times the speed of light"
        self.say(f"A bubble {size} needs\nminus {suns * JUPITERS:.0f} times the mass of Jupiter.", 4.2)
        self.say("Nobody knows how to make that,\nor how to start, steer or stop a bubble.", 3.6)
        self.play(*[FadeOut(m) for m in (grid, ship, energy, self.said)], run_time=0.6)
        self.said = None

    def end(self):
        lines = [("The equations allow this shape of space. No known material can make it.", 28, INK),
                 ("Constant speed. The bubble already exists. The ship has no mass. No quantum effects.", 23, DIM),
                 (f"Wall {FACTS['thickness_m']} m thick. Computed with pywarp from M. Alcubierre, 1994.", 23, DIM)]
        card = VGroup(*[words(w, s, c) for w, s, c in lines]).arrange(DOWN, buff=0.4)
        self.play(FadeIn(card), run_time=0.7)
        self.wait(4.2)
        self.play(FadeOut(card), run_time=0.6)
