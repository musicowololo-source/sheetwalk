import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1] / "bench"))
import ink_halves
import ink_lines
import ink_rows

WIDE, HIGH, EVERY = 52, 100, 5.4  # mm: a winding, and how far apart its lines stand


@pytest.fixture
def read(tmp_path, monkeypatch):
    """A winding as `sheetwalk read` draws it: strokes on lines in the ink, anywhere in its control"""
    monkeypatch.setattr(ink_rows, "TRIALS", 60)
    random, pixel = np.random.default_rng(0), ink_rows.MM
    (tmp_path / "read").mkdir()
    for what in ("ink", "control", "papyrus"):
        picture = np.full((round(HIGH / pixel), round(WIDE / pixel)), 130 if what == "papyrus" else 255, np.uint8)
        for line in np.arange(4, HIGH - 3, EVERY) if what != "papyrus" else ():
            for x in np.arange(2, WIDE - 2, 2.6):
                y = line if what == "ink" else random.uniform(0, HIGH - 2)
                if random.random() < 0.8:
                    row, column = round(y / pixel), round(x / pixel)
                    picture[row : row + round(2 / pixel), column : column + round(1.6 / pixel)] = 30
        Image.fromarray(picture).save(tmp_path / "read" / f"w044_{what}.png", dpi=(25.4 / pixel, 25.4 / pixel))
    return tmp_path


def told(program, capsys, monkeypatch, *arguments):
    """What a program prints for the ink and for the control"""
    monkeypatch.setattr(sys, "argv", ["program", *map(str, arguments)])
    program.main()
    return capsys.readouterr().out


def test_lines_run_across_a_piece(read, capsys, monkeypatch):
    ink, control = told(ink_rows, capsys, monkeypatch, read, 44, "--across", 40).split("reverse order")
    ink, control = (re.findall(r"edge: (\S+), .* every (\S+) mm, .*10 cm(.*)", part) for part in (ink, control))
    assert len(ink) == len(control) == 2
    assert all(abs(float(every) - EVERY) < 0.05 and star == " **" for _, every, star in ink)
    assert min(float(share) for share, *_ in ink) > 2 * max(float(share) for share, *_ in control)


def test_every_strip_by_itself(read, capsys, monkeypatch):
    ink, control, *_ = told(ink_rows, capsys, monkeypatch, read, 44, "--pool").split("reverse order")
    assert re.search(r"5\.[34]\d? ", ink) and "44" in control


def test_the_upper_half_foretells_the_lower_one(read, capsys, monkeypatch):
    assert "44" in told(ink_halves, capsys, monkeypatch, read, 44, "--to", HIGH)


def test_the_clearest_lines(read, capsys, monkeypatch):
    told(ink_lines, capsys, monkeypatch, read, 44, "--picture", read / "clearest.jpg")
    with Image.open(read / "clearest.jpg") as picture:
        assert picture.size[0] == ink_lines.WIDTH
