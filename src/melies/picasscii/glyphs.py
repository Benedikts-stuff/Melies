"""The 128-glyph Extended Artist Palette shared by teacher, decoder, terminal and stage."""

PRINTABLE_ASCII = "".join(chr(c) for c in range(0x20, 0x7F))
LINEWORK = "╱╲│─╭╮╰╯‾╳┌┐└┘├┤┬┴┼━┃⌒"
SHADING = "░▒▓·∙•°≈∼∴˙"

GLYPHS = PRINTABLE_ASCII + LINEWORK + SHADING
"""Class index -> glyph. Index 0 is the empty cell (space). Solid blocks are deliberately absent."""

ASCII_FALLBACK = PRINTABLE_ASCII + "/\\|-..`'-X+++++++++=|^" + ":%#..oo=~:'"
"""Same indexing as `GLYPHS`, remapped to strict 7-bit ASCII for purist terminals."""

NUM_GLYPHS = len(GLYPHS)

assert NUM_GLYPHS == 128 == len(ASCII_FALLBACK)
assert len(set(GLYPHS)) == NUM_GLYPHS
assert all(ord(c) < 0x80 for c in ASCII_FALLBACK)
