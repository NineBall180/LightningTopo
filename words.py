# SPDX-License-Identifier: GPL-3.0-or-later
"""What the areas and goals are called, and their colours"""

ROLES = {  # role: (collection, label, viewport colour)
    'DESIGN': ("TO Design Space", "Design space", (0.6, 0.6, 0.6, 1.0)),
    'FIXED':  ("TO Fixed",        "Fixed",        (0.1, 0.35, 1.0, 0.55)),
    'LOAD':   ("TO Loads",        "Load",         (1.0, 0.15, 0.1, 0.55)),
    'SOLID':  ("TO Keep Solid",   "Keep solid",   (0.2, 0.8, 0.3, 0.45)),
    'EMPTY':  ("TO Keep Empty",   "Keep empty",   (1.0, 0.75, 0.1, 0.35)),
}
ROLE_WORDS = {  # what an area is called for other goals; None = not used
    ('HEAT', 'FIXED'): "Hot part", ('HEAT', 'LOAD'): "Cool spot",
    ('DRAIN', 'FIXED'): "Cold side", ('DRAIN', 'LOAD'): "Heat source",
    ('AIR', 'SOLID'): "Object", ('AIR', 'FIXED'): None, ('AIR', 'LOAD'): None,
}
ROLE_HELP = {
    'DESIGN': "The block of space the part may grow in", 'FIXED': "Where it is held still: screws, a wall, the floor",
    'LOAD': "What pushes on it or rests on it", 'SOLID': "Always filled with material",
    'EMPTY': "Never filled: screw holes, room for tools",
    ('HEAT', 'FIXED'): "What gets hot, such as a computer chip",
    ('HEAT', 'LOAD'): "Where the heat should go. With none, it spreads everywhere",
    ('DRAIN', 'FIXED'): "Where the heat escapes, such as a cold wall",
    ('DRAIN', 'LOAD'): "What gets hot. With none, heat comes from everywhere",
    ('AIR', 'SOLID'): "The thing you want to streamline", ('AIR', 'DESIGN'): "Room for a nose and a tail around the object",
}
GOAL_HELP = {
    'STIFF': "Make a light part that holds a load, like a bracket or a table",
    'HEAT': "Grow branches that carry heat, like a heat sink",
    'AIR': "Give an object a nose and tail, so air slips past it",
}


def goal_key(s):
    """The goal, with the two directions heat can go told apart."""
    return 'DRAIN' if s.goal == 'HEAT' and s.heat_way == 'DRAIN' else s.goal


def role_word(s, role):
    return ROLE_WORDS.get((goal_key(s), role), ROLES[role][1])


def role_help(s, role):
    return ROLE_HELP.get((goal_key(s), role)) or ROLE_HELP[role]


def role_colour(s, role):
    """Blue is held still and red pushes; but with heat, red is always the hot end."""
    return ROLES[{'FIXED': 'LOAD', 'LOAD': 'FIXED'}.get(role, role) if goal_key(s) == 'HEAT' else role][2]


RESULT, BLOCKS = "Optimized Part", "Voxel View"
