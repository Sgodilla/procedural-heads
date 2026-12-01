"""The expression switch. ON = False: the tree gives what it gave before expressions (the same system
text, the same view of the agent library, the same task lists; no build has an expression stage, and a draw record
with an expression is refused by the task builder). ON = True: sets with expressions.

The switch is turned by the switch patch, never by hand: that patch also carries what has to move with it (the
regenerated r2/system_r3a_code.txt and proto/chargen_r3a/, scene_server/backend.R3A_BUILT with 'expr', the oracle's
expression stage in r2/oracle_r2.py, and the two pins of runner/r3a_pins.py that follow those files). Read by
families_r3a.py (system text, word tables, the builds' truth) and help_r3a.py (the view).
"""
ON = True
