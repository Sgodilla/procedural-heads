"""chargen: build one photoreal MetaHuman head from parameters (the agent's library; prototype stubs, SPEC D1).

    import chargen as cg          # done for you in the session

Namespaces: cg.face cg.eyes cg.skin cg.hair cg.expr cg.env cg.camera
Measures:   cg.measure.*          State: cg.doc.*          Skills: chargen.skills (source: /lib/chargen/skills/*.py)
Session:    cg.refs cg.render cg.show cg.find cg.budget

Every call goes to the scene server, which logs it. The log is your character; help(fn) shows any call's full doc.
This is the library as this server serves it: only the calls it serves are listed.
"""
from ._rpc import ChargenError, KEEP
from ._session import Image, refs, render, show, find, budget, _connect
from . import face, eyes, skin, hair, expr, env, camera, measure, doc
from . import skills
