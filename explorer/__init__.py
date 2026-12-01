"""Synthetic Data Explorer (version 2): a local, read-only browser app for looking at generated training examples
(R3a dataset episodes). Pictures first, plain words everywhere. Four views: Faces (the gallery), What varies (and what
does not), One example (the conversation as the model sees it, step by step, and as raw training text), Run (kept of
wanted, by kind of task).

    python3 -m explorer serve --config FILE            # http://127.0.0.1:6480 (standard library only)
    <venv python> -I -B explorer/thumbs.py --config FILE   # Pillow: small copies of the pictures for the gallery
    <venv python> -I -B explorer/meshes.py --config FILE   # numpy: one head mesh per face state for the 3D panel
    python3 explorer/tests/test_views.py               # the tests, each file as a script (synthetic tree, loopback
                                                       # only); or: python3 -B -m unittest discover -s explorer/tests -t .

With thumb_python (a Python that has Pillow and numpy) and cache_root in the config, the server runs the two offline
steps by itself while a run is still writing. Other config keys: numbers_url (the local page with money and machines,
linked from the Run view).

  data.py     the ONE data-access layer: config, datasets, episodes, reply parsing, image, thumbnail and mesh grants
  views.py    plain words for what data.py finds (pure functions): task kinds, scenes, captions, tallies, training text
  server.py   the HTTP server (127.0.0.1 only, GET only, JSON API + the page's own files)
  thumbs.py   the offline thumbnailer (Pillow)
  meshes.py   the offline mesh exporter (numpy; no Blender, no GPU)
  page.html, app.css, app.js, fonts/   the page (no external requests; the two fonts are SIL OFL, licences beside them)

Environment (HDRI) ids never leave the server: every answer names them "place N". The pictures are MetaHuman-derived:
the page, the cache and the small copies stay on this machine.
"""
