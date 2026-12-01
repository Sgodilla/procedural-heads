"""How the expression basis (exprlib/basis.py's folder) is made. One-off tools, run by hand; the server never imports
them. The MetaHuman rigs and the basis are data on D: (never in git).

  1. basis_eval.py   in Blender with the Poly Hammer converter enabled (mh_trial/blender/ph_addon.py), once per base
                     head:  blender -b --factory-startup -P basis_eval.py -- TREE <lib>/anchors/prNNNN/dna/prNNNN_Head.dna
                     PARTS/prNNNN.npz   (about 190 s and 1.2 GiB each; nine side by side fit the laptop)
  2. basis_pack.py   python -I -B basis_pack.py TREE PARTS OUT : matches each part to the face model's preset by its
                     neutral, writes OUT/deltas.npy (int16, 0.002 mm steps, 377 MB) and OUT/meta.json (the gaze degrees
                     and the jaw opening at the rigs' end, measured)
  3. validate_mix.py the mix against real rule-pr rigs (<lib>/identities/dna/<id>__recipe_n029.dna evaluated with
                     basis_eval.py):  python -I -B validate_mix.py TREE BASIS EVAL_DIR OUT.json ID ...
The server reads the basis at $CHARGEN_EXPR_BASIS, else <mh_lib>/expr/expr_basis_v1. Do not edit exprlib/table.py
between two runs of step 1 of one basis: every part must hold the same rows (basis_pack checks the row names).
"""
